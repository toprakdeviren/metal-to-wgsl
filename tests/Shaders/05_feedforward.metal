/**
 * 04_feedforward.metal
 * Step 4: Feed-Forward Network — Nonlinear Transform
 *
 * Each token position is transformed INDEPENDENTLY:
 *   1. hidden = GELU(normed_input @ W1)   [D → dFF]
 *   2. output = hidden @ W2 + residual     [dFF → D]
 *
 * pre_gelu_save: saved for backward pass (GELU derivative).
 *
 * Uses Metal 4 cooperative tensors + MPP for tiled GEMM.
 * Accumulation in float for training stability.
 *
 * Buffer Convention (ffn_linear1_gelu_save):
 *   [0] X           — [seq_len × hidden_dim] half (normed input)
 *   [1] W1          — [hidden_dim × dFF] half
 *   [2] hidden      — [seq_len × dFF] half (GELU output)
 *   [3] pre_gelu    — [seq_len × dFF] half (pre-GELU save for backward)
 *   [29] ModelConfig — hidden_dim, dFF
 *   [30] TrainConfig — seq_len
 *
 * Buffer Convention (ffn_linear2_residual):
 *   [0] hidden      — [seq_len × dFF] half
 *   [1] W2          — [dFF × hidden_dim] half
 *   [2] output      — [seq_len × hidden_dim] half
 *   [3] residual    — [seq_len × hidden_dim] half
 *   [29] ModelConfig — hidden_dim, dFF
 *   [30] TrainConfig — seq_len
 *
 * Dispatch: ((cols+63)/64, (seq_len+63)/64) × 128 threads
 *
 * Host Preconditions:
 *   - hidden_dim must be multiple of TK (32)
 *   - dFF must be multiple of TK (32)
 *   - If not, host must pad weight matrices with zeros
 */

#include "00_engine_config.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// ────────────────────────────────────────────────────────
// GELU activation — clamped for numerical stability
// tanh version (exact, deterministic) — use for training
// ────────────────────────────────────────────────────────

inline float gelu(float x) {
    x = clamp(x, -100.0f, 100.0f);
    const float sqrt_2_over_pi = 0.7978845608f;
    const float coeff = 0.044715f;
    float x3 = x * x * x;
    float inner = sqrt_2_over_pi * (x + coeff * x3);
    return 0.5f * x * (1.0f + tanh(inner));
}

inline float swiglu_silu(float x) {
    x = clamp(x, -100.0f, 100.0f);
    return x / (1.0f + exp(-x));
}

// ────────────────────────────────────────────────────────
// FFN Linear1 + GELU + Save Pre-GELU — Cooperative Tensor
// hidden = GELU(X @ W1), pre_gelu saved for backward
// Accumulator: float (training stability)
// Dispatch: ((dFF+63)/64, (seq_len+63)/64) × 128 threads
// ────────────────────────────────────────────────────────

kernel void ffn_linear1_gelu_save(
    device const half* X       [[buffer(0)]],
    device const half* W1      [[buffer(1)]],
    device half*       hidden  [[buffer(2)]],
    device half*    pre_gelu   [[buffer(3)]],
    constant ModelConfig& config [[buffer(SLOT_MODEL_CONFIG)]],
    constant TrainConfig& train  [[buffer(SLOT_TRAIN_CONFIG)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    uint seq_len = train.seq_len;
    uint d_model = config.hidden_dim;
    uint d_ff    = config.d_ff;

    // Debug: catch unpadded dimensions (release: zero-cost)
    #if DEBUG
    if ((d_model & 31) || (d_ff & 31)) return;   // uniform: all threads exit together
    #endif

    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(X), dextents<int32_t, 2>(seq_len, d_model));
    auto B = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(W1), dextents<int32_t, 2>(d_model, d_ff));

    constexpr int TM = 64, TN = 64, TK = 32;
    constexpr auto desc = matmul2d_descriptor(TM, TK, TN, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> matmul_op;

    int row0 = tgid.y * TM;
    int col0 = tgid.x * TN;

    // Float accumulator — critical for training stability
    auto cT = matmul_op.get_destination_cooperative_tensor<
        decltype(A.slice<TM, TK>(0, 0)), decltype(B.slice<TK, TN>(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }

    for (uint k = 0; k < d_model; k += TK) {
        auto mA = A.slice<TM, TK>(row0, k);
        auto mB = B.slice<TK, TN>(k, col0);
        matmul_op.run(mA, mB, cT);
    }

    // Epilogue: threadgroup staging → save pre_gelu + apply GELU
    // float accumulator → half output via float epilogue
    threadgroup float tgOut[TM * TN];
    auto outTensor = tensor<threadgroup float, extents<int, TM, TN>, tensor_inline>(
        (threadgroup float*)tgOut, extents<int, TM, TN>());
    auto mOut = outTensor.slice<TM, TN>(0, 0);
    cT.store(mOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < TM * TN; idx += 128) {
        uint r = idx / TN, c = idx % TN;
        uint gr = row0 + r, gc = col0 + c;
        if (gr < seq_len && gc < d_ff) {
            uint gi = gr * d_ff + gc;
            float val = tgOut[r * TN + c];
            pre_gelu[gi] = half(clamp(val, -HALF_SAFE, HALF_SAFE));
            hidden[gi]   = half(clamp(gelu(val), -HALF_SAFE, HALF_SAFE));
        }
    }
}

// ────────────────────────────────────────────────────────
// FFN Linear2 + Residual — Cooperative Tensor
// output = hidden @ W2 + residual
// Accumulator: float (training stability)
// Dispatch: ((hidden_dim+63)/64, (seq_len+63)/64) × 128 threads
// ────────────────────────────────────────────────────────

kernel void ffn_linear2_residual(
    device const half* hidden   [[buffer(0)]],
    device const half* W2       [[buffer(1)]],
    device half*       output   [[buffer(2)]],
    device const half* residual [[buffer(3)]],
    constant ModelConfig& config [[buffer(SLOT_MODEL_CONFIG)]],
    constant TrainConfig& train  [[buffer(SLOT_TRAIN_CONFIG)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    uint seq_len = train.seq_len;
    uint d_ff    = config.d_ff;
    uint d_model = config.hidden_dim;

    #if DEBUG
    if ((d_model & 31) || (d_ff & 31)) return;   // uniform: all threads exit together
    #endif

    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(hidden), dextents<int32_t, 2>(seq_len, d_ff));
    auto B = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(W2), dextents<int32_t, 2>(d_ff, d_model));

    constexpr int TM = 64, TN = 64, TK = 32;
    constexpr auto desc = matmul2d_descriptor(TM, TK, TN, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> matmul_op;

    int row0 = tgid.y * TM;
    int col0 = tgid.x * TN;

    // Float accumulator — critical for training stability
    auto cT = matmul_op.get_destination_cooperative_tensor<
        decltype(A.slice<TM, TK>(0, 0)), decltype(B.slice<TK, TN>(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }

    for (uint k = 0; k < d_ff; k += TK) {
        auto mA = A.slice<TM, TK>(row0, k);
        auto mB = B.slice<TK, TN>(k, col0);
        matmul_op.run(mA, mB, cT);
    }

    // Epilogue: float accumulator → fused residual add → half output
    threadgroup float tgOut[TM * TN];
    auto outTensor = tensor<threadgroup float, extents<int, TM, TN>, tensor_inline>(
        (threadgroup float*)tgOut, extents<int, TM, TN>());
    auto mOut = outTensor.slice<TM, TN>(0, 0);
    cT.store(mOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < TM * TN; idx += 128) {
        uint r = idx / TN, c = idx % TN;
        uint gr = row0 + r, gc = col0 + c;
        if (gr < seq_len && gc < d_model) {
            uint gi = gr * d_model + gc;
            float matmul_val = tgOut[r * TN + c];
            float res_val    = float(residual[gi]);
            output[gi] = half(clamp(matmul_val + res_val, -HALF_SAFE, HALF_SAFE));
        }
    }
}

// ────────────────────────────────────────────────────────
// SwiGLU forward first half
// gate_values = X @ W_gate
// up_values   = X @ W_up
// hidden      = SiLU(gate_values) ⊙ up_values
// gate_values and up_values are saved in fp32 for backward.
// ────────────────────────────────────────────────────────

kernel void ffn_swiglu_forward(
    device const half* X            [[buffer(0)]],
    device const half* W_gate       [[buffer(1)]],
    device const half* W_up         [[buffer(2)]],
    device half*       hidden       [[buffer(3)]],
    device float*      gate_values  [[buffer(4)]],
    device float*      up_values    [[buffer(5)]],
    constant ModelConfig& config    [[buffer(SLOT_MODEL_CONFIG)]],
    constant TrainConfig& train     [[buffer(SLOT_TRAIN_CONFIG)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    uint seq_len = train.seq_len;
    uint d_model = config.hidden_dim;
    uint d_ff = config.d_ff;

#if DEBUG
    if ((d_model & 31) || (d_ff & 31)) return;
#endif

    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(X), dextents<int32_t, 2>(seq_len, d_model));
    auto gateW = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(W_gate), dextents<int32_t, 2>(d_model, d_ff));
    auto upW = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(W_up), dextents<int32_t, 2>(d_model, d_ff));

    constexpr int TM = 64, TN = 64, TK = 32;
    constexpr auto desc = matmul2d_descriptor(TM, TK, TN, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> matmul_op;

    int row0 = tgid.y * TM;
    int col0 = tgid.x * TN;

    auto gateT = matmul_op.get_destination_cooperative_tensor<
        decltype(A.slice<TM, TK>(0, 0)), decltype(gateW.slice<TK, TN>(0, 0)), float>();
    auto upT = matmul_op.get_destination_cooperative_tensor<
        decltype(A.slice<TM, TK>(0, 0)), decltype(upW.slice<TK, TN>(0, 0)), float>();

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < gateT.get_capacity(); ++i) {
        if (gateT.is_valid_element(i)) gateT[i] = 0;
        if (upT.is_valid_element(i)) upT[i] = 0;
    }

    for (uint k = 0; k < d_model; k += TK) {
        auto mA = A.slice<TM, TK>(row0, k);
        auto mGate = gateW.slice<TK, TN>(k, col0);
        auto mUp = upW.slice<TK, TN>(k, col0);
        matmul_op.run(mA, mGate, gateT);
        matmul_op.run(mA, mUp, upT);
    }

    threadgroup float tgGate[TM * TN];
    threadgroup float tgUp[TM * TN];
    auto gateOut = tensor<threadgroup float, extents<int, TM, TN>, tensor_inline>(
        (threadgroup float*)tgGate, extents<int, TM, TN>());
    auto upOut = tensor<threadgroup float, extents<int, TM, TN>, tensor_inline>(
        (threadgroup float*)tgUp, extents<int, TM, TN>());
    gateT.store(gateOut.slice<TM, TN>(0, 0));
    upT.store(upOut.slice<TM, TN>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < TM * TN; idx += 128) {
        uint r = idx / TN;
        uint c = idx % TN;
        uint gr = row0 + r;
        uint gc = col0 + c;
        if (gr < seq_len && gc < d_ff) {
            uint gi = gr * d_ff + gc;
            float gate = tgGate[r * TN + c];
            float up = tgUp[r * TN + c];
            gate_values[gi] = gate;
            up_values[gi] = up;
            float hidden_val = swiglu_silu(gate) * up;
            hidden[gi] = half(clamp(hidden_val, -HALF_SAFE, HALF_SAFE));
        }
    }
}
