/**
 * 02_linear_forward.metal
 * Step 2: Generic Forward Linear — Y = X @ W
 *
 * Uses Metal 4 cooperative tensors + MPP for tiled GEMM.
 * Float accumulator, half output with clamping.
 *
 * Buffer Convention (linear_forward):
 *   [0] X       — [M × K] half
 *   [1] W       — [K × N] half
 *   [2] Y       — [M × N] half (output)
 *   [3] out_dim — uint32
 *   [29] ModelConfig   [30] TrainConfig
 *
 *   Dispatch: ((N+63)/64, (M+63)/64) × 128 threads
 *
 * Buffer Convention (linear_forward_residual):
 *   [0] X        — [M × K] half
 *   [1] W        — [K × N] half
 *   [2] Y        — [M × N] half
 *   [3] residual — [M × N] half
 *   [4] out_dim  — uint32
 *   [29] ModelConfig   [30] TrainConfig
 *
 *   Dispatch: ((N+63)/64, (M+63)/64) × 128 threads
 */

#include "00_engine_config.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// ────────────────────────────────────────────────────────
// Generic Forward Linear: Y = X @ W
// ────────────────────────────────────────────────────────

kernel void linear_forward(
    device const half* X       [[buffer(0)]],
    device const half* W       [[buffer(1)]],
    device half*       Y       [[buffer(2)]],
    constant uint32_t& out_dim [[buffer(3)]],
    constant ModelConfig& config [[buffer(SLOT_MODEL_CONFIG)]],
    constant TrainConfig& train  [[buffer(SLOT_TRAIN_CONFIG)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    uint M = train.seq_len;
    uint K = config.hidden_dim;
    uint N = out_dim;

    constexpr int TM = 64, TN = 64, TK = 32;

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(X), dextents<int32_t, 2>(M, K));
    auto tW = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(W), dextents<int32_t, 2>(K, N));

    constexpr auto desc = matmul2d_descriptor(TM, TK, TN, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> matmul_op;

    int row0 = tgid.y * TM;
    int col0 = tgid.x * TN;

    auto cT = matmul_op.get_destination_cooperative_tensor<
        decltype(tX.slice<TM, TK>(0, 0)), decltype(tW.slice<TK, TN>(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0;

    for (uint k = 0; k < K; k += TK) {
        auto slA = tX.slice<TM, TK>(row0, k);
        auto slB = tW.slice<TK, TN>(k, col0);
        matmul_op.run(slA, slB, cT);
    }

    // Store cooperative tensor to threadgroup float memory
    threadgroup float tgOut[TM * TN];
    auto tgTensor = tensor<threadgroup float, extents<int, TM, TN>, tensor_inline>(
        (threadgroup float*)tgOut, extents<int, TM, TN>());
    cT.store(tgTensor.slice<TM, TN>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Convert float → half and write to device
    for (uint idx = tid; idx < TM * TN; idx += 128) {
        uint r = idx / TN, c = idx % TN;
        uint gr = row0 + r, gc = col0 + c;
        if (gr < M && gc < N) {
            Y[gr * N + gc] = half(clamp(tgOut[r * TN + c], -HALF_SAFE, HALF_SAFE));
        }
    }
}

// ────────────────────────────────────────────────────────
// Forward Linear + Residual: Y = X @ W + residual
// ────────────────────────────────────────────────────────

kernel void linear_forward_residual(
    device const half* X        [[buffer(0)]],
    device const half* W        [[buffer(1)]],
    device half*       Y        [[buffer(2)]],
    device const half* residual [[buffer(3)]],
    constant uint32_t& out_dim  [[buffer(4)]],
    constant ModelConfig& config [[buffer(SLOT_MODEL_CONFIG)]],
    constant TrainConfig& train  [[buffer(SLOT_TRAIN_CONFIG)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    uint M = train.seq_len;
    uint K = config.hidden_dim;
    uint N = out_dim;

    constexpr int TM = 64, TN = 64, TK = 32;

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(X), dextents<int32_t, 2>(M, K));
    auto tW = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(W), dextents<int32_t, 2>(K, N));

    constexpr auto desc = matmul2d_descriptor(TM, TK, TN, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> matmul_op;

    int row0 = tgid.y * TM;
    int col0 = tgid.x * TN;

    auto cT = matmul_op.get_destination_cooperative_tensor<
        decltype(tX.slice<TM, TK>(0, 0)), decltype(tW.slice<TK, TN>(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0;

    for (uint k = 0; k < K; k += TK) {
        auto slA = tX.slice<TM, TK>(row0, k);
        auto slB = tW.slice<TK, TN>(k, col0);
        matmul_op.run(slA, slB, cT);
    }

    threadgroup float tgOut[TM * TN];
    auto tgTensor = tensor<threadgroup float, extents<int, TM, TN>, tensor_inline>(
        (threadgroup float*)tgOut, extents<int, TM, TN>());
    cT.store(tgTensor.slice<TM, TN>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < TM * TN; idx += 128) {
        uint r = idx / TN, c = idx % TN;
        uint gr = row0 + r, gc = col0 + c;
        if (gr < M && gc < N) {
            uint gi = gr * N + gc;
            float matmul_val = tgOut[r * TN + c];
            float res_val = float(residual[gi]);
            Y[gi] = half(clamp(matmul_val + res_val, -HALF_SAFE, HALF_SAFE));
        }
    }
}
