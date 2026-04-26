/**
 * 07_backward_linear.metal
 * Step 7: Linear Layer Backward — Weight & Input Gradients
 *
 * Forward: Y = X @ W         [seq_len × in_dim] @ [in_dim × out_dim]
 * Backward:
 *   grad_W     = X^T @ grad_Y   [in_dim × out_dim]  (weight update)
 *   grad_X     = grad_Y @ W^T   [seq_len × in_dim]  (chain rule to prev layer)
 *
 * Mixed precision: X/W in fp16, gradients & accumulation in fp32.
 * fp32 staging to fp16 threadgroup (no clamp — overflow handled externally).
 * fp32 cooperative tensor accumulation for training stability.
 * Accumulation += (not overwrite) for grad_weight to support gradient accumulation.
 *
 * Uses Metal 4 cooperative tensors + MPP for tiled GEMM.
 *
 * ──────────────────────────────────────────────────────────
 * linear_backward_weight:
 *   grad_W = X^T @ grad_Y   (transposeA=true)
 *
 *   [0] X          — [seq_len × in_dim] half (saved forward input)
 *   [1] grad_Y     — [seq_len × out_dim] float (upstream gradient)
 *   [2] grad_W     — [in_dim × out_dim] float (output, += accumulated)
 *   [3] LinearDims — {seq_len, in_dim, out_dim}
 *
 *   Dispatch: ((out_dim+63)/64, (in_dim+63)/64) × 128 threads
 *
 * ──────────────────────────────────────────────────────────
 * linear_backward_input:
 *   grad_X = grad_Y @ W^T   (transposeB=true)
 *
 *   [0] grad_Y     — [seq_len × out_dim] float
 *   [1] W          — [in_dim × out_dim] half
 *   [2] grad_X     — [seq_len × in_dim] float (output, overwrite)
 *   [3] LinearDims — {seq_len, in_dim, out_dim}
 *
 *   Dispatch: ((in_dim+63)/64, (seq_len+63)/64) × 128 threads
 *
 * Host Preconditions:
 *   - in_dim must be multiple of TK (32)
 *   - out_dim must be multiple of TK (32)
 */

#include "00_engine_config.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// ────────────────────────────────────────────────────────
// Linear Backward Weight
// grad_W = X^T @ grad_Y     (transposeA=true)
// fp32 accumulation, fp32 store → grad_weight +=
// ────────────────────────────────────────────────────────

kernel void linear_backward_weight(
    device const half*  input       [[buffer(0)]],
    device const float* grad_output [[buffer(1)]],
    device float*       grad_weight [[buffer(2)]],
    constant LinearDims& dims       [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    uint seq_len = dims.seq_len;
    uint in_dim  = dims.in_dim;
    uint out_dim = dims.out_dim;

#if DEBUG
    // Host must ensure dims are TK-aligned; bail if violated
    if ((in_dim & 31) || (out_dim & 31)) return;
#endif

    // A = input [seq_len × in_dim], read transposed (transposeA=true)
    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(input), dextents<int32_t, 2>(seq_len, in_dim));

    // grad_output → staged to threadgroup fp16 (TK × TN tiles)
    threadgroup half tgGrad[32 * 64];   // TK × TN = 4KB

    constexpr int TM = 64, TN = 64, TK = 32;
    constexpr auto desc = matmul2d_descriptor(TM, TK, TN, true, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> matmul_op;

    int row0 = tgid.y * TM;   // in_dim tile row
    int col0 = tgid.x * TN;   // out_dim tile col

    auto tgGradTensor = tensor<threadgroup half, extents<int, TK, TN>, tensor_inline>(
        (threadgroup half*)tgGrad, extents<int, TK, TN>());

    // fp32 accumulation — critical for training stability
    auto cT = matmul_op.get_destination_cooperative_tensor<
        decltype(A.slice<TK, TM>(0, 0)), decltype(tgGradTensor.slice<TK, TN>(0, 0)), float>();

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0;

    // Accumulate over seq_len (K dimension)
    for (uint s = 0; s < seq_len; s += TK) {
        // Stage grad_output fp32 → fp16 threadgroup tile (no clamp — overflow
        // is handled externally via gradient clipping before backward pass)
        for (uint idx = tid; idx < TK * TN; idx += 128) {
            uint r = idx / TN, c = idx % TN;
            uint sr = s + r, gc = col0 + c;
            half val = half(0);
            if (sr < seq_len && gc < out_dim) {
                val = half(grad_output[sr * out_dim + gc]);
            }
            tgGrad[r * TN + c] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto mA = A.slice<TK, TM>(s, row0);
        auto mB = tgGradTensor.slice<TK, TN>(0, 0);
        matmul_op.run(mA, mB, cT);
        // No barrier needed here — run() operates on cooperative tensors,
        // not threadgroup memory. Barrier is only needed before next staging load.
    }

    // Store result tile → fp32 device memory (+=)
    threadgroup float tgOut[TM * TN];   // 16KB
    auto outTensor = tensor<threadgroup float, extents<int, TM, TN>, tensor_inline>(
        (threadgroup float*)tgOut, extents<int, TM, TN>());
    cT.store(outTensor.slice<TM, TN>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < TM * TN; idx += 128) {
        uint r = idx / TN, c = idx % TN;
        uint gr = row0 + r, gc = col0 + c;
        if ((int)gr < (int)in_dim && (int)gc < (int)out_dim) {
            grad_weight[gr * out_dim + gc] += tgOut[r * TN + c];
        }
    }
}

// ────────────────────────────────────────────────────────
// Linear Backward Input
// grad_X = grad_Y @ W^T     (transposeB=true)
// fp32 accumulation, fp32 store → grad_input (overwrite)
// ────────────────────────────────────────────────────────

kernel void linear_backward_input(
    device const float* grad_output [[buffer(0)]],
    device const half*  weight      [[buffer(1)]],
    device float*       grad_input  [[buffer(2)]],
    constant LinearDims& dims       [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    uint seq_len = dims.seq_len;
    uint in_dim  = dims.in_dim;
    uint out_dim = dims.out_dim;

#if DEBUG
    if ((in_dim & 31) || (out_dim & 31)) return;
#endif

    // B = weight [in_dim × out_dim], read transposed (transposeB=true)
    auto B = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(weight), dextents<int32_t, 2>(in_dim, out_dim));

    // grad_output → staged to threadgroup fp16 (TM × TK tiles)
    threadgroup half tgGrad[64 * 32];   // TM × TK = 4KB

    constexpr int TM = 64, TN = 64, TK = 32;
    constexpr auto desc = matmul2d_descriptor(TM, TK, TN, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> matmul_op;

    int row0 = tgid.y * TM;   // seq_len tile row
    int col0 = tgid.x * TN;   // in_dim tile col

    auto tgGradTensor = tensor<threadgroup half, extents<int, TM, TK>, tensor_inline>(
        (threadgroup half*)tgGrad, extents<int, TM, TK>());

    // fp32 accumulation — critical for training stability
    auto cT = matmul_op.get_destination_cooperative_tensor<
        decltype(tgGradTensor.slice<TM, TK>(0, 0)), decltype(B.slice<TN, TK>(0, 0)), float>();

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0;

    // Accumulate over out_dim (K dimension)
    for (uint j = 0; j < out_dim; j += TK) {
        // Stage grad_output fp32 → fp16 threadgroup tile (no clamp)
        for (uint idx = tid; idx < TM * TK; idx += 128) {
            uint r = idx / TK, c = idx % TK;
            uint sr = row0 + r, gc = j + c;
            if (sr < seq_len && gc < out_dim) {
                tgGrad[r * TK + c] = half(grad_output[sr * out_dim + gc]);
            } else {
                tgGrad[r * TK + c] = half(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto mA = tgGradTensor.slice<TM, TK>(0, 0);
        auto mB = B.slice<TN, TK>(col0, j);
        matmul_op.run(mA, mB, cT);
    }

    // Store result tile → fp32 device memory (overwrite)
    threadgroup float tgOut[TM * TN];   // 16KB
    auto outTensor = tensor<threadgroup float, extents<int, TM, TN>, tensor_inline>(
        (threadgroup float*)tgOut, extents<int, TM, TN>());
    cT.store(outTensor.slice<TM, TN>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < TM * TN; idx += 128) {
        uint r = idx / TN, c = idx % TN;
        uint gr = row0 + r, gc = col0 + c;
        if ((int)gr < (int)seq_len && (int)gc < (int)in_dim) {
            grad_input[gr * in_dim + gc] = tgOut[r * TN + c];
        }
    }
}
