/**
 * 05_output_projection.metal
 * Step 5: Output Projection — Hidden → Logits
 *
 * Projects the D-dimensional hidden state to vocab-sized logits.
 * For each token position: "What could the next token be?"
 *
 * logits = final_normed_hidden @ lm_head   [D → V]
 *
 * CRITICAL: Logits are written as fp32 (not half).
 * Why? Cross-entropy loss computes softmax(logits) which contains exp().
 * Small logit differences → large probability differences.
 * Half precision (6.5 digits) cannot preserve this sensitivity.
 * Float (15.9 digits) keeps logits precise → more stable training.
 *
 * Uses Metal 4 cooperative tensors + MPP for tiled GEMM.
 * Accumulation AND output in float.
 *
 * Buffer Convention:
 *   [0] X        — [seq_len × hidden_dim] half (final normed hidden state)
 *   [1] W        — [hidden_dim × vocab_size] half (LM head weight)
 *   [2] logits   — [seq_len × vocab_size] float (fp32 logits for CE loss)
 *   [29] ModelConfig — hidden_dim, vocab_size
 *   [30] TrainConfig — seq_len
 *
 * Dispatch: ((vocab_size+63)/64, (seq_len+63)/64) × 128 threads
 *
 * Host Preconditions:
 *   - hidden_dim must be multiple of TK (32)
 *   - vocab_size does NOT need padding (epilogue has bounds check)
 *   - logits buffer must be float (4 bytes per element)
 */

#include "00_engine_config.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// ────────────────────────────────────────────────────────
// Output Projection — float accumulator + float output
// logits written as fp32 for cross-entropy loss precision
// Dispatch: ((vocab_size+63)/64, (seq_len+63)/64) × 128
// ────────────────────────────────────────────────────────

kernel void output_projection(
    device const half*  X      [[buffer(0)]],
    device const half*  W      [[buffer(1)]],
    device float*       logits [[buffer(2)]],
    constant ModelConfig& config [[buffer(SLOT_MODEL_CONFIG)]],
    constant TrainConfig& train  [[buffer(SLOT_TRAIN_CONFIG)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    uint seq_len    = train.seq_len;
    uint d_model    = config.hidden_dim;
    uint vocab_size = config.vocab_size;

    constexpr int TM = 64, TN = 64, TK = 32;

    #if DEBUG
    if (d_model & (TK - 1)) return;   // uniform: all threads exit together
    #endif

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(X), dextents<int32_t, 2>(seq_len, d_model));
    auto tW = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(W), dextents<int32_t, 2>(d_model, vocab_size));

    constexpr auto desc = matmul2d_descriptor(TM, TK, TN, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> matmul_op;

    int row0 = tgid.y * TM;
    int col0 = tgid.x * TN;

    // Float cooperative tensor — fp32 precision preserved end-to-end
    auto cT = matmul_op.get_destination_cooperative_tensor<
        decltype(tX.slice<TM, TK>(0, 0)), decltype(tW.slice<TK, TN>(0, 0)), float>();

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0;

    for (uint k = 0; k < d_model; k += TK) {
        auto mA = tX.slice<TM, TK>(row0, k);
        auto mB = tW.slice<TK, TN>(k, col0);
        matmul_op.run(mA, mB, cT);
    }

    // Epilogue: cooperative tensor → threadgroup → fp32 device memory
    threadgroup float tgOut[TM * TN];
    auto outTensor = tensor<threadgroup float, extents<int, TM, TN>, tensor_inline>(
        (threadgroup float*)tgOut, extents<int, TM, TN>());
    cT.store(outTensor.slice<TM, TN>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Write fp32 logits — NO half conversion (CE loss precision)
    for (uint idx = tid; idx < TM * TN; idx += 128) {
        uint r = idx / TN, c = idx % TN;
        uint gr = row0 + r, gc = col0 + c;
        if (gr < seq_len && gc < vocab_size) {
            logits[gr * vocab_size + gc] = tgOut[r * TN + c];
        }
    }
}
