/**
 * 06_loss.metal
 * Step 6: Cross-Entropy Loss + Gradient (Fused)
 *
 * loss[s] = -log(softmax(logits[s])[target[s]])
 * dLogits[s,j] = softmax(logits[s])[j] - one_hot(target[s])[j]
 *
 * Both computed in a single pass — avoids re-reading logits for backward.
 *
 * Uses numerically stable log-sum-exp:
 *   max_val  = max(logits[s])
 *   sum_exp  = Σ exp(logits[s,j] - max_val)
 *   prob_j   = exp(logits[s,j] - max_val) / sum_exp
 *   loss[s]  = -log(prob[target])
 *   dLogits[s,j] = prob_j - (j == target ? 1 : 0)
 *
 * All computation in fp32 (logits fp32 from output_projection).
 *
 * Buffer Convention:
 *   [0] logits   — [seq_len × vocab_size] float (input, fp32)
 *   [1] targets  — [seq_len] uint32 (ground truth token IDs)
 *   [2] losses   — [seq_len] float (per-token loss)
 *   [3] dLogits  — [seq_len × vocab_size] float (gradient output, fp32)
 *   [29] ModelConfig — vocab_size
 *   [30] TrainConfig — seq_len
 *
 * Dispatch: (seq_len, 1, 1) threadgroups × (256, 1, 1) threads
 *   gid = sequence position (1 threadgroup = 1 row)
 *
 * Host Preconditions:
 *   - tg_size must be 256 (reduction assumes power-of-2)
 *   - target < vocab_size (kernel writes loss=0 and zero grad on OOB)
 */

#include "00_engine_config.metal"

// ────────────────────────────────────────────────────────
// Cross-Entropy Loss + Gradient (Fused, SIMD Reduction)
// Single pass: log-sum-exp → loss + softmax → dLogits
// ────────────────────────────────────────────────────────

kernel void cross_entropy_loss(
    device const float*    logits   [[buffer(0)]],
    device const uint32_t* targets  [[buffer(1)]],
    device float*          losses   [[buffer(2)]],
    device float*          dLogits  [[buffer(3)]],
    constant ModelConfig& config    [[buffer(SLOT_MODEL_CONFIG)]],
    constant TrainConfig& train     [[buffer(SLOT_TRAIN_CONFIG)]],
    uint gid     [[threadgroup_position_in_grid]],
    uint tid_x   [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    uint seq_len    = train.seq_len;
    uint vocab_size = config.vocab_size;

    uint row = gid;
    if (row >= seq_len) return;
    if (tg_size != 256) return;   // kernel contract: 256 threads exactly
    if (vocab_size == 0) return;  // degenerate config safety

    device const float* in_row = logits + row * vocab_size;
    device float* grad_row     = dLogits + row * vocab_size;

    // OOB target: write zero loss + zero gradient, fail-fast
    uint32_t target = targets[row];
    if (target >= vocab_size) {
        if (tid_x == 0) losses[row] = 0.0f;
        for (uint j = tid_x; j < vocab_size; j += tg_size) {
            grad_row[j] = 0.0f;
        }
        return;
    }

    threadgroup float shared[8];   // 256 threads / 32 lanes = 8 SIMDs

    // ── Phase 1: Find max logit (SIMD reduction) ──
    float local_max = -INFINITY;
    for (uint j = tid_x; j < vocab_size; j += tg_size) {
        local_max = max(local_max, in_row[j]);
    }
    local_max = simd_max(local_max);

    uint simd_id = tid_x / 32;
    uint lane_id = tid_x % 32;
    if (lane_id == 0) shared[simd_id] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        float v = (lane_id < 8) ? shared[lane_id] : -INFINITY;
        v = simd_max(v);
        if (lane_id == 0) shared[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_val = shared[0];

    // ── Phase 2: Sum exp(logit - max) (SIMD reduction) ──
    float local_sum = 0.0f;
    for (uint j = tid_x; j < vocab_size; j += tg_size) {
        local_sum += exp(in_row[j] - max_val);
    }
    local_sum = simd_sum(local_sum);

    if (lane_id == 0) shared[simd_id] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        float v = (lane_id < 8) ? shared[lane_id] : 0.0f;
        v = simd_sum(v);
        if (lane_id == 0) shared[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum_exp = fmax(shared[0], 1e-10f);

    // ── Phase 3: Compute loss ──
    if (tid_x == 0) {
        float log_softmax = in_row[target] - max_val - log(sum_exp);
        losses[row] = -log_softmax;
    }

    // ── Phase 4: Write gradient = (softmax - one_hot) / norm ──
    // Mean normalization: use valid_tokens when padding present, else seq_len
    float inv_sum  = 1.0f / sum_exp;
    uint norm = (train.valid_tokens > 0) ? train.valid_tokens : seq_len;
    float inv_norm = 1.0f / float(norm);
    for (uint j = tid_x; j < vocab_size; j += tg_size) {
        float prob = exp(in_row[j] - max_val) * inv_sum;
        float one  = select(0.0f, 1.0f, j == target);   // branchless one_hot
        grad_row[j] = (prob - one) * inv_norm;
    }
}
