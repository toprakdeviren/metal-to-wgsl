/**
 * 10_backward_norm_embedding.metal
 * Step 10: Backward — RMSNorm + Embedding Gradients + Utilities
 *
 * rms_norm_backward:  full RMSNorm gradient with coupling term
 * reduce_rows_f32:    column-wise reduction of per-token partials → weight grad
 * embedding_backward: atomic scatter-add for embedding table gradients
 * vector_add_f32:     residual gradient accumulation (dst += src)
 *
 * Buffer Convention (rms_norm_backward):
 *   [0] input              — [seq_len × d_model] half (saved forward input)
 *   [1] weight             — [d_model] half (norm weight γ)
 *   [2] grad_output        — [seq_len × d_model] float (upstream gradient)
 *   [3] grad_input         — [seq_len × d_model] float (output)
 *   [4] grad_weight_partial — [seq_len × d_model] float (per-token weight grad)
 *   [29] ModelConfig   [30] TrainConfig
 *
 *   Dispatch: (seq_len, 1, 1) × (min(d_model, 256), 1, 1) threads
 *
 * Buffer Convention (reduce_rows_f32):
 *   [0] partial — [n_rows × n_cols] float
 *   [1] output  — [n_cols] float (+=)
 *   [2] n_rows  — uint32
 *   [3] n_cols  — uint32
 *
 *   Dispatch: (n_cols, 1, 1) threads
 *
 * Buffer Convention (embedding_backward):
 *   [0] tokens         — [seq_len] uint32
 *   [1] grad_output    — [seq_len × d_model] float
 *   [2] grad_embedding — [vocab_size × d_model] atomic float (+=)
 *   [29] ModelConfig   [30] TrainConfig
 *
 *   Dispatch: (d_model, seq_len, 1) threads
 *
 * Buffer Convention (vector_add_f32):
 *   [0] src   — [count] float
 *   [1] dst   — [count] float (dst += src)
 *   [2] count — uint32
 *
 *   Dispatch: (count, 1, 1) threads
 */

#include "00_engine_config.metal"

// ────────────────────────────────────────────────────────
// RMSNorm Backward — Per-Row Gradient + Weight Grad Partial
//
// Forward:  y = (x / rms(x)) * γ
//   where rms(x) = sqrt(mean(x²) + ε)
//
// Backward:
//   grad_x = inv_rms * (g*w - x * mean(g*w*x) / rms²)
//   grad_w_partial[s,i] = g[s,i] * x[s,i] * inv_rms
//
// 2-level SIMD reduction (simd_sum + cross-group)
// ────────────────────────────────────────────────────────

kernel void rms_norm_backward(
    device const half*  input       [[buffer(0)]],
    device const half*  weight      [[buffer(1)]],
    device const float* grad_output [[buffer(2)]],
    device float*       grad_input  [[buffer(3)]],
    device float* grad_weight_partial [[buffer(4)]],  // [seq_len × d_model]
    constant ModelConfig& model [[buffer(SLOT_MODEL_CONFIG)]],
    constant TrainConfig& train [[buffer(SLOT_TRAIN_CONFIG)]],
    uint gid_x  [[threadgroup_position_in_grid]],
    uint tid_x   [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    const uint seq_idx = gid_x;
    const uint D       = model.hidden_dim;
    const float eps    = model.rms_eps;

    if (seq_idx >= train.seq_len) return;

    device const half*  row      = input + seq_idx * D;
    device const float* grad_row = grad_output + seq_idx * D;

    // ── Pass 1: compute sum(x²) and sum(g*w*x) via grid-stride ──
    float local_sq  = 0.0f;
    float local_gwx = 0.0f;

    for (uint i = tid_x; i < D; i += tg_size) {
        float x_i = float(row[i]);
        float w_i = float(weight[i]);
        float g_i = grad_row[i];
        // NaN guard on upstream gradient
        g_i = select(g_i, 0.0f, isnan(g_i) || isinf(g_i));
        local_sq  += x_i * x_i;
        local_gwx += g_i * w_i * x_i;
    }

    // ── 2-level SIMD reduction ──
    float sum_sq  = simd_sum(local_sq);
    float sum_gwx = simd_sum(local_gwx);

    threadgroup float shared_sq[32];
    threadgroup float shared_gwx[32];

    uint lane    = tid_x % 32;
    uint sg_id   = tid_x / 32;
    uint n_sg    = (tg_size + 31) / 32;

    if (lane == 0) {
        shared_sq[sg_id]  = sum_sq;
        shared_gwx[sg_id] = sum_gwx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float v_sq  = (tid_x < n_sg) ? shared_sq[tid_x]  : 0.0f;
        float v_gwx = (tid_x < n_sg) ? shared_gwx[tid_x] : 0.0f;
        v_sq  = simd_sum(v_sq);
        v_gwx = simd_sum(v_gwx);
        if (tid_x == 0) {
            shared_sq[0]  = v_sq;
            shared_gwx[0] = v_gwx;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq  = shared_sq[0];
    float inv_d     = 1.0f / float(D);
    float mean_gwx  = shared_gwx[0] * inv_d;

    float rms_sq    = total_sq * inv_d + eps;
    float inv_rms   = rsqrt(rms_sq);
    // NaN guard: if input is all-zero, rms_sq ≈ eps, inv_rms is finite
    inv_rms = select(inv_rms, 0.0f, isnan(inv_rms) || isinf(inv_rms));

    // ── Pass 2: compute grad_input and grad_weight_partial ──
    for (uint i = tid_x; i < D; i += tg_size) {
        float x_i = float(row[i]);
        float w_i = float(weight[i]);
        float g_i = grad_row[i];
        g_i = select(g_i, 0.0f, isnan(g_i) || isinf(g_i));

        // Full RMSNorm gradient with coupling term:
        // grad_x[i] = inv_rms * (g[i]*w[i] - x[i] * mean(g*w*x) / rms²)
        float grad_x = (g_i * w_i - x_i * mean_gwx / rms_sq) * inv_rms;
        // No clamp — overflow caught at host level via gradient clipping
        bool bad_x = isnan(grad_x) || isinf(grad_x);
        grad_input[seq_idx * D + i] = select(grad_x, 0.0f, bad_x);

        // Weight gradient partial: will be reduced across seq_len by reduce_rows
        float grad_w_val = g_i * x_i * inv_rms;
        bool bad_w = isnan(grad_w_val) || isinf(grad_w_val);
        grad_weight_partial[seq_idx * D + i] = select(grad_w_val, 0.0f, bad_w);
    }
}

// reduce_rows_f32 and vector_add_f32 moved to 00_infrastructure.metal

// ────────────────────────────────────────────────────────
// Embedding Backward — Atomic Scatter-Add
// Each token scatters its gradient (scaled by emb_scale) to the embedding table
//
// Dispatch: (d_model, seq_len, 1) threads
// ────────────────────────────────────────────────────────

kernel void embedding_backward(
    device const uint32_t* tokens         [[buffer(0)]],
    device const float*    grad_output    [[buffer(1)]],
    device atomic_float*   grad_embedding [[buffer(2)]],
    constant ModelConfig& model [[buffer(SLOT_MODEL_CONFIG)]],
    constant TrainConfig& train [[buffer(SLOT_TRAIN_CONFIG)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint dim_idx = gid.x;
    uint seq_idx = gid.y;
    uint D       = model.hidden_dim;
    uint S       = train.seq_len;
    uint V       = model.vocab_size;

    if (seq_idx >= S || dim_idx >= D) return;

    uint32_t token = tokens[seq_idx];
    // OOB guard: prevent out-of-bounds write to grad_embedding
    if (token >= V) return;

    float grad = grad_output[seq_idx * D + dim_idx];

    // Skip NaN/Inf — don't contaminate embedding table
    if (isnan(grad) || isinf(grad)) return;

    // Scale from config (matches forward: y = embedding[token] * emb_scale)
    float scale = model.emb_scale;

    atomic_fetch_add_explicit(&grad_embedding[token * D + dim_idx],
                              grad * scale, memory_order_relaxed);
}

