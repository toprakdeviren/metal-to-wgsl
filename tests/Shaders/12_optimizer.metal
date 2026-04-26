/**
 * 11_optimizer.metal
 * Step 11: AdamW Optimizer
 *
 * adamw_update: fused AdamW step + fp32→fp16 cast + grad zeroing
 * finalize_grad_stats: normSq -> gradNorm + clipScale
 *
 * Utility kernels (reduce_norm_sq, reduce_sum, cast_fp32_to_fp16,
 * clamp_f32) moved to 00_infrastructure.metal.
 *
 * Buffer Convention (adamw_update):
 *   [0] master_weight — [size] float (fp32 master copy)
 *   [1] grad          — [size] float (gradient, zeroed after update)
 *   [2] m             — [size] float (first moment)
 *   [3] v             — [size] float (second moment)
 *   [4] fp16_weight   — [size] half (inference copy, written after update)
 *   [5] param_count   — uint32 (constant: number of parameters)
 *   [6] grad_stats    — [2] float = [grad_norm, clip_scale]
 *   [30] TrainConfig  (lr, beta1/2, weight_decay, beta1/2_t)
 *
 *   Dispatch: ((param_count+3)/4, 1, 1) threads
 */

#include "00_engine_config.metal"

constant constexpr float ADAM_EPS = 1e-8f;

kernel void finalize_grad_stats(
    device const float* norm_sq [[buffer(0)]],
    device float*       grad_stats [[buffer(1)]],
    constant float&     max_grad_norm [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0) return;

    float normSq = max(norm_sq[0], 0.0f);
    float gradNorm = sqrt(normSq);
    float clipScale = min(1.0f, max_grad_norm / max(gradNorm, 1e-6f));

    grad_stats[0] = gradNorm;
    grad_stats[1] = clipScale;
}

// ────────────────────────────────────────────────────────
// AdamW Update — Fused: optimize + cast + zero grad
//
// AdamW (decoupled weight decay):
//   m = β₁ * m + (1 - β₁) * g
//   v = β₂ * v + (1 - β₂) * g²
//   m̂ = m / (1 - β₁ᵗ)
//   v̂ = v / (1 - β₂ᵗ)
//   w = w - lr * (m̂ / (√v̂ + ε) + λ * w)
//
// float4 vectorized: 128-bit aligned memory access
//
// Host preconditions:
//   - master_weight, grad, m, v buffers must be 16-byte aligned
//     (MTLBuffer guarantees this, but manual sub-offsets would break it)
//   - fp16_weight must be 8-byte aligned (for half4 access)
//   - param_count need NOT be multiple of 4 (tail path handles remainder)
//
// Performance notes:
//   - bias correction (1/(1-β^t)) computed once per thread, hoisted to
//     register by compiler — negligible cost vs per-element work
//   - clip_scale fused: avoids separate clamp kernel dispatch
// ────────────────────────────────────────────────────────

kernel void adamw_update(
    device float*  master_weight [[buffer(0)]],
    device float*  grad          [[buffer(1)]],
    device float*  m             [[buffer(2)]],
    device float*  v             [[buffer(3)]],
    device half*   fp16_weight   [[buffer(4)]],
    constant uint32_t& size      [[buffer(5)]],
    device const float* grad_stats [[buffer(6)]],
    constant TrainConfig& train  [[buffer(SLOT_TRAIN_CONFIG)]],
    uint gid [[thread_position_in_grid]]
) {
    uint base = gid * 4;
    if (base >= size) return;

    // Read optimizer params from TrainConfig
    const float lr           = train.lr;
    const float beta1        = train.beta1;
    const float beta2        = train.beta2;
    const float weight_decay = train.weight_decay;
    const float beta1_t      = train.beta1_t;
    const float beta2_t      = train.beta2_t;
    const float clip_scale   = grad_stats[1];

    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;
    const float b1t_corr     = 1.0f / (1.0f - beta1_t);
    const float b2t_corr     = 1.0f / (1.0f - beta2_t);

    // Tail: scalar path for remainder elements
    if (base + 4 > size) {
        for (uint id = base; id < size; id++) {
            float g = grad[id];
            g = select(g, 0.0f, isnan(g) || isinf(g));
            g *= clip_scale;

            float m_old = m[id], v_old = v[id], w = master_weight[id];

            float m_new = fma(beta1, m_old, one_minus_b1 * g);
            float v_new = fma(beta2, v_old, one_minus_b2 * g * g);

            float m_hat = m_new * b1t_corr;
            float v_hat = max(v_new * b2t_corr, 0.0f);

            // AdamW: w -= lr * (adam_update + weight_decay * w)
            float update = lr * (m_hat / (sqrt(v_hat) + ADAM_EPS) + weight_decay * w);

            if (!isnan(update) && !isinf(update)) w -= update;

            master_weight[id] = w;
            m[id] = m_new;
            v[id] = v_new;
            fp16_weight[id] = half(w);
            grad[id] = 0.0f;
        }
        return;
    }

    // ── Main path: true 128-bit vectorized memory access ──
    device float4* w4 = (device float4*)(master_weight + base);
    device float4* g4 = (device float4*)(grad + base);
    device float4* m4 = (device float4*)(m + base);
    device float4* v4 = (device float4*)(v + base);

    float4 g_vec = g4[0];

    // Vectorized NaN/Inf guard + clip
    g_vec = select(g_vec, float4(0.0f), isnan(g_vec) || isinf(g_vec));
    g_vec *= clip_scale;

    float4 m_old = m4[0];
    float4 v_old = v4[0];
    float4 w_old = w4[0];

    // Vectorized moment updates
    float4 m_new = fma(float4(beta1), m_old, float4(one_minus_b1) * g_vec);
    float4 v_new = fma(float4(beta2), v_old, float4(one_minus_b2) * g_vec * g_vec);

    // Bias correction
    float4 m_hat = m_new * b1t_corr;
    float4 v_hat = max(v_new * b2t_corr, float4(0.0f));

    // AdamW: w -= lr * (m̂/(√v̂ + ε) + λ*w)
    float4 adam_step = m_hat / (sqrt(v_hat) + float4(ADAM_EPS));
    float4 update = float4(lr) * (adam_step + float4(weight_decay) * w_old);

    // Vectorized NaN/Inf guard on update
    float4 w_new = select(w_old - update, w_old, isnan(update) || isinf(update));

    w4[0] = w_new;
    m4[0] = m_new;
    v4[0] = v_new;

    // Fused: cast to fp16 (no clamp — if w is finite, half() handles range)
    device half4* fp16_4 = (device half4*)(fp16_weight + base);
    fp16_4[0] = half4(w_new);

    // Zero gradient for next step
    g4[0] = float4(0.0f);
}
