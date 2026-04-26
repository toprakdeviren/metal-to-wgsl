/**
 * 01_normalization.metal
 * Step 1: RMSNorm — Stabilize Activations
 *
 * Applied before every transformer layer.
 * y = x * rsqrt(mean(x²) + ε) * weight
 *
 * Buffer Convention:
 *   [0] input   — [seq_len × hidden_dim] half
 *   [1] output  — [seq_len × hidden_dim] half
 *   [2] weight  — [hidden_dim] half (gamma, initialized to 1.0)
 *   [29] ModelConfig — hidden_dim, rms_eps
 *   [30] TrainConfig — seq_len
 *
 * Dispatch: (1, seq_len, 1) threadgroups × (tg_size, 1, 1) threads
 *   tgp.y = sequence position (1 threadgroup = 1 row)
 *   tid   = linearized thread index within row
 *
 * Precondition: hidden_dim must be even (half2 vectorization)
 */

#include "00_engine_config.metal"

// ────────────────────────────────────────────────────────
// RMS LayerNorm — half2 vectorized, SIMD + cross-SIMD reduction
// ────────────────────────────────────────────────────────

kernel void rms_norm(device const half *input [[buffer(0)]],
                     device half *output [[buffer(1)]],
                     device const half *weight [[buffer(2)]],
                     constant ModelConfig &config [[buffer(SLOT_MODEL_CONFIG)]],
                     constant TrainConfig &train [[buffer(SLOT_TRAIN_CONFIG)]],
                     uint2 tgp [[threadgroup_position_in_grid]],
                     uint2 tid [[thread_position_in_threadgroup]],
                     uint2 tg_dims [[threads_per_threadgroup]]) {
  uint seq_len = train.seq_len;
  uint hidden_dim = config.hidden_dim;
  float eps = config.rms_eps;
  uint hd2 = hidden_dim >> 1; // precondition: even

  uint seq_idx = tgp.y; // 1 threadgroup = 1 row
  if (seq_idx >= seq_len)
    return;

  // Linearize thread position (safe for any threadgroup shape)
  uint tid_linear = tid.x + tid.y * tg_dims.x;
  uint tg_total = tg_dims.x * tg_dims.y;

  // half2 pointer domain — 2x bandwidth, half the iterations
  device const half2 *row_in =
      (device const half2 *)(input + seq_idx * hidden_dim);
  device half2 *row_out = (device half2 *)(output + seq_idx * hidden_dim);
  device const half2 *w2 = (device const half2 *)weight;

  // Cross-SIMD scratch — function scope
  threadgroup float shared_sum[64]; // supports tg_total up to 2048

  // ── Phase 1: Grid-stride sum of squares (half2 → float2) ──
  float sum_sq = 0.0f;
  for (uint i = tid_linear; i < hd2; i += tg_total) {
    float2 v = float2(row_in[i]);
    sum_sq += dot(v, v);
  }

  // ── Phase 2: SIMD reduction ──
  sum_sq = simd_sum(sum_sq);

  // ── Phase 3: Cross-SIMD reduction ──
  uint num_simds = (tg_total + 31) / 32;
  float total_sum_sq;

  if (num_simds == 1) {
    total_sum_sq = sum_sq; // simd_sum already replicated
  } else {
    uint simd_idx = tid_linear / 32;
    uint simd_lane = tid_linear % 32;

    if (simd_lane == 0) {
      shared_sum[simd_idx] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid_linear < 32) {
      float val = (tid_linear < num_simds) ? shared_sum[tid_linear] : 0.0f;
      val = simd_sum(val);
      if (tid_linear == 0)
        shared_sum[0] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total_sum_sq = shared_sum[0];
  }

  // ── Phase 4: Scale & write (half2 vectorized) ──
  float rms = rsqrt(total_sum_sq * config.inv_hidden_dim + eps);

  for (uint i = tid_linear; i < hd2; i += tg_total) {
    float2 x = float2(row_in[i]);
    float2 g = float2(w2[i]);
    float2 normed = x * rms * g;
    normed = clamp(normed, float2(-HALF_SAFE), float2(HALF_SAFE));
    row_out[i] = half2(normed);
  }
}
