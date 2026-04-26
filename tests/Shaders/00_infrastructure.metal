/**
 * 00_infrastructure.metal
 * Pipeline Infrastructure — Utility Kernels + Initialization
 *
 * This file contains pipeline-agnostic utility kernels and
 * one-time model initialization kernels.
 *
 * ═══ Utility Kernels (used across forward/backward/optimizer) ═══
 *
 * reduce_sum:        Σ input[i] → output (atomic)
 * reduce_norm_sq:    Σ data[i]² → result (tree + atomic, gradient clipping)
 * reduce_rows_f32:   column-parallel sum of partials → weight grad
 * cast_fp32_to_fp16: float[] → half[] (4-wide unrolled)
 * vector_add_f32:    dst[i] += src[i] (residual gradient accumulation)
 * clamp_f32:         in-place symmetric clamp
 * fill_zero_f32:     zero float buffers on GPU timeline
 *
 * ═══ Init Kernels (run ONLY during model creation) ═══
 *
 * init_weights:      Box-Muller GPT-2 style N(0, 0.02 * scale)
 * init_norm_weights: all 1.0 (RMSNorm γ)
 *
 * Lifecycle: init kernels → model generate → never again
 *            utility kernels → every training step
 */

#include "00_engine_config.metal"

// ════════════════════════════════════════════════════════════
// Reductions
// ════════════════════════════════════════════════════════════

// ── Reduce Sum — Per-element atomic (loss averaging) ──
//   [0] input  — [size] float
//   [1] output — atomic float (+=)
//   [2] size   — uint32
//   Dispatch: (size, 1, 1) × 1 thread

kernel void reduce_sum(
    device const float*  input  [[buffer(0)]],
    device atomic_float* output [[buffer(1)]],
    constant uint32_t&   size   [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= size) return;
    atomic_fetch_add_explicit(output, input[gid], memory_order_relaxed);
}

// ── Reduce Norm² — Tree reduction + atomic (gradient clipping) ──
//   [0] data   — [count] float
//   [1] result — atomic float (+=)
//   [2] count  — uint32
//   Dispatch: ceil(count/256) × 256 threads

kernel void reduce_norm_sq(
    device const float* data [[buffer(0)]],
    device atomic_float* result [[buffer(1)]],
    constant uint32_t& count [[buffer(2)]],
    uint gid       [[thread_position_in_grid]],
    uint lid       [[thread_position_in_threadgroup]],
    uint tg_size   [[threads_per_threadgroup]],
    uint grid_size [[threads_per_grid]]
) {
    // Grid-stride accumulation
    float local_sum = 0.0f;
    for (uint i = gid; i < count; i += grid_size) {
        float val = data[i];
        // Skip NaN/Inf — don't contaminate norm
        if (!isnan(val) && !isinf(val)) {
            local_sum += val * val;
        }
    }

    // Threadgroup tree reduction (max 256 threads per group)
    threadgroup float shared[256];
    shared[lid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (lid < s) {
            shared[lid] += shared[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Single atomic add per threadgroup
    if (lid == 0) {
        atomic_fetch_add_explicit(result, shared[0], memory_order_relaxed);
    }
}

// ── Reduce Rows — Column-parallel sum of partials ──
//   [0] partial — [n_rows × n_cols] float
//   [1] output  — [n_cols] float (+=)
//   [2] n_rows  — uint32
//   [3] n_cols  — uint32
//   Dispatch: (n_cols, 1, 1) threads
//   NOTE: Uses +=. Host must zero output before first call
//   unless gradient accumulation across steps is intended.

kernel void reduce_rows_f32(
    device const float* partial [[buffer(0)]],
    device float*       output  [[buffer(1)]],
    constant uint32_t&  n_rows  [[buffer(2)]],
    constant uint32_t&  n_cols  [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_cols) return;
    float sum = 0.0f;
    for (uint s = 0; s < n_rows; s++) {
        sum += partial[s * n_cols + gid];
    }
    output[gid] += sum;
}

// ════════════════════════════════════════════════════════════
// Casts
// ════════════════════════════════════════════════════════════

// ── Cast fp32 → fp16 — 4-wide unrolled ──
//   [0] src   — [count] float
//   [1] dst   — [count] half
//   [2] count — uint32
//   Dispatch: ((count+3)/4, 1, 1) × 1 thread

kernel void cast_fp32_to_fp16(
    device const float* src   [[buffer(0)]],
    device half*        dst   [[buffer(1)]],
    constant uint32_t&  count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint base = gid * 4;
    if (base >= count) return;

    for (uint k = 0; k < 4 && base + k < count; k++) {
        dst[base + k] = half(src[base + k]);
    }
}

// ════════════════════════════════════════════════════════════
// Element-wise Operations
// ════════════════════════════════════════════════════════════

// ── Vector Add — dst[i] += src[i] ──
//   [0] src   — [count] float
//   [1] dst   — [count] float (dst += src)
//   [2] count — uint32
//   Dispatch: (count, 1, 1) × 1 thread

kernel void vector_add_f32(
    device const float* src   [[buffer(0)]],
    device float*       dst   [[buffer(1)]],
    constant uint32_t&  count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] += src[gid];
}

// ── Clamp — in-place symmetric clamp ──
//   [0] data    — [count] float (in-place)
//   [1] count   — uint32
//   [2] max_val — float
//   Dispatch: (count, 1, 1) × 1 thread

kernel void clamp_f32(
    device float*      data    [[buffer(0)]],
    constant uint32_t& count   [[buffer(1)]],
    constant float&    max_val [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    data[gid] = clamp(data[gid], -max_val, max_val);
}

// ── Fill Zero — in-place float buffer zeroing ──
//   [0] data  — [count] float
//   [1] count — uint32
//   Dispatch: ceil(count/256) × 256 threads

kernel void fill_zero_f32(
    device float*      data  [[buffer(0)]],
    constant uint32_t& count [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    data[gid] = 0.0f;
}

// ════════════════════════════════════════════════════════════
// Model Initialization (run once, never again)
// ════════════════════════════════════════════════════════════

// ── Weight Initialization — Box-Muller, GPT-2 style ──
// N(0, 0.02 * scale_factor)
//
// Buffer Convention: UTILITY — struct convention does not apply.
//   [0] W            — output weights [fan_in × fan_out] half
//   [1] fan_in       — uint32
//   [2] fan_out      — uint32
//   [3] seed         — uint32
//   [4] scale_factor — float

kernel void init_weights(
    device half*       W            [[buffer(0)]],
    constant uint32_t& fan_in       [[buffer(1)]],
    constant uint32_t& fan_out      [[buffer(2)]],
    constant uint32_t& seed         [[buffer(3)]],
    constant float&    scale_factor [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= fan_in * fan_out) return;

    // GPT-2-style initialization: N(0, 0.02 * scale_factor)
    // scale_factor = 1.0 for most layers
    // scale_factor = 1/sqrt(2*N_layers) for output projections (Wo, W2)
    float std = 0.02f * scale_factor;

    // Per-thread seed mixing to decorrelate adjacent threads
    uint32_t s1 = seed ^ (gid * 2654435761u);
    s1 = max(s1, 1u);
    s1 ^= s1 << 13; s1 ^= s1 >> 17; s1 ^= s1 << 5;
    s1 ^= s1 << 13; s1 ^= s1 >> 17; s1 ^= s1 << 5;
    s1 ^= s1 << 13; s1 ^= s1 >> 17; s1 ^= s1 << 5;

    // Second independent uniform for Box-Muller
    uint32_t s2 = s1;
    s2 ^= s2 << 13; s2 ^= s2 >> 17; s2 ^= s2 << 5;
    s2 ^= s2 << 13; s2 ^= s2 >> 17; s2 ^= s2 << 5;

    // Box-Muller transform: two uniforms → one Gaussian
    float u1 = (float(s1) + 1.0f) / (float(0xFFFFFFFFu) + 2.0f);
    float u2 = float(s2) / float(0xFFFFFFFFu);
    float z = sqrt(-2.0f * log(u1)) * cos(2.0f * M_PI_F * u2);

    W[gid] = half(z * std);
}

// ── Norm Weight Initialization (all 1.0) ──
//   [0] W    — [size] half
//   [1] size — uint32

kernel void init_norm_weights(
    device half*       W    [[buffer(0)]],
    constant uint32_t& size [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= size) return;
    W[gid] = half(1.0f);
}
