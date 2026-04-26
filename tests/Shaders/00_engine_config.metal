/**
 * engine_config.metal
 * MetalFoundry — Engine ABI Contract
 *
 * This file defines shared config structs and buffer slot conventions
 * used by ALL kernels. Every .metal file includes this header.
 *
 * Rules:
 *   1. Structs must match their Swift counterparts byte-for-byte
 *   2. Preserve padding when adding new fields (alignment assertion)
 *   3. Slot numbers NEVER change — ABI stability
 *
 * Alignment policy:
 *   - ModelConfig:  32 bytes (16-byte aligned, argument buffer ready)
 *   - TrainConfig:  48 bytes (4-byte aligned, 16-byte boundary)
 *   - Per-kernel:   16 bytes minimum (16-byte aligned)
 */

#ifndef METALFOUNDRY_ENGINE_CONFIG_METAL
#define METALFOUNDRY_ENGINE_CONFIG_METAL

#include <metal_stdlib>
using namespace metal;

// ════════════════════════════════════════════════════════════
// Metal Version Detection
// ════════════════════════════════════════════════════════════
//
// MSL 4.0 (__METAL_VERSION__ >= 400) — macOS 26+
//   cooperative_tensor, tensor_handle, tensor_inline
//   Used by GEMM-heavy kernels (attention, ffn, backward)
//
// MSL 3.x — fallback for non-Metal 4 devices

#if __METAL_VERSION__ >= 400
    #define METAL4_AVAILABLE 1
#else
    #define METAL4_AVAILABLE 0
#endif

// ════════════════════════════════════════════════════════════
// Buffer Slot Convention
// ════════════════════════════════════════════════════════════
//
// Slot 0–28:  Tensor I/O (varies per kernel)
// Slot 29:    ModelConfig (model constants, set once)
// Slot 30:    TrainConfig (updated every step)
//
// These slot numbers are ABI. Changing them breaks all kernels
// and the host dispatcher.
//
// Note: Metal max buffer index = 30 (31 slots total, 0–30).
// buffer(31) is out of bounds and will fail to compile.

#define SLOT_MODEL_CONFIG  29
#define SLOT_TRAIN_CONFIG  30

// ════════════════════════════════════════════════════════════
// ModelConfig — Model Constants (32 bytes)
// ════════════════════════════════════════════════════════════
//
// Immutable after model load. Generated as a single MTLBuffer
// and reused across all kernel dispatches.
//
// Derived fields are NOT stored here:
//   head_dim = hidden_dim / num_heads  → computed in kernel (HEAD_DIM macro)
//   num_layers → kernel-agnostic, host controls dispatch count
//
// Host preconditions:
//   vocab_size > 0  (otherwise min(t, vocab_size-1) underflows)
//   num_heads > 0  (required for HEAD_DIM macro / head_dim computation)
//   hidden_dim % 2 == 0  (required by half2 vectorized kernels)
//   hidden_dim % num_heads == 0  (head_dim must divide evenly)
//   Tensor buffers must be bound at offset=0 (half2 alignment)

struct ModelConfig {
    uint32_t hidden_dim;        // d_model (embedding dimension)
    uint32_t num_heads;         // number of attention heads
    uint32_t vocab_size;        // vocabulary size
    uint32_t d_ff;              // FFN intermediate dim (typical: 4 × hidden_dim)

    uint32_t num_kv_groups;     // number of KV groups for GQA
    uint32_t use_swiglu;        // 0 = GELU, 1 = SwiGLU
    uint32_t _reserved0;        // future
    uint32_t _reserved1;        // future

    float    rms_eps;           // RMSNorm epsilon (e.g. 1e-5)
    float    inv_hidden_dim;    // 1.0 / hidden_dim (precomputed, avoids per-thread division)
    float    emb_scale;         // embedding output scale (sqrt(hidden_dim) or custom)
    float    _reserved2;        // future
};
// 12 × 4 = 48 bytes, argument-buffer-friendly layout
// struct alignment = 4 (field max), size = 48 (naturally sits on 16-byte boundary)

// ════════════════════════════════════════════════════════════
// TrainConfig — Step/Runtime Constants (48 bytes)
// ════════════════════════════════════════════════════════════
//
// Updated on the host side every training step.
// Optimizer parameters, dynamic batch size, RoPE offset live here.
//
// beta1_t and beta2_t are computed on the host (pow(beta, step)):
//   No pow/exp on GPU
//   Deterministic
//   No precision discrepancy

struct TrainConfig {
    // ── Batch / Sequence ──
    uint32_t seq_len;           // current batch sequence length
    uint32_t pos_offset;        // RoPE position offset (e.g. resume from checkpoint)
    uint32_t step;              // training step number (for debug/logging)
    uint32_t valid_tokens;      // non-padded token count (0 = use seq_len, for padding/mask)

    // ── Optimizer — AdamW ──
    float    lr;                // learning rate (after warmup/decay)
    float    beta1;             // momentum decay (typical: 0.9)
    float    beta2;             // variance decay (typical: 0.999)
    float    weight_decay;      // decoupled weight decay coefficient

    // ── Derived / Pre-computed ──
    float    beta1_t;           // pow(beta1, step) — bias correction
    float    beta2_t;           // pow(beta2, step) — bias correction
    float    clip_scale;        // gradient clipping: min(1.0, max_norm / grad_norm)
    float    attn_scale;        // 1.0 / sqrt(head_dim) — computed on host
    
    // ── KV Cache (for generation) ──
    uint32_t use_kv_cache;      // 0 = disabled (training), 1 = enabled (generation)
    uint32_t kv_cache_len;      // current cache length (number of cached positions)
    uint32_t _reserved3;        // future
    uint32_t _reserved4;        // future
};
// static_assert: 16 × 4 = 64 bytes

// ════════════════════════════════════════════════════════════
// Per-Kernel Param Structs
// ════════════════════════════════════════════════════════════
//
// Kernel-specific values not accessible from ModelConfig/TrainConfig.
// Each struct is 16-byte aligned.

// ── Embedding (00, 09) ──
// emb_scale: embedding output scaling factor (design choice).
// Common options: 1.0, sqrt(hidden_dim), or rsqrt(hidden_dim).
// Computed on host → no per-thread computation on GPU, deterministic.
struct EmbeddingParams {
    float    emb_scale;         // embedding scale factor (host sets)
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};
// 16 bytes

// ── Generic Linear Backward (06) ──
// Dimensions vary per layer → packed into a single struct for argument table.
// Used by linear_backward_weight and linear_backward_input.
struct LinearDims {
    uint32_t seq_len;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t _pad0;
};
// 16 bytes

// ════════════════════════════════════════════════════════════
// Shared Constants & Helper Macros
// ════════════════════════════════════════════════════════════

// half overflow guard — #define: ODR-safe across translation units
#define HALF_SAFE 65000.0f

// Compute head_dim in kernel:
//   uint head_dim = HEAD_DIM(config);
// max() guard: returns 0 instead of crashing on num_heads==0 precondition violation.
#define HEAD_DIM(cfg) ((cfg).hidden_dim / max((cfg).num_heads, 1u))

// Compute KV dimension for GQA:
//   uint kv_dim = KV_DIM(config);
#define KV_DIM(cfg) (HEAD_DIM(cfg) * (cfg).num_kv_groups)

// Compute query heads per KV group:
//   uint query_heads_per_group = QUERY_HEADS_PER_GROUP(config);
#define QUERY_HEADS_PER_GROUP(cfg) ((cfg).num_heads / max((cfg).num_kv_groups, 1u))

#endif // METALFOUNDRY_ENGINE_CONFIG_METAL
