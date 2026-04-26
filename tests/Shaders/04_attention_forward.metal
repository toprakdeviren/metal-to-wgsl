/**
 * 03_attention_forward.metal
 * Step 3: Multi-Head Attention Forward — FlashAttention Tiled
 *
 * Fused multi-head attention forward pass:
 *   1. Compute S = Q @ K^T * scale  (with causal mask)
 *   2. P = softmax(S)  (online stable: max + exp + normalize)
 *   3. O = P @ V
 *   4. Save LSE for backward pass
 *
 * KV Cache Support (GQA-aware):
 *   - When use_kv_cache=1: append current K/V to cache, use full cache for attention
 *   - Cache stores num_kv_groups KV vectors per position (not num_heads)
 *   - Cache read broadcasts KV groups to query heads
 *
 * Key properties:
 *   - O(1) extra memory per attention score (tiled; no S×S matrix stored)
 *   - fp32 accumulator for all GEMMs for training stability
 *   - Causal mask: positions beyond current are -inf
 *   - RoPE applied to Q,K BEFORE this kernel (host dispatches rope_forward first)
 *
 * Buffer Convention (attn_forward_fused):
 *   [0] Q      — [seq_len × d_model] half
 *   [1] K      — [seq_len × d_model] half
 *   [2] V      — [seq_len × d_model] half
 *   [3] O      — [seq_len × d_model] half (output)
 *   [4] LSE    — [seq_len × n_heads] float (log-sum-exp, saved for backward)
 *   [5] K_cache — [max_cache_len × kvDim] half (optional, for generation)
 *   [6] V_cache — [max_cache_len × kvDim] half (optional, for generation)
 *   [29] ModelConfig   [30] TrainConfig
 *
 *   Dispatch: (n_heads, 1, 1) threadgroups × 128 threads
 *
 * Buffer Convention (rope_forward):
 *   [0] Q      — [seq_len × d_model] half (in-place)
 *   [1] K      — [seq_len × d_model] half (in-place)
 *   [29] ModelConfig   [30] TrainConfig
 *
 *   Dispatch: (d_model/2, seq_len, 1) threads
 *
 * Host Preconditions:
 *   - Q/K/V/O layout: [seq_len × hidden_dim] with contiguous head chunks
 *   - head_dim must be multiple of 32 (BT tile size)
 *   - RoPE applied before calling attn_forward_fused
 *   - When use_kv_cache=1: K_cache and V_cache must be valid buffers
 */

#include "00_engine_config.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// Tile size — 32×32 blocks for both sequence and head dimensions
constant constexpr uint AF_BT = 32;

// Padded stride for P block to avoid bank conflicts
constant constexpr uint AF_P_STRIDE = AF_BT + 1;   // 33

// ────────────────────────────────────────────────────────
// FlashAttention Forward — Online Softmax Tiled
// fp32 accumulation throughout, causal mask
// ────────────────────────────────────────────────────────

kernel void attn_forward_fused(
    device const half*  Q   [[buffer(0)]],
    device const half*  K   [[buffer(1)]],
    device const half*  V   [[buffer(2)]],
    device half*        O   [[buffer(3)]],
    device float*       LSE [[buffer(4)]],
    device half*        K_cache [[buffer(5)]],  // [max_cache_len × kvDim] half (optional)
    device half*        V_cache [[buffer(6)]],  // [max_cache_len × kvDim] half (optional)
    constant ModelConfig& model [[buffer(SLOT_MODEL_CONFIG)]],
    constant TrainConfig& train [[buffer(SLOT_TRAIN_CONFIG)]],
    uint head_idx [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]]
) {
    // ── Dimensions from config ──
    const uint S   = train.seq_len;
    const uint D   = model.hidden_dim;
    const uint nH  = model.num_heads;
    const uint Hd  = HEAD_DIM(model);
    const uint kvDim = KV_DIM(model);
    const float scale = train.attn_scale;
    const bool use_cache = train.use_kv_cache != 0;
    const uint cache_len = train.kv_cache_len;
    const uint total_kv_len = use_cache ? (cache_len + S) : S;

    // GQA: Map query head to KV group
    const uint kv_group = head_idx / QUERY_HEADS_PER_GROUP(model);
    const uint q_head_offset = head_idx * Hd;
    const uint kv_head_offset = kv_group * Hd;

    if (head_idx >= nH) return;

    // ── Cache Write Operations ──
    // Write current K/V projections to cache
    // All threadgroups participate, but each writes only its KV group's data
    if (use_cache && (head_idx % QUERY_HEADS_PER_GROUP(model) == 0)) {
        // Each threadgroup writes its KV group's portion
        // Multiple query heads in the same group will write the same data (idempotent)
        // Cache layout: [max_cache_len × kvDim] where kvDim = num_kv_groups * head_dim
        // Source layout: [seq_len × hidden_dim] where hidden_dim = num_heads * head_dim
        for (uint s = 0; s < S; s++) {
            for (uint d = tid; d < Hd; d += 128) {
                // Source: read from KV group's position in full hidden_dim
                uint k_src_idx = s * kvDim + kv_head_offset + d;
                // Destination: write to KV group's position in kvDim
                // kv_group ranges from 0 to num_kv_groups-1
                // Each group occupies head_dim elements in the cache row
                uint k_dst_idx = (cache_len + s) * kvDim + kv_group * Hd + d;
                K_cache[k_dst_idx] = K[k_src_idx];

                uint v_src_idx = s * kvDim + kv_head_offset + d;
                uint v_dst_idx = (cache_len + s) * kvDim + kv_group * Hd + d;
                V_cache[v_dst_idx] = V[v_src_idx];
            }
        }
    }
    auto read_k = [&](uint global_pos, uint dim) -> half {
        if (use_cache && global_pos < cache_len) {
            return K_cache[global_pos * kvDim + kv_group * Hd + dim];
        }
        uint local_pos = use_cache ? (global_pos - cache_len) : global_pos;
        return K[local_pos * kvDim + kv_head_offset + dim];
    };

    auto read_v = [&](uint global_pos, uint dim) -> half {
        if (use_cache && global_pos < cache_len) {
            return V_cache[global_pos * kvDim + kv_group * Hd + dim];
        }
        uint local_pos = use_cache ? (global_pos - cache_len) : global_pos;
        return V[local_pos * kvDim + kv_head_offset + dim];
    };

    // ── Threadgroup Memory ──
    threadgroup float P_blk[AF_BT * AF_P_STRIDE];   // attention scores (padded)
    threadgroup float row_max[AF_BT];                 // per-row max for stable softmax
    threadgroup float row_sum[AF_BT];                 // per-row sum of exp
    threadgroup half  tA[AF_BT * AF_BT];              // GEMM staging A
    threadgroup half  tB[AF_BT * AF_BT];              // GEMM staging B
    threadgroup float tC[AF_BT * AF_BT];              // GEMM output / scratch (fp32)
    threadgroup float O_acc0[AF_BT * AF_BT];          // output accumulator chunk 0
    threadgroup float O_acc1[AF_BT * AF_BT];          // output accumulator chunk 1

    #define AF_P_AT(r, c) P_blk[(r) * AF_P_STRIDE + (c)]

    const uint num_q_blocks = (S + AF_BT - 1) / AF_BT;
    const uint num_kv_blocks = (total_kv_len + AF_BT - 1) / AF_BT;

    // GEMM descriptor
    constexpr auto kAccDesc = matmul2d_descriptor(
        32, 32, 32, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );

    // ═══════════════════════════════════════════════════════
    // Outer loop: iterate over Q blocks (row tiles)
    // ═══════════════════════════════════════════════════════
    for (uint br = 0; br < num_q_blocks; br++) {

        // Initialize per-row accumulators
        if (tid < AF_BT) {
            row_max[tid] = -INFINITY;
            row_sum[tid] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Zero output accumulator for this Q block across all head dims
        // We'll accumulate O in a streaming fashion over head_dim chunks

        // Accumulator for O block: [BT × Hd] in float
        // We handle this by streaming over Hd in BT-sized chunks

        // First pass: compute softmax (online) over K blocks
        const uint max_bc = use_cache ? num_kv_blocks : (br + 1);
        for (uint bc = 0; bc < max_bc; bc++) {

            // ── GEMM: S_raw = Q_br @ K_bc^T → tC ──
            for (uint idx = tid; idx < AF_BT * AF_BT; idx += 128) tC[idx] = 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto tensorC = tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline>(
                tC, extents<int32_t, 32, 32>());

            for (uint k = 0; k < Hd; k += 32) {
                // Stage Q tile [BT × 32]
                for (uint idx = tid; idx < AF_BT * 32; idx += 128) {
                    uint r = idx / 32, c = idx % 32;
                    uint ar = br * AF_BT + r, ac = k + c;
                    tA[r * 32 + c] = (ar < S && ac < Hd) ? Q[ar * D + q_head_offset + ac] : half(0);
                }
                // Stage K^T tile [32 × BT] (transposed)
                for (uint idx = tid; idx < AF_BT * 32; idx += 128) {
                    uint r = idx / 32, c = idx % 32;
                    uint kr = bc * AF_BT + r, kc = k + c;
                    tB[c * AF_BT + r] = (kr < total_kv_len && kc < Hd) ? read_k(kr, kc) : half(0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                auto tAT = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(
                    tA, extents<int32_t, 32, 32>());
                auto tBT = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(
                    tB, extents<int32_t, 32, 32>());

                matmul2d<kAccDesc, execution_simdgroups<4>> op;
                op.run(tAT, tBT, tensorC);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Scale + causal mask → P_blk, update row_max
            for (uint idx = tid; idx < AF_BT * AF_BT; idx += 128) {
                uint r = idx / AF_BT, c = idx % AF_BT;
                uint gi = br * AF_BT + r, gj = bc * AF_BT + c;
                uint query_global = use_cache ? (cache_len + gi) : gi;
                float s_val = -INFINITY;
                if (gi < S && gj < total_kv_len && gj <= query_global) {
                    s_val = tC[r * AF_BT + c] * scale;
                }
                AF_P_AT(r, c) = s_val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Update online max using SIMD reduction
            {
                const uint simd_id = tid / 32;
                const uint lane    = tid % 32;

                for (uint row = simd_id; row < AF_BT; row += 4) {
                    float local_max = -INFINITY;
                    if (lane < AF_BT) {
                        local_max = AF_P_AT(row, lane);
                    }
                    float warp_max = simd_max(local_max);
                    if (lane == 0) {
                        float prev_max = row_max[row];
                        float new_max = max(prev_max, warp_max);

                        // Rescale previous sum
                        if (prev_max > -INFINITY) {
                            row_sum[row] *= exp(prev_max - new_max);
                        }
                        row_max[row] = new_max;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Compute exp(s - max) and accumulate sum
            for (uint idx = tid; idx < AF_BT * AF_BT; idx += 128) {
                uint r = idx / AF_BT, c = idx % AF_BT;
                float s_val = AF_P_AT(r, c);
                float p_val = 0.0f;
                if (s_val > -INFINITY) {
                    p_val = exp(s_val - row_max[r]);
                    p_val = select(p_val, 0.0f, isnan(p_val) || isinf(p_val));
                }
                AF_P_AT(r, c) = p_val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Accumulate row sums
            {
                const uint simd_id = tid / 32;
                const uint lane    = tid % 32;

                for (uint row = simd_id; row < AF_BT; row += 4) {
                    float local_sum = 0.0f;
                    if (lane < AF_BT) {
                        local_sum = AF_P_AT(row, lane);
                    }
                    float warp_sum = simd_sum(local_sum);
                    if (lane == 0) {
                        row_sum[row] += warp_sum;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } // bc loop for softmax

        // Store LSE = max + log(sum)
        if (tid < AF_BT) {
            uint gi = br * AF_BT + tid;
            if (gi < S) {
                float lse = row_max[tid] + log(max(row_sum[tid], 1e-10f));
                LSE[gi * nH + head_idx] = lse;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ═══ Second pass: compute O = softmax(S) @ V ═══
        // Reuse each P block for two V chunks to cut QK/softmax recompute
        // while staying under the 32 KB threadgroup memory budget.
        for (uint on = 0; on < Hd; on += 64) {
            const uint on0 = on;
            const uint on1 = on + 32;
            const bool has_on1 = on1 < Hd;

            for (uint idx = tid; idx < AF_BT * AF_BT; idx += 128) {
                O_acc0[idx] = 0.0f;
                O_acc1[idx] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint bc = 0; bc < max_bc; bc++) {
                // Recompute P for this (br, bc) block using stored LSE
                for (uint idx = tid; idx < AF_BT * AF_BT; idx += 128) tC[idx] = 0.0f;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                auto tensorS = tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline>(
                    tC, extents<int32_t, 32, 32>());

                for (uint k = 0; k < Hd; k += 32) {
                    for (uint idx = tid; idx < AF_BT * 32; idx += 128) {
                        uint r = idx / 32, c = idx % 32;
                        uint ar = br * AF_BT + r, ac = k + c;
                        tA[r * 32 + c] = (ar < S && ac < Hd) ? Q[ar * D + q_head_offset + ac] : half(0);
                    }
                    for (uint idx = tid; idx < AF_BT * 32; idx += 128) {
                        uint r = idx / 32, c = idx % 32;
                        uint kr = bc * AF_BT + r, kc = k + c;
                        tB[c * AF_BT + r] = (kr < total_kv_len && kc < Hd) ? read_k(kr, kc) : half(0);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    auto tAT = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(
                        tA, extents<int32_t, 32, 32>());
                    auto tBT = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(
                        tB, extents<int32_t, 32, 32>());

                    matmul2d<kAccDesc, execution_simdgroups<4>> op_s;
                    op_s.run(tAT, tBT, tensorS);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint idx = tid; idx < AF_BT * AF_BT; idx += 128) {
                    uint r = idx / AF_BT, c = idx % AF_BT;
                    uint gi = br * AF_BT + r, gj = bc * AF_BT + c;
                    uint query_global = use_cache ? (cache_len + gi) : gi;
                    float p_val = 0.0f;
                    if (gi < S && gj < total_kv_len && gj <= query_global) {
                        float s_val = tC[r * AF_BT + c] * scale;
                        float lse_i = LSE[gi * nH + head_idx];
                        p_val = exp(s_val - lse_i);
                        p_val = select(p_val, 0.0f, isnan(p_val) || isinf(p_val));
                    }
                    AF_P_AT(r, c) = p_val;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint idx = tid; idx < AF_BT * AF_BT; idx += 128) {
                    uint r = idx / AF_BT, c = idx % AF_BT;
                    tA[r * AF_BT + c] = half(AF_P_AT(r, c));
                }
                for (uint idx = tid; idx < AF_BT * 32; idx += 128) {
                    uint r = idx / 32, c = idx % 32;
                    uint vr = bc * AF_BT + r, vc = on + c;
                    tB[r * 32 + c] = (vr < total_kv_len && vc < Hd) ? read_v(vr, vc) : half(0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                auto tAT = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(
                    tA, extents<int32_t, 32, 32>());
                auto tBT = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(
                    tB, extents<int32_t, 32, 32>());

                auto tCO0 = tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline>(
                    O_acc0, extents<int32_t, 32, 32>());
                matmul2d<kAccDesc, execution_simdgroups<4>> op_v0;
                op_v0.run(tAT, tBT, tCO0);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (has_on1) {
                    for (uint idx = tid; idx < AF_BT * 32; idx += 128) {
                        uint r = idx / 32, c = idx % 32;
                        uint vr = bc * AF_BT + r, vc = on1 + c;
                        tB[r * 32 + c] = (vr < total_kv_len && vc < Hd) ? read_v(vr, vc) : half(0);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    auto tBT1 = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(
                        tB, extents<int32_t, 32, 32>());
                    auto tCO1 = tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline>(
                        O_acc1, extents<int32_t, 32, 32>());
                    matmul2d<kAccDesc, execution_simdgroups<4>> op_v1;
                    op_v1.run(tAT, tBT1, tCO1);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } // bc loop for O

            for (uint idx = tid; idx < AF_BT * 32; idx += 128) {
                uint r = idx / 32, c = idx % 32;
                uint gr = br * AF_BT + r, gc = on0 + c;
                if (gr < S && gc < Hd) {
                    float val = O_acc0[r * AF_BT + c];
                    O[gr * D + q_head_offset + gc] = half(clamp(
                        select(val, 0.0f, isnan(val)),
                        -HALF_SAFE, HALF_SAFE));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (has_on1) {
                for (uint idx = tid; idx < AF_BT * 32; idx += 128) {
                    uint r = idx / 32, c = idx % 32;
                    uint gr = br * AF_BT + r, gc = on1 + c;
                    if (gr < S && gc < Hd) {
                        float val = O_acc1[r * AF_BT + c];
                        O[gr * D + q_head_offset + gc] = half(clamp(
                            select(val, 0.0f, isnan(val)),
                            -HALF_SAFE, HALF_SAFE));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } // on loop (head_dim chunks)

    } // br loop

    #undef AF_P_AT
}

// ────────────────────────────────────────────────────────
// RoPE Forward — rotate Q and K embeddings (in-place, half)
// Dispatch: (d_model/2, seq_len, 1) threads
// ────────────────────────────────────────────────────────

kernel void rope_forward(
    device half* Q [[buffer(0)]],
    device half* K [[buffer(1)]],
    constant ModelConfig& model [[buffer(SLOT_MODEL_CONFIG)]],
    constant TrainConfig& train [[buffer(SLOT_TRAIN_CONFIG)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint pair_idx = gid.x;
    uint pos      = gid.y;
    uint D        = model.hidden_dim;
    uint half_d   = D / 2;
    uint Hd       = HEAD_DIM(model);
    uint S        = train.seq_len;

    if (pair_idx >= half_d || pos >= S) return;

    uint half_hd     = Hd / 2;
    uint pair_in_head = pair_idx % half_hd;

    // RoPE frequency: θ_k = 10000^(-2k/head_dim)
    float freq  = exp2(float(2 * pair_in_head) / float(Hd) * -13.2877123795f);
    float angle = float(pos + train.pos_offset) * freq;
    float cos_a;
    float sin_a = sincos(angle, cos_a);

    uint idx0 = pos * D + 2 * pair_idx;
    uint idx1 = idx0 + 1;

    // Forward rotation: [cos, -sin; sin, cos]
    float q0 = float(Q[idx0]), q1 = float(Q[idx1]);
    Q[idx0] = half(q0 * cos_a - q1 * sin_a);
    Q[idx1] = half(q0 * sin_a + q1 * cos_a);

    float k0 = float(K[idx0]), k1 = float(K[idx1]);
    K[idx0] = half(k0 * cos_a - k1 * sin_a);
    K[idx1] = half(k0 * sin_a + k1 * cos_a);
}
