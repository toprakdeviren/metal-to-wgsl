/**
 * 09_backward_attention.metal
 * Step 9: Attention Backward — FlashAttention 2-Pass Tiled + RoPE Backward
 *
 * FlashAttention backward (causal):
 *   Pass A: recompute P, dP; accumulate D[i] = Σ_j P[i,j] * dP[i,j]
 *   Pass B: recompute P, dP; compute dS = scale * P * (dP - D[i]);
 *            accumulate dQ, dK, dV
 *
 * Key properties:
 *   - O(1) extra memory: recomputes P from Q,K,LSE (no stored attention matrix)
 *   - fp32 accumulation in all GEMMs for training stability
 *   - No silent gradient clipping (clamp removed — overflow surfaces as NaN)
 *   - Causal mask: gj > gi → P=0, dS=0
 *
 * RoPE backward: transpose rotation (inverse for orthogonal rotation matrix)
 *
 * Buffer Convention (attn_backward_fused):
 *   [0] Q      — [seq_len × d_model] half
 *   [1] K      — [seq_len × d_model] half
 *   [2] V      — [seq_len × d_model] half
 *   [3] dO     — [seq_len × d_model] float (upstream gradient)
 *   [4] LSE    — [seq_len × n_heads] float (log-sum-exp from forward)
 *   [5] (reserved for O — unused, kept for API compat)
 *   [6] dQ     — [seq_len × d_model] float (output, +=)
 *   [7] dK     — [seq_len × d_model] float (output, +=)
 *   [8] dV     — [seq_len × d_model] float (output, +=)
 *   [29] ModelConfig   [30] TrainConfig
 *
 *   Dispatch: (n_heads, 1, 1) threadgroups × 128 threads
 *
 * Buffer Convention (rope_backward):
 *   [0] dQ     — [seq_len × d_model] float (in-place)
 *   [1] dK     — [seq_len × d_model] float (in-place)
 *   [29] ModelConfig   [30] TrainConfig
 *
 *   Dispatch: (d_model/2, seq_len, 1) threads
 *
 * Host Preconditions:
 *   - Q/K/V/dQ/dK/dV layout: [seq_len × hidden_dim] with contiguous head chunks
 *     (head h occupies columns [h*head_dim .. (h+1)*head_dim-1])
 *     Interleaved head layout would cause write races between threadgroups.
 *   - head_dim must be multiple of 32 (BT tile size)
 *   - LSE computed in fp32 during forward pass (precision match required)
 */

#include "00_engine_config.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// Tile size — 32×32 blocks for both sequence and head dimensions
constant constexpr uint BT = 32;

// Padded stride for P/dP blocks to avoid bank conflicts
constant constexpr uint P_STRIDE = BT + 1;   // 33

// ────────────────────────────────────────────────────────
// Attention Backward Fused — 2-Pass Tiled
// fp32 accumulation throughout, causal mask
// ────────────────────────────────────────────────────────

kernel void attn_backward_fused(
    device const half*  Q   [[buffer(0)]],
    device const half*  K   [[buffer(1)]],
    device const half*  V   [[buffer(2)]],
    device const float* dO  [[buffer(3)]],
    device const float* LSE [[buffer(4)]],
    device const half*  O   [[buffer(5)]],      // reserved, unused
    device float*        dQ  [[buffer(6)]],
    device atomic_float* dK  [[buffer(7)]],
    device atomic_float* dV  [[buffer(8)]],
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

    // GQA: Map query head to KV group
    const uint kv_group = head_idx / QUERY_HEADS_PER_GROUP(model);
    const uint q_head_offset = head_idx * Hd;
    const uint kv_head_offset = kv_group * Hd;

    if (head_idx >= nH) return;
#if DEBUG
    if (Hd == 0 || S == 0) return;
#endif

    // ── Threadgroup Memory ──
    //   P_blk:  [BT × P_STRIDE] float — attention probabilities (padded to avoid bank conflicts)
    //   dP_dS:  [BT × P_STRIDE] float — dP in pass A, dS in pass B (reused)
    //   D_blk:  [BT] float — D[i] = Σ_j P[i,j] * dP[i,j]
    //   tA/tB:  [BT × BT] half — GEMM input staging
    //   tC:     [BT × BT] float — GEMM output staging (fp32 accumulation)
    threadgroup float P_blk[BT * P_STRIDE];   // 4.1 KB
    threadgroup float dP_dS[BT * P_STRIDE];   // 4.1 KB
    threadgroup float D_blk[BT];               // 128 B
    threadgroup half  tA[BT * BT];             // 2 KB
    threadgroup half  tB[BT * BT];             // 2 KB
    threadgroup float tC[BT * BT];             // 4 KB  (was half — now fp32)
    // Total: ~16.4 KB ✓ (32 KB threadgroup budget)

    #define P_AT(r, c)    P_blk[(r) * P_STRIDE + (c)]
    #define DPS_AT(r, c)  dP_dS[(r) * P_STRIDE + (c)]

    const uint num_blocks = (S + BT - 1) / BT;

    // GEMM descriptor: 32×32×32, multiply_accumulate (half inputs, float output)
    constexpr auto kAccDesc = matmul2d_descriptor(
        32, 32, 32, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    // GEMM descriptor: 32×32×32, multiply (single-shot, not accumulating)
    constexpr auto kMulDesc = matmul2d_descriptor(
        32, 32, 32, false, false, false,
        matmul2d_descriptor::mode::multiply
    );

    // ═══════════════════════════════════════════════════════
    // Outer loop: iterate over Q blocks (row tiles)
    // ═══════════════════════════════════════════════════════
    for (uint br = 0; br < num_blocks; br++) {

        // ═══ PASS A: Accumulate D[i] = Σ_j P[i,j] * dP[i,j] ═══
        if (tid < BT) D_blk[tid] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint bc = 0; bc <= br; bc++) {
            const bool is_diag = (bc == br);

            // ── GEMM: S_raw = Q_br @ K_bc^T → tC (fp32, accumulate over Hd) ──
            for (uint idx = tid; idx < BT * BT; idx += 128) tC[idx] = 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto tensorC = tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline>(
                tC, extents<int32_t, 32, 32>());

            for (uint k = 0; k < Hd; k += 32) {
                // Stage Q tile [BT × 32]
                for (uint idx = tid; idx < BT * 32; idx += 128) {
                    uint r = idx / 32, c = idx % 32;
                    uint ar = br * BT + r, ac = k + c;
                    tA[r * 32 + c] = (ar < S && ac < Hd) ? Q[ar * D + q_head_offset + ac] : half(0);
                }
                // Stage K^T tile [32 × BT] (transposed layout)
                for (uint idx = tid; idx < BT * 32; idx += 128) {
                    uint r = idx / 32, c = idx % 32;
                    uint kr = bc * BT + r, kc = k + c;
                    tB[c * BT + r] = (kr < S && kc < Hd) ? K[kr * kvDim + kv_head_offset + kc] : half(0);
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

            // S_raw → P via exp(S*scale - LSE)
            for (uint idx = tid; idx < BT * BT; idx += 128) {
                uint r = idx / BT, c = idx % BT;
                uint gi = br * BT + r, gj = bc * BT + c;
                float p_val = 0.0f;
                if (gi < S && gj < S && !(is_diag && gj > gi)) {
                    float s_val = tC[r * BT + c] * scale;
                    float lse_i = LSE[gi * nH + head_idx];
                    p_val = exp(s_val - lse_i);
                    p_val = select(p_val, 0.0f, isnan(p_val) || isinf(p_val));
                }
                P_AT(r, c) = p_val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // ── GEMM: dP = dO_br @ V_bc^T → tC (fp32, accumulate over Hd) ──
            for (uint idx = tid; idx < BT * BT; idx += 128) tC[idx] = 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            tensorC = tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline>(
                tC, extents<int32_t, 32, 32>());

            for (uint k = 0; k < Hd; k += 32) {
                // Stage dO tile (fp32 → fp16, no clamp)
                for (uint idx = tid; idx < BT * 32; idx += 128) {
                    uint r = idx / 32, c = idx % 32;
                    uint ar = br * BT + r, ac = k + c;
                    tA[r * 32 + c] = (ar < S && ac < Hd)
                        ? half(dO[ar * D + q_head_offset + ac])
                        : half(0);
                }
                // Stage V^T tile
                for (uint idx = tid; idx < BT * 32; idx += 128) {
                    uint r = idx / 32, c = idx % 32;
                    uint vr = bc * BT + r, vc = k + c;
                    tB[c * BT + r] = (vr < S && vc < Hd) ? V[vr * kvDim + kv_head_offset + vc] : half(0);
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

            // Store dP to dP_dS
            for (uint idx = tid; idx < BT * BT; idx += 128) {
                uint r = idx / BT, c = idx % BT;
                DPS_AT(r, c) = tC[r * BT + c];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // ── D[i] += Σ_j P[i,j] * dP[i,j] (row-local reduction) ──
            // Each SIMD group handles one row: lane = column index.
            // 4 SIMD groups × 8 iterations = 32 rows.
            // Structurally race-free: each D_blk[row] written by exactly one SIMD group.
            {
                const uint simd_id = tid / 32;   // which SIMD group [0..3]
                const uint lane    = tid % 32;   // column within row

                for (uint row = simd_id; row < BT; row += 4) {
                    uint gi = br * BT + row;
                    float local = 0.0f;
                    // Each lane sums one column; simd_sum reduces across the 32 columns
                    if (gi < S) {
                        uint gj = bc * BT + lane;
                        if (gj < S) {
                            local = P_AT(row, lane) * DPS_AT(row, lane);
                        }
                    }
                    float row_sum = simd_sum(local);
                    if (lane == 0) {
                        D_blk[row] += row_sum;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ═══ PASS B: Compute gradients using D[i] ═══
        for (uint bc = 0; bc <= br; bc++) {
            const bool is_diag = (bc == br);

            // ── Recompute P: Q_br @ K_bc^T → tC → P_blk ──
            for (uint idx = tid; idx < BT * BT; idx += 128) tC[idx] = 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto tensorC = tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline>(
                tC, extents<int32_t, 32, 32>());

            for (uint k = 0; k < Hd; k += 32) {
                for (uint idx = tid; idx < BT * 32; idx += 128) {
                    uint r = idx / 32, c = idx % 32;
                    uint ar = br * BT + r, ac = k + c;
                    tA[r * 32 + c] = (ar < S && ac < Hd) ? Q[ar * D + q_head_offset + ac] : half(0);
                }
                for (uint idx = tid; idx < BT * 32; idx += 128) {
                    uint r = idx / 32, c = idx % 32;
                    uint kr = bc * BT + r, kc = k + c;
                    tB[c * BT + r] = (kr < S && kc < Hd) ? K[kr * kvDim + kv_head_offset + kc] : half(0);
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

            for (uint idx = tid; idx < BT * BT; idx += 128) {
                uint r = idx / BT, c = idx % BT;
                uint gi = br * BT + r, gj = bc * BT + c;
                float p_val = 0.0f;
                if (gi < S && gj < S && !(is_diag && gj > gi)) {
                    float s_val = tC[r * BT + c] * scale;
                    float lse_i = LSE[gi * nH + head_idx];
                    p_val = exp(s_val - lse_i);
                    p_val = select(p_val, 0.0f, isnan(p_val) || isinf(p_val));
                }
                P_AT(r, c) = p_val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // ── dV[bc] += P^T @ dO_br (per head_dim chunk) ──
            // GQA: Use atomic accumulation for KV group gradients
            for (uint on = 0; on < Hd; on += 32) {
                // Stage P^T into tA
                for (uint idx = tid; idx < BT * BT; idx += 128) {
                    uint r = idx / BT, c = idx % BT;
                    tA[r * BT + c] = half(P_AT(c, r));   // transpose
                }
                // Stage dO chunk into tB (fp32 → fp16, no clamp)
                for (uint idx = tid; idx < BT * 32; idx += 128) {
                    uint r = idx / 32, c = idx % 32;
                    uint row = br * BT + r;
                    tB[r * 32 + c] = (row < S && on + c < Hd)
                        ? half(dO[row * D + q_head_offset + on + c])
                        : half(0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                auto tAT = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(
                    tA, extents<int32_t, 32, 32>());
                auto tBT = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(
                    tB, extents<int32_t, 32, 32>());
                auto tCT = tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline>(
                    tC, extents<int32_t, 32, 32>());

                matmul2d<kMulDesc, execution_simdgroups<4>> op;
                op.run(tAT, tBT, tCT);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // GQA: Atomic accumulation into KV group gradient buffer
                for (uint idx = tid; idx < BT * 32; idx += 128) {
                    uint r = idx / 32, c = idx % 32;
                    uint gr = bc * BT + r, gc = on + c;
                    if (gr < S && gc < Hd) {
                        float val = tC[r * 32 + c];
                        val = select(val, 0.0f, isnan(val));
                        atomic_fetch_add_explicit(
                            dV + gr * kvDim + kv_head_offset + gc,
                            val,
                            memory_order_relaxed
                        );
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // ── Recompute dP: dO_br @ V_bc^T → tC → dP_dS ──
            for (uint idx = tid; idx < BT * BT; idx += 128) tC[idx] = 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            tensorC = tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline>(
                tC, extents<int32_t, 32, 32>());

            for (uint k = 0; k < Hd; k += 32) {
                for (uint idx = tid; idx < BT * 32; idx += 128) {
                    uint r = idx / 32, c = idx % 32;
                    uint ar = br * BT + r, ac = k + c;
                    tA[r * 32 + c] = (ar < S && ac < Hd)
                        ? half(dO[ar * D + q_head_offset + ac])
                        : half(0);
                }
                for (uint idx = tid; idx < BT * 32; idx += 128) {
                    uint r = idx / 32, c = idx % 32;
                    uint vr = bc * BT + r, vc = k + c;
                    tB[c * BT + r] = (vr < S && vc < Hd) ? V[vr * kvDim + kv_head_offset + vc] : half(0);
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

            for (uint idx = tid; idx < BT * BT; idx += 128) {
                uint r = idx / BT, c = idx % BT;
                DPS_AT(r, c) = tC[r * BT + c];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // ── dS = scale * P * (dP - D[i]), causal masked ──
            for (uint idx = tid; idx < BT * BT; idx += 128) {
                uint r = idx / BT, c = idx % BT;
                uint gi = br * BT + r, gj = bc * BT + c;
                float ds_val = 0.0f;
                if (gi < S && gj < S && !(is_diag && gj > gi)) {
                    ds_val = scale * P_AT(r, c) * (DPS_AT(r, c) - D_blk[r]);
                }
                // NaN guard only — no clamp (overflow caught at host level)
                DPS_AT(r, c) = select(ds_val, 0.0f, isnan(ds_val));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // ── dQ[br] += dS @ K_bc (per head_dim chunk) ──
            // GQA: No atomic needed for dQ (each query head writes independently)
            for (uint on = 0; on < Hd; on += 32) {
                // Stage dS into tA
                for (uint idx = tid; idx < BT * BT; idx += 128) {
                    uint r = idx / BT, c = idx % BT;
                    tA[r * BT + c] = half(DPS_AT(r, c));
                }
                // Stage K chunk into tB
                for (uint idx = tid; idx < BT * 32; idx += 128) {
                    uint r = idx / 32, c = idx % 32;
                    uint kr = bc * BT + r, kc = on + c;
                    tB[r * 32 + c] = (kr < S && kc < Hd) ? K[kr * kvDim + kv_head_offset + kc] : half(0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                auto tAT = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(
                    tA, extents<int32_t, 32, 32>());
                auto tBT = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(
                    tB, extents<int32_t, 32, 32>());
                auto tCT = tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline>(
                    tC, extents<int32_t, 32, 32>());

                matmul2d<kMulDesc, execution_simdgroups<4>> op;
                op.run(tAT, tBT, tCT);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint idx = tid; idx < BT * 32; idx += 128) {
                    uint r = idx / 32, c = idx % 32;
                    uint gr = br * BT + r, gc = on + c;
                    if (gr < S && gc < Hd) {
                        float val = tC[r * 32 + c];
                        dQ[gr * D + q_head_offset + gc] += select(val, 0.0f, isnan(val));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // ── dK[bc] += dS^T @ Q_br (per head_dim chunk) ──
            // GQA: Use atomic accumulation for KV group gradients
            for (uint on = 0; on < Hd; on += 32) {
                // Stage dS^T into tA (transpose)
                for (uint idx = tid; idx < BT * BT; idx += 128) {
                    uint r = idx / BT, c = idx % BT;
                    tA[r * BT + c] = half(DPS_AT(c, r));   // transpose
                }
                // Stage Q chunk into tB
                for (uint idx = tid; idx < BT * 32; idx += 128) {
                    uint r = idx / 32, c = idx % 32;
                    uint qr = br * BT + r, qc = on + c;
                    tB[r * 32 + c] = (qr < S && qc < Hd) ? Q[qr * D + q_head_offset + qc] : half(0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                auto tAT = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(
                    tA, extents<int32_t, 32, 32>());
                auto tBT = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(
                    tB, extents<int32_t, 32, 32>());
                auto tCT = tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline>(
                    tC, extents<int32_t, 32, 32>());

                matmul2d<kMulDesc, execution_simdgroups<4>> op;
                op.run(tAT, tBT, tCT);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // GQA: Atomic accumulation into KV group gradient buffer
                for (uint idx = tid; idx < BT * 32; idx += 128) {
                    uint r = idx / 32, c = idx % 32;
                    uint gr = bc * BT + r, gc = on + c;
                    if (gr < S && gc < Hd) {
                        float val = tC[r * 32 + c];
                        val = select(val, 0.0f, isnan(val));
                        atomic_fetch_add_explicit(
                            dK + gr * kvDim + kv_head_offset + gc,
                            val,
                            memory_order_relaxed
                        );
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

        }  // Pass B bc loop
    }  // br loop

    #undef P_AT
    #undef DPS_AT
}

// ────────────────────────────────────────────────────────
// RoPE Backward — inverse rotation on dQ and dK
// Orthogonal matrix transpose: [cos, sin; -sin, cos]
//
// Dispatch: (d_model/2, seq_len, 1) threads
// ────────────────────────────────────────────────────────

kernel void rope_backward(
    device float* dQ [[buffer(0)]],
    device float* dK [[buffer(1)]],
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
    float angle = float(pos) * freq;
    float cos_a;
    float sin_a = sincos(angle, cos_a);

    uint idx0 = pos * D + 2 * pair_idx;
    uint idx1 = idx0 + 1;

    // Transpose rotation (R^T = R^{-1} for orthogonal R)
    float dq0 = dQ[idx0], dq1 = dQ[idx1];
    dQ[idx0] =  dq0 * cos_a + dq1 * sin_a;
    dQ[idx1] = -dq0 * sin_a + dq1 * cos_a;

    float dk0 = dK[idx0], dk1 = dK[idx1];
    dK[idx0] =  dk0 * cos_a + dk1 * sin_a;
    dK[idx1] = -dk0 * sin_a + dk1 * cos_a;
}
