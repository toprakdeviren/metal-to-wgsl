/**
 * 00_embedding.metal
 * Step 0: Token ID → Vector Conversion
 *
 * First step of the LLM. Converts token IDs to vectors via embedding table
 * lookup. Scaled by emb_scale for gradient stability.
 *
 * Buffer Convention:
 *   [0] token_ids       — [seq_len] uint32
 *   [1] embedding_table — [vocab_size × hidden_dim] half
 *   [2] output          — [seq_len × hidden_dim] half
 *   [3] EmbeddingParams — emb_scale (computed on host, design choice)
 *   [29] ModelConfig    — hidden_dim, vocab_size
 *   [30] TrainConfig    — seq_len
 *
 * Dispatch: (seq_len, hidden_dim/2) — half2 pointer domain
 *   gid.x = sequence position
 *   gid.y = half2 pair index (hidden_dim must be even — host precondition)
 */

#include "00_engine_config.metal"

// ────────────────────────────────────────────────────────
// Embedding Lookup (Gather) — half2 vectorized
// ────────────────────────────────────────────────────────

kernel void embedding_lookup(device const uint32_t *token_ids [[buffer(0)]],
                             device const half *embedding_table [[buffer(1)]],
                             device half *output [[buffer(2)]],
                             constant EmbeddingParams &emb_params [[buffer(3)]],
                             constant ModelConfig &config
                             [[buffer(SLOT_MODEL_CONFIG)]],
                             constant TrainConfig &train
                             [[buffer(SLOT_TRAIN_CONFIG)]],
                             uint2 gid [[thread_position_in_grid]]) {
  uint s = gid.x; // sequence position
  uint p = gid.y; // pair index (half2 domain)

  uint seq_len = train.seq_len;
  uint hidden_dim = config.hidden_dim;
  uint vocab_size = config.vocab_size;
  uint hd2 = hidden_dim >> 1; // hidden_dim / 2 (precondition: even)

  if (s >= seq_len || p >= hd2)
    return;
  if (vocab_size == 0)
    return;

  // half2 pointer domain — requires host precondition: buffer offset=0, 4-byte
  // aligned
  device const half2 *table2 = (device const half2 *)embedding_table;
  device half2 *out2 = (device half2 *)output;

  uint out_idx = s * hd2 + p;

  uint32_t t = token_ids[s];
  if (t >= vocab_size) {
    out2[out_idx] = half2(0);
    return;
  }

  uint table_idx = t * hd2 + p;
  half2 v = table2[table_idx];

  float emb_scale = emb_params.emb_scale;

  if (emb_scale == 1.0f) {
    out2[out_idx] = v; // fast path: no conversion
  } else {
    out2[out_idx] = half2(float2(v) * emb_scale); // scaled path
  }
}
