#pragma once
#include "tensor.h"
#include <cstddef>

/**
 * @brief Static weights for one Transformer block (row-major layout).
 *
 * d is the model width; d_kv = (d / n_heads) * n_kv_heads.
 */
struct TransformerBlockWeights {
    Tensor attn_norm_w; // [1, d]
    Tensor w_q;         // [d, d]
    Tensor w_k;         // [d, d_kv]
    Tensor w_v;         // [d, d_kv]
    Tensor w_o;         // [d, d]

    Tensor ffn_norm_w;  // [1, d]
    Tensor w_gate;      // [d, d_ffn]
    Tensor w_up;        // [d, d_ffn]
    Tensor w_down;      // [d_ffn, d]
};

/**
 * @brief Per-layer key/value cache: [max_seq_len, d_kv].
 *
 * valid_tokens is the length of the contiguous valid prefix. Position 0 starts
 * a new sequence; subsequent calls must append to that prefix. reset()
 * invalidates history logically without clearing the backing memory.
 */
struct KVCache {
    Tensor key_cache;
    Tensor value_cache;
    size_t valid_tokens = 0;

    KVCache(size_t max_seq_len, size_t kv_dim)
        : key_cache(max_seq_len, kv_dim), value_cache(max_seq_len, kv_dim) {}

    void reset() noexcept { valid_tokens = 0; }
};

/**
 * @brief Seven 32-bit integer configuration fields in the legacy llama2.c .bin format.
 *
 * After loading, vocab_size is positive; n_kv_heads may be smaller than n_heads (GQA).
 */
struct Config {
    int dim;
    int hidden_dim;
    int n_layers;
    int n_heads;
    int n_kv_heads;
    int vocab_size;
    int seq_len;
};

struct LLaMAModel {
    Config config{};
    Tensor token_embedding_table;                // [vocab_size, dim]
    std::vector<TransformerBlockWeights> layers;
    Tensor final_norm_w;                         // [1, dim]
    std::vector<KVCache> caches;
    // An empty 0-by-0 tensor indicates tied embeddings; otherwise [vocab_size, dim].
    Tensor classifier;
};

/**
 * @brief Run one Transformer block, updating x=[seq_len, dim] in place.
 *
 * pos is the absolute position of the first input row. The legacy interface
 * defaults to standard multi-head attention. Shape errors or cache gaps
 * throw std::invalid_argument; exceeding cache capacity throws
 * std::out_of_range. Position 0 starts a new sequence; otherwise append only.
 */
void transformer_block(Tensor& x, size_t pos, const TransformerBlockWeights& w,
                       KVCache& cache, size_t n_heads = 2);

/**
 * @brief Grouped-query attention: each contiguous group of query heads shares one KV head.
 * n_kv_heads == 0 defaults to n_heads (standard multi-head attention).
 */
void transformer_block(Tensor& x, size_t pos, const TransformerBlockWeights& w,
                       KVCache& cache, size_t n_heads, size_t n_kv_heads);

/**
 * @brief Single-token forward pass producing [1, vocab_size] logits.
 *
 * Validate the model, inputs, and all layer caches before computation. Update
 * the output only when every logit is finite; nonfinite scores throw
 * std::domain_error. If computation fails, any incomplete KV suffix remains
 * invalid. A failure after overwriting the old cache at position 0
 * invalidates the previous sequence.
 */
void forward(LLaMAModel& model, int token_id, size_t pos, Tensor& logits);
