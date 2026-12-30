#pragma once

#include "clsv2.h"
#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

enum llama_clsv2_proj_kind {
    CLSV2_PROJ_ATTN_Q = 0,
    CLSV2_PROJ_ATTN_K = 1,
    CLSV2_PROJ_ATTN_V = 2,
    CLSV2_PROJ_ATTN_O = 3,
    CLSV2_PROJ_FFN_GATE = 4,
    CLSV2_PROJ_FFN_UP = 5,
    CLSV2_PROJ_FFN_DOWN = 6,
    CLSV2_PROJ_COUNT = 7
};

struct llama_clsv2_tap_ctx {
    bool enabled = false;
    bool capture_kv = true; /* true = WITH_KV, false = NO_KV */
    bool capture_gputtt = false;
    int layer_lo = 12;
    int layer_hi = 19;
    int batch_start_pos = 0;
    int cur_batch_len = 0;
    std::vector<size_t> target_positions;
    /* (layer, proj_kind) -> flattened row vectors [N * d] */
    std::map<std::pair<int, int>, std::vector<float>> Z_kv;
    std::map<std::pair<int, int>, std::vector<float>> Z_nokv;
    std::map<std::pair<int, int>, std::vector<float>> Y_kv;
    std::map<std::pair<int, int>, std::vector<float>> Y_nokv;
    std::map<std::pair<int, int>, int64_t> d_in;
    std::map<std::pair<int, int>, int64_t> d_out;
    /* Full-depth 7-projection capture for pipeline-parallel GPU-TTT (when capture_gputtt=true) */
    std::map<int, std::vector<float>> t_attn_norm;
    std::map<int, std::vector<float>> t_q_rope;
    std::map<int, std::vector<float>> t_k_rope;
    std::map<int, std::vector<float>> t_v;
    std::map<int, std::vector<float>> t_gate_sig;
    std::map<int, std::vector<float>> t_attn_out_gated;
    std::map<int, std::vector<float>> t_ffn_inp;
    std::map<int, std::vector<float>> t_ffn_norm;
    std::map<int, std::vector<float>> t_l_out;
};

bool llama_clsv2_tap_cb(struct ggml_tensor * t, bool ask, void * user_data);

struct llama_clsv2_woodbury_stats {
    int    layers_adapted = 0;
    int    tensors_adapted = 0;
    int    rank = 0;
    double solve_ms = 0.0;
    float  max_fro_norm = 0.0f;
};

struct llama_clsv2_bridge {
    llama_model         * model = nullptr;
    llama_context       * ctx   = nullptr;
    const llama_vocab   * vocab = nullptr;
    int32_t               chunk_size = 256;
    int32_t               n_vocab    = 0;
    int32_t               n_embd     = 0;
    size_t                materialized_tokens = 0;
    clsv2_target_spec_t   output_target{};
    clsv2_lora_adapter_t  active_adapter{};
    bool                  has_active_adapter = false;

    /* W28 (A27): per-window hidden states captured by eval_and_ttt_chunk for
     * eval_hidden_mean (mean over rows [local_start, len) of the route window).
     * The token copy guards against pointer reuse across decodes. */
    std::vector<float>    hidden_cache;
    std::vector<int32_t>  hidden_cache_tokens;
    const int32_t       * hidden_cache_tokens_ptr = nullptr;
    size_t                hidden_cache_len = 0;
    bool                  hidden_cache_valid = false;
    bool                  hidden_miss_logged = false;

    llama_clsv2_bridge(llama_model * m, llama_context * c, int32_t chunk_sz = 256);
    ~llama_clsv2_bridge();

    llama_clsv2_bridge(const llama_clsv2_bridge &) = delete;
    llama_clsv2_bridge & operator=(const llama_clsv2_bridge &) = delete;
};

clsv2_backend_t llama_clsv2_make_backend(llama_clsv2_bridge * bridge);

bool llama_clsv2_save_register(const clsv2_register_t * reg, const std::string & path);
bool llama_clsv2_load_register(const std::string & path, clsv2_register_t * out_reg);

/* Zero-backprop internal-layer Woodbury adaptation via cb_eval tapping on attn_out_gated /
 * attn_o_proj, with position-matched absolute-RoPE no-long-KV baseline, exporting a native
 * GGUF LoRA file loadable by llama_adapter_lora_init(). */
bool llama_clsv2_woodbury_adapt(llama_clsv2_bridge * bridge,
                                llama_clsv2_tap_ctx * tap,
                                const std::vector<int32_t> & tokens,
                                const std::vector<size_t> & target_positions,
                                const std::vector<float> & weights,
                                int layer_lo,
                                int layer_hi,
                                float eta,
                                float trust_region_max_norm,
                                const std::string & out_gguf_path,
                                llama_clsv2_woodbury_stats * out_stats);

/* Greedy decode reusing the materialized Hippocampus KV cache in bridge->ctx
 * and applying the unpacked Stage-2 Neocortex LoRA adapter when active.
 * Cleans up the generated suffix (pos >= materialized_tokens) when done. */
std::string llama_clsv2_generate(llama_clsv2_bridge * bridge,
                                 const clsv2_session_t * session,
                                 const std::vector<int32_t> & query_tokens,
                                 int32_t max_new_tokens,
                                 double * out_gen_ms = nullptr,
                                 int32_t * out_n_gen = nullptr);
