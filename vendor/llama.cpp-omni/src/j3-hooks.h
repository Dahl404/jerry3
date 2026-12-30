#pragma once

#include "j3_hooks.h"

#include "ggml-cpp.h"
#include "ggml-backend.h"

#include <cstdint>
#include <vector>

struct llama_model;
struct ggml_context;
struct ggml_tensor;
class llm_graph_result;

// Internal residual-stream hook state owned by llama_context (W3 §4.5).
// The compute graph is touched only when capture_enabled(L) / steers(L) is true;
// with both off (or steering amp == 0) graph construction is unchanged.
struct j3_hooks {
    explicit j3_hooks(const llama_model & model);

    const llama_model * model;
    int32_t n_layer = 0;
    int32_t n_embd  = 0;

    // ---- capture ----
    bool     cap_active = false;
    int32_t  cap_lo = -1;
    int32_t  cap_hi = -1;
    std::vector<float>   cap_buf;  // [n_layer][n_embd] last-token residual per layer
    std::vector<uint8_t> cap_have; // per layer: written since capture_start

    // per layer: arch populates t_layer_inp[L] (learned on graph build)
    mutable std::vector<uint8_t> cap_layer_ok;
    mutable bool cap_warned = false;

    // Decode-only gate: when set, capture extract and steering apply only
    // to single-token (decode) ubatches, never to prefill chunks.
    bool decode_only = false;

    bool capture_enabled(int L) const {
        return cap_active && L >= cap_lo && L <= cap_hi && L >= 0 && L < n_layer;
    }
    void note_capture_missing(int L) const;

    // ---- steering ----
    bool           steer_active = false;
    int32_t        steer_lo = -1; // inclusive, >= 1
    int32_t        steer_hi = -1; // inclusive
    float          amp = 0.0f;
    j3_steer_mode  mode = J3_STEER_ADD;

    std::vector<ggml_tensor *>           dirs;    // per layer L: [n_embd] F32 on select_buft(L-1)
    std::vector<ggml_tensor *>           gain_t;  // per layer L: [1] F32 on select_buft(L-1)
    float                                gain = 1.0f;
    std::vector<float>                   dir_dot; // per layer: d.d after unit-RMS normalisation
    std::vector<ggml_context_ptr>        ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;
    bool dirs_allocated = false;

    bool steers(int L) const {
        return steer_active && amp != 0.0f &&
               L >= steer_lo && L <= steer_hi && L >= 1 && L < n_layer;
    }
    bool steers_any() const {
        return steer_active && amp != 0.0f && steer_hi >= steer_lo && steer_lo >= 1;
    }

    ggml_tensor * apply(ggml_context * ctx, ggml_tensor * x, int L) const;

    bool alloc_dirs();
    void set_dirs(const float * vectors, int il_lo, int il_hi);
    void write_gain(float g);

    int capture_start(int il_lo, int il_hi);
    int capture_fetch(int il, float * out, size_t n) const;
    int capture_stop();

    int set_steer(int il_lo, int il_hi, const float * vectors, int n_layers, int n_embd_arg,
                  float amp_arg, j3_steer_mode mode_arg);
    int steer_set_amp(float amp_arg);
    int steer_set_gain(float g_arg);
    int steer_clear();

    // Topology generation: bumped on every change that alters the graph
    // (capture band on/off, steering band/mode/amp). Direction content updates
    // with identical topology do not bump it.
    uint64_t gen = 1;
    uint64_t generation() const { return gen; }

    // Arch support observed from built graphs (for j3_hooks_support).
    mutable bool support_capture = false;
    mutable bool support_steer   = false;
    mutable bool support_probed  = false;
};

// Copy the last row of each captured layer's t_layer_inp into j3.cap_buf.
// Called from llama_context::decode right after the graph result was computed.
void j3_extract_capture(j3_hooks & j3, ggml_backend_sched_t sched, const llm_graph_result * res,
                        int32_t ubatch_tokens);
