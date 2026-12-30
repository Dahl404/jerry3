/* Jerry-3 — C ABI to the fork's CLS-v2 LLM bridge (vendor/llama.cpp-omni/tools/clsv2, W26).
 *
 * The bridge is C++ (llama_clsv2_bridge, llama_clsv2_make_backend,
 * llama_clsv2_gputtt_run); Jerry-3's llama-facing TU is C (src/llm_jerry.c).
 * This header + src/cls_bridge.cpp are the thin glue: llm_jerry.c owns the
 * opaque handles per session, this TU calls the bridge.
 *
 * W26 stage 3 (JERRY3_CLS_GPUTTT=1): the dual NPU-forward (HTP0) / GPU-backward
 * (Vulkan0 Adreno) TTT needs a cb_eval tap on the session context
 * (llama_clsv2_tap_ctx, installed before the context is created) and attaches
 * the exported GGUF LoRA to that context after each gputtt pass. */
#ifndef JERRY3_CLS_BRIDGE_H
#define JERRY3_CLS_BRIDGE_H

#include "clsv2.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct llama_model;
struct llama_context;
struct ggml_tensor;

/* ---- session backend ----------------------------------------------------- */

/* Open a bridge over an already-open session model + context.
 * chunk_sz bounds per-decode batches (the bridge clamps it to min(n_batch,
 * n_ubatch)); <=0 -> 256. Returns NULL on failure. */
void * jerry_cls_bridge_open(struct llama_model * model, struct llama_context * ctx,
                             int32_t chunk_sz);

/* Free a bridge opened by jerry_cls_bridge_open (model/ctx untouched). */
void jerry_cls_bridge_close(void * bridge);

/* Fill *out with llama_clsv2_make_backend(bridge): eval_salience, ttt_step,
 * eval_and_ttt_chunk, materialize_kv, query_step. Returns 0 on success. */
int jerry_cls_bridge_backend(void * bridge, clsv2_backend_t * out);

/* ---- dual NPU-forward / GPU-backward TTT (llama_clsv2_gputtt_run) --------- */

/* Heap-allocated llama_clsv2_tap_ctx (opaque). Install as the session context's
 * cb_eval callback via jerry_cls_tap_cb before the context is created; the
 * callback is a no-op while the tap is not enabled by a gputtt pass. */
void * jerry_cls_tap_create(void);
void jerry_cls_tap_destroy(void * tap);
bool jerry_cls_tap_cb(struct ggml_tensor * t, bool ask, void * user_data);

typedef struct jerry_cls_gputtt_cfg {
    int layer_lo;            /* first layer adapted (inclusive)               */
    int layer_hi;            /* last layer adapted (inclusive)                */
    int rank;                /* LoRA rank                                     */
    float lr;                /* TTT learning rate                             */
    const char * model_path; /* GGUF, read lazily for the dense weights       */
    const char * slab_dir;   /* temp slab dir (created if missing)            */
    const char * out_gguf_path; /* exported LoRA GGUF path (atomic replace)   */
    /* W27: optional previous LoRA GGUF to resume from (NULL/empty = fresh).
     * The agent passes out_gguf_path when it already exists (continual TTT). */
    const char * init_gguf_path;
    /* W34: CLS TTT conventions (< 0 -> defaults): effective LoRA scale used in
     * forward/backward/trust-region clamp (default 1.0), weight decay (0.01),
     * trust-region max Frobenius norm (0.15), habituation NLL thresholds
     * (0.35 chunk skip, 0.55 token gate). */
    float lora_scale;
    float weight_decay;
    float trust_max_norm;
    float hab_skip_nll;
    float hab_tok_nll;
    const float * neo_gate; /* per-token reference salience gate, or NULL */
    size_t neo_gate_len;
} jerry_cls_gputtt_cfg_t;

typedef struct jerry_cls_gputtt_stats {
    int chunks_total;
    int chunks_trained;
    int chunks_habituated;
    int layers_adapted;
    int tensors_adapted;
    int rank;
    int trust_clamps;
    int leftover_slabs;
    double npu_fwd_ms;
    double gpu_bwd_ms;
    double wall_ms;
    double overlap_ratio;
    double ssd_mb_written;
    float first_loss;
    float last_loss;
    float max_fro_norm;
    /* W27: adapters loaded before this turn's update (0 -> fresh init). */
    int init_resumed;
    int init_tensors;
    int init_projs;
    int init_fallback;
    float init_max_fro_norm;
    char vk_device[128];
} jerry_cls_gputtt_stats_t;

/* Run one gputtt pass over tokens[0..n-1] and export the LoRA GGUF. Returns 0
 * on success and fills *out (when non-NULL). */
int jerry_cls_bridge_gputtt(void * bridge, void * tap,
                            const int32_t * tokens, size_t n,
                            const jerry_cls_gputtt_cfg_t * cfg,
                            jerry_cls_gputtt_stats_t * out);

/* Load out_gguf_path as a LoRA adapter (llama_adapter_lora_init) and attach it
 * to the context (llama_set_adapters_lora, scale 1.0). Returns the adapter
 * handle or NULL on failure. */
void * jerry_cls_lora_attach(struct llama_model * model, struct llama_context * ctx,
                             const char * out_gguf_path);

/* Detach + free an adapter returned by jerry_cls_lora_attach. */
void jerry_cls_lora_detach(struct llama_context * ctx, void * lora);

/* ---- W30 multi-adapter LoRA handles (GPU-TTT + register output LoRA) ------ */
/* Load a LoRA GGUF without touching the context (NULL on failure). */
void * jerry_cls_lora_load(struct llama_model * model, const char * path);
/* Replace the context's adapter set with handles[0..n) at the given scales
 * (NULL handles are skipped; n == 0 or all-NULL clears all adapters). */
int jerry_cls_lora_set(struct llama_context * ctx, void ** handles,
                       const float * scales, size_t n);
/* Free a handle returned by jerry_cls_lora_load (context untouched). */
void jerry_cls_lora_free(void * lora);

/* ---- W34 model CLS targets (from the GGUF header) --------------------- */
/* Build the per-layer LoRA target specs for the model's 7 dense projections
 * in gputtt order [attn_q, attn_k, attn_v, attn_output, ffn_gate, ffn_up,
 * ffn_down] (shared-expert ffn tensors when present, dense ffn otherwise).
 * Only the GGUF metadata/tensor-info header is read. Returns 0 on success and
 * a malloc'd array (free with free()); 1 on failure. */
int jerry_cls_model_targets(const char * model_path,
                            clsv2_target_spec_t ** out_specs, size_t * out_n);

/* ---- W34 adapter-array gputtt (register neocortex) --------------------- */
/* Run one per-layer TTT pass over tokens[0..n-1] using adapters[0..n_adapters)
 * as the in/out neocortex LoRA (layer-major, same target order as
 * jerry_cls_model_targets; A/B must be allocated for cfg->rank). cfg->rank
 * must equal the adapter rank; cfg->out_gguf_path may be NULL (no GGUF
 * export). Returns 0 on success. */
int jerry_cls_bridge_gputtt_adapters(void * bridge, void * tap,
                                     const int32_t * tokens, size_t n,
                                     const jerry_cls_gputtt_cfg_t * cfg,
                                     clsv2_lora_adapter_t * adapters,
                                     size_t n_adapters,
                                     jerry_cls_gputtt_stats_t * out);

/* ---- W34 multi-target LoRA GGUF writer --------------------------------- */
/* Write a LoRA GGUF for n targets (names as in the model GGUF) with an
 * optional scale: adapter.lora.alpha = rank * lora_scale (llama.cpp uses
 * alpha/rank, so the attached adapter applies lora_scale * B @ A). Atomic
 * temp file + fsync + rename. Returns 0 on success. */
int jerry_cls_write_lora_gguf(const char * path, const char * arch,
                              const clsv2_target_spec_t * targets,
                              const clsv2_lora_adapter_t * adapters,
                              size_t n, uint32_t rank, float lora_scale);

/* ---- W30 output-weight LoRA GGUF writer -------------------------------- */
/* Write the single-target LoRA GGUF in the same format as the GPU-TTT export
 * (general.type=adapter, general.architecture=arch, adapter.type=lora,
 * adapter.lora.alpha=rank; tensors output.weight.lora_a [d_in, rank] f32 and
 * output.weight.lora_b [rank, d_out] f32) via temp file + fsync + rename.
 * A is [rank * d_in] (A[r*d_in+i]), B is [d_out * rank] (B[o*rank+r]).
 * Returns 0 on success, non-zero on failure. */
int jerry_cls_write_output_lora_gguf(const char * path, const char * arch,
                                     const float * A, const float * B,
                                     uint32_t rank, uint32_t d_in, uint32_t d_out);

#ifdef __cplusplus
}
#endif

#endif /* JERRY3_CLS_BRIDGE_H */
