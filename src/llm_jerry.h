#ifndef JERRY3_LLM_JERRY_H
#define JERRY3_LLM_JERRY_H

#include "memory.h"
#include "cls_bridge.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Steering modes for jerry_llm_options::steer_mode (matches enum j3_steer_mode). */
enum jerry_steer_mode {
    JERRY_STEER_ADD    = 0,
    JERRY_STEER_SUB    = 1,
    JERRY_STEER_ABLATE = 2,
};

/* Options for one in-process load + greedy generation pass.
 * Every field is model-generic: architecture facts (routed-expert geometry,
 * context size, ...) are read from the GGUF, never hard-coded here. */
struct jerry_llm_options {
    const char * model_path;    /* GGUF file (required)                                    */
    const char * device_name;   /* accelerator device to try, e.g. "HTP0"; "CPU" = CPU     */
    const char * npu_libs_dir;  /* dir with the HTP libs (libggml-htp-*.so), or NULL       */
    const char * prompt;        /* raw prompt text; no chat template is applied (PoC)      */
    int32_t threads;            /* n_threads / n_threads_batch                             */
    uint32_t n_ctx;             /* context size                                            */
    int32_t n_predict;          /* max tokens to generate (<=0 = unlimited to EOG/room)    */

    /* Routed-expert runtime knobs, applied only when the model declares routed experts
     * in its GGUF (llama_moe_experts_geometry_from_file):
     *   moe_slot_bank:     <0 = auto from GGUF geometry (n_expert), 0 = off, >0 explicit
     *   moe_decode_window: <0 = auto (RAM-aware), 0 = off, >0 = slots per layer
     *   moe_prefetch_k:    <0 = llama default (env or 16), 0 = off, >0 = lookahead depth
     *   moe_prefill_resident: <0 = auto (promote up to decode-window size), 0 = off,
     *                         >0 = max experts/layer copied from prefill into the window */
    int32_t moe_slot_bank;
    int32_t moe_decode_window;
    int32_t moe_prefetch_k;
    int32_t moe_prefill_resident;

    /* W9 (G4) residual steering. steer_vec_path == NULL => steering off (bit-exact path).
     * steer_layers_lo/hi: inclusive J3 layer band (L = residual entering block L,
     * pre-norm); <0 = model default (lo=1, hi=n_layer-1). Layer 0 is capture-only.
     * steer_amp is in units of residual RMS (default 0.03).
     * Steering is applied on prompt prefill and every generated token. */
    const char * steer_vec_path;
    int32_t      steer_layers_lo;
    int32_t      steer_layers_hi;
    float        steer_amp;
    int32_t      steer_mode;

    /* W9 (G4) residual capture. capture_path != NULL => prompt-only capture mode
     * (no generation): evaluate each prompt from capture_prompts_path (one per line,
     * or opts->prompt if NULL), average the last-token residual per layer over the
     * prompt set, and write a JR3CAP1 capture file to capture_path.
     * capture_layers_lo/hi: inclusive J3 layer band; <0 = all layers 0..n_layer-1. */
    const char * capture_path;
    const char * capture_prompts_path;
    int32_t      capture_layers_lo;
    int32_t      capture_layers_hi;
};

struct jerry_llm_result {
    int32_t n_prompt_tokens;
    int32_t n_generated;
    double  t_load_ms;
    double  t_prefill_ms;
    double  t_decode_ms;
};

/* Opened model + context kept alive across agent turns (W10). */
struct jerry_llm_session;
struct llama_model;

/* W34: model CLS targets (7 dense projections per layer from the GGUF). The
 * returned array is malloc'd; free with free(). Returns 0 on success. */
int jerry_llm_session_cls_targets(struct jerry_llm_session * s,
                                  clsv2_target_spec_t ** out_specs, size_t * out_n);

/* W34: run one per-layer dual NPU-forward / GPU-backward TTT pass over `text`
 * updating the register's adapter array (clsv2_lora_adapter_t[n], plan order;
 * rank = register plan rank, lora_scale = clsv2_lora_scale(lora_alpha, rank)).
 * Requires a session opened with the gputtt tap (default on; JERRY3_CLS_GPUTTT=0
 * disables). Returns 0 on success. */
int jerry_llm_session_cls_gputtt_adapters(struct jerry_llm_session * s, const char * text,
                                          clsv2_lora_adapter_t * adapters, size_t n,
                                          uint32_t rank, float lora_scale, float lr_scale,
                                          const float * neo_gate, size_t neo_gate_len,
                                          jerry_cls_gputtt_stats_t * out_stats);

/* W34: attach the register's per-layer adapters to the session context as a
 * multi-target GGUF LoRA (written to ~/.jerry3/cls_neocortex_lora.gguf, alpha =
 * rank * clsv2_lora_scale(lora_alpha, rank)); replaces the previous register
 * adapter (GPU-TTT legacy adapters stay applied). Invalidates the cached
 * hippocampus KV prefix. adapters == NULL detaches. Returns 0 on success. */
int jerry_llm_session_cls_attach_adapters(struct jerry_llm_session * s,
                                          const clsv2_target_spec_t * targets,
                                          const clsv2_lora_adapter_t * adapters,
                                          size_t n, uint32_t rank);

/* W34: materialize the bounded hippocampus tokens as the session KV prefix
 * (positions 0..n-1) under the currently attached adapters. Cached by
 * `version` + attach generation: skips the decode when the same version was
 * already materialized and no re-attach happened since (the generation step
 * only trims KV from prefix_len onward). Returns 0 on success. */
int jerry_llm_session_cls_prefix(struct jerry_llm_session * s,
                                 const int32_t * tokens, int32_t n,
                                 uint64_t version);

/* Reserved hippocampus prefix slot in tokens (prompt starts at this
 * position; >= materialized hippo tokens, pad-filled). 0 if none valid.
 * Prompt budgeting must subtract the slot, not the hippo token count. */
int32_t jerry_llm_session_cls_prefix_slot(struct jerry_llm_session * s);

/* W16 live emotion readout event (valid only for the duration of the callback). */
typedef struct {
    int n_states;
    const char * names[32];     /* state names, index order                          */
    float scores[32];           /* per-state cosine scores                           */
    int n_top;
    int top_idx[3];
    char top_text[192];         /* "thinking 0.42 · curious 0.31 · focused 0.22"     */
    bool baseline_ready;
    /* W20 affect homeostat state at this tick (hs_on false when disabled). */
    bool hs_on;
    float hs_gain;              /* effective gain applied (0 = no correction)       */
    int hs_active;              /* number of states with a nonzero weight           */
    char hs_active_names[96];   /* comma-joined active state names                  */
} jerry_llm_emotion_event_t;

struct jerry_llm_gen_params {
    const char * prompt;        /* text to tokenize/prefill                           */
    int32_t n_predict;          /* <=0 = session default (itself <=0 = unlimited)    */
    bool add_special;           /* llama_tokenize add_special (BOS etc.)             */
    const char * const * stops; /* NULL-terminated stop strings, or NULL             */
    void (*on_piece)(const char * piece, int32_t len, void * ud); /* streaming cb     */
    void * ud;

    /* W15 native grammar-constrained decoding (llama_sampler_init_grammar_lazy_patterns).
     * grammar == NULL or "" => plain greedy (legacy raw path unchanged).
     * Trigger patterns/tokens apply only when grammar_lazy is true. */
    const char * grammar;
    bool grammar_lazy;
    const char ** trigger_patterns;
    size_t n_trigger_patterns;
    const int32_t * trigger_tokens;
    size_t n_trigger_tokens;

    /* W16 live emotion readout: called from the generation loop when the session
     * has emotion probing enabled (jerry_llm_session_emotion_enable). Throttled to
     * ~8/s and force-emitted at the end of the generation. */
    void (*on_emotion)(const jerry_llm_emotion_event_t * ev, void * ud);

    /* Cooperative cancellation (Esc = stop everything). Polled on the agent
     * thread between prompt-prefill chunks and once per generated token, i.e.
     * at token/chunk boundaries only -- llama_decode itself cannot be aborted.
     * Return true to stop: generation returns 0 with res->cancelled = true and
     * the partial output is dropped (the withheld stop-tag tail is not
     * flushed); KV reuse state is invalidated when the stop lands mid-prefill. */
    bool (*should_stop)(void * ud);
};

struct jerry_llm_gen_result {
    int32_t n_prompt_tokens;
    int32_t n_generated;
    double  t_prefill_ms;
    double  t_decode_ms;
    bool    cancelled;          /* stopped early by gp->should_stop */
};

/* Enumerate backends; prints one line per device plus an "HTP0=found|missing" line.
 * Returns 0 when HTP0 is present, 2 when it is missing. */
int jerry_llm_list_devices(void);

/* Load the model, run a greedy generation pass on opts->prompt (raw text, no chat
 * template), stream the generated pieces to stdout, and fill *out on success.
 * When opts->steer_vec_path is set, J3 residual steering is installed before the
 * first decode. When opts->capture_path is set, runs prompt-only capture instead
 * of generation (writes the capture file and leaves *out zeroed).
 * Returns 0 on success, non-zero on failure. */
int jerry_llm_generate(const struct jerry_llm_options * opts, struct jerry_llm_result * out);

/* Persistent session: load model + context once, generate repeatedly (context is
 * cleared and the full prompt re-prefilled per call). */
int jerry_llm_session_open(const struct jerry_llm_options * opts,
                           struct jerry_llm_session ** out);
/* Borrowed model pointer of an opened session (for common_chat_templates_init). */
struct llama_model * jerry_llm_session_model(struct jerry_llm_session * s);
void jerry_llm_session_close(struct jerry_llm_session * s);
int jerry_llm_session_generate(struct jerry_llm_session * s,
                               const struct jerry_llm_gen_params * gp,
                               struct jerry_llm_gen_result * res);

/* W16 session-level steering: install/clear J3 residual steering on an open session.
 * Reuses the same vector loader as the --steer CLI path (JR3ROL1 files use their
 * stored band 7:25; JR3VEC1/JR3CAP1/QMAPVEC1 default to band 1..n_layer-1).
 * Returns 0 on success, non-zero on error (message on stderr). */
int jerry_llm_session_set_steer(struct jerry_llm_session * s, const char * vec_path, float amp);
int jerry_llm_session_clear_steer(struct jerry_llm_session * s);

/* W16 live emotion probe: load the QMAPVEC1 emotion set for the probe band and
 * start J3 capture on the session context. dir NULL -> $JERRY3_EMOTIONS_DIR or
 * <exe>/assets/emotions. band_lo/hi < 0 -> index probe_band (7:25). stride > 0
 * probes every Nth decoded token (<=0 -> 1). Returns the number of states loaded
 * (> 0) or a negative value on error. */
int jerry_llm_session_emotion_enable(struct jerry_llm_session * s, const char * dir,
                                     int band_lo, int band_hi, int stride);
void jerry_llm_session_emotion_disable(struct jerry_llm_session * s);
int jerry_llm_session_emotion_states(const struct jerry_llm_session * s);

/* W20 affect homeostat (docs/ARCHITECTURE.md). Requires the emotion probe to be on.
 * config_path NULL/empty -> <emotions dir>/homeostat.json. Installs the zero
 * composite direction on the probe band with gain 0 (baseline capture stays
 * identical to steering-off); the per-tick controller then updates the
 * direction in place and drives the dynamic gain. Returns 0 on success, -1 on
 * error (reason on stderr). */
int jerry_llm_session_homeostat_enable(struct jerry_llm_session * s, const char * config_path);
void jerry_llm_session_homeostat_disable(struct jerry_llm_session * s);

/* W20 calibration probe log: open path ("w") and write one JSONL line per
 * probe tick: {"tick":N,"scores":[f0,f1,...]} (state order = emotion set
 * order). Closed by jerry_llm_session_close (or when path is NULL/empty).
 * Returns 0 on success, non-zero on error. */
int jerry_llm_session_set_probe_log(struct jerry_llm_session * s, const char * path);

/* Model geometry + fixed context window of an opened session (read from the
 * loaded GGUF via llama.h; model-generic). Feeds memory_geometry_t /
 * memory_config_default() in memory.h. Out pointers may be NULL. Returns 0 on
 * success, non-zero if s is NULL. */
int jerry_llm_session_geometry(const struct jerry_llm_session * s,
                               uint32_t * vocab_size, uint32_t * num_layers,
                               uint32_t * embedding_length, uint32_t * context_tokens);

/* W21 CLS-v2 memory tokenizer seam (docs/ARCHITECTURE.md): fill *out with the
 * session's llama tokenize/detokenize callbacks (ud = s) for
 * memory_config_t.tokenizer. The session is borrowed and must outlive the
 * memory_t that holds the copied callbacks. tokenize uses add_special=false,
 * parse_special=true; detokenize renders special tokens (special=true). */
void jerry_llm_session_memory_tokenizer(struct jerry_llm_session * s,
                                        memory_tokenizer_t * out);

/* W21 prompt-budget check: token count of text exactly as the agent renders
 * prompts (add_special=true, parse_special=true). Returns the count (>= 0) or
 * -1 on error. */
int jerry_llm_session_token_count(struct jerry_llm_session * s, const char * text);

/* W26 CLS-v2 bridge (docs/ARCHITECTURE.md): the fork's tools/clsv2 bridge over this
 * session's model + llama context (real-logits Stage-1 salience, Stage-2 TTT,
 * KV materialize/query callbacks). jerry_llm_session_cls_bridge_open() creates
 * the bridge heap-owned by the session (0 on success, non-zero on failure);
 * jerry_llm_session_cls_bridge_close() frees it (also done by
 * jerry_llm_session_close). jerry_llm_session_cls_backend() fills *out with
 * llama_clsv2_make_backend(bridge) and returns 0 when the bridge is open; the
 * session must outlive any memory_t opened with that backend. */
int  jerry_llm_session_cls_bridge_open(struct jerry_llm_session * s);
void jerry_llm_session_cls_bridge_close(struct jerry_llm_session * s);
int  jerry_llm_session_cls_backend(struct jerry_llm_session * s, clsv2_backend_t * out);

/* W26 stage 3 — dual NPU-forward (HTP0) / GPU-backward (Vulkan0) TTT.
 * A session opened with JERRY3_CLS_GPUTTT=1 installs the llama-clsv2 cb_eval tap
 * (llama_clsv2_tap_ctx) at context creation. jerry_llm_session_cls_gputtt()
 * tokenizes `text` (the turn's tokens), runs llama_clsv2_gputtt_run over them
 * (per-layer q/k/v/o/ffn LoRA, GGUF export) and attaches the exported LoRA to
 * the session context (llama_adapter_lora_init + llama_set_adapters_lora).
 * Returns 0 when the pass ran and the LoRA is attached, 1 on failure, and -1
 * when disabled (no tap installed / empty text) — a no-op in the default path. */
int  jerry_llm_session_cls_gputtt(struct jerry_llm_session * s, const char * text);


#endif
