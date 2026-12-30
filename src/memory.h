/* Jerry-3 — CLS-v2 memory host module (W14 / R5, phase 1).
 *
 * Wraps the vendored CLS-v2 C core (vendor/cls, libclsv2) as the agent's
 * bounded memory. A register is one fixed-size CLS state:
 *   - neocortex : INT8 LoRA fast weights grown by Online-TTT (<= 90% of budget)
 *   - hippocampus: bounded token store of salient spans + recency tail (<= 10%)
 *   - spill     : O(1) whole-symbol Bloom boundary against evicted memory
 * The memory module never keeps an unbounded context/KV buffer: ingest is
 * chunked into clsv2_prefill_ex (first chunk) and clsv2_update_diff_ex
 * (incremental chunks/turns), and query decodes only the hippocampus token
 * store, capped by max_context_tokens.
 *
 * Phase 1 (this file) is prompt-level memory: retrieval materializes a bounded
 * text block for the prompt. KV-level integration (llama.cpp
 * eval_salience/eval_and_ttt_chunk/query_step callbacks) is phase 2; see
 * docs/ARCHITECTURE.md.
 *
 * No llama.h dependency: geometry is passed in a plain struct. The agent can
 * obtain GGUF geometry from a loaded llama session and pass it to
 * memory_config_default(). The unit test uses the built-in model-free byte
 * backend; no model or tokenizer is needed.
 */
#ifndef JERRY3_MEMORY_H
#define JERRY3_MEMORY_H

#include "clsv2.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct memory memory_t;

/* ---- model geometry (from the loaded GGUF) ------------------------------- */
typedef struct memory_geometry {
    uint32_t vocab_size;      /* GGUF n_vocab (model vocabulary)                  */
    uint32_t num_layers;      /* GGUF n_layer (default neocortex target count)    */
    uint32_t d_model;         /* GGUF n_embd (0 hides default neocortex targets)  */
    uint32_t context_tokens;  /* fixed llama context window (n_ctx); prompt+gen   */
} memory_geometry_t;

/* ---- optional tokenizer seam --------------------------------------------- */
/* NULL tokenizer => built-in UTF-8 byte tokenizer (token id = byte, effective
 * CLS vocab 256; model-free phase-1 path only). A tokenizer provided here is
 * used for both ingest and retrieval; token IDs must be < geometry.vocab_size.
 * Callbacks return 0 on success and hand back malloc'd buffers (caller frees):
 *   tokenize  : *out_tokens malloc'd [*out_n]; empty text may return n=0/NULL.
 *   detokenize: *out_text malloc'd NUL-terminated text, *out_len bytes.
 * Config pointers are borrowed and must outlive the memory_t. */
typedef struct memory_tokenizer {
    int (*tokenize)(void *ud, const char *text, size_t len,
                    int32_t **out_tokens, size_t *out_n);
    int (*detokenize)(void *ud, const int32_t *tokens, size_t n,
                      char **out_text, size_t *out_len);
    void *ud;
} memory_tokenizer_t;

/* ---- configuration ------------------------------------------------------- */
typedef struct memory_config {
    memory_geometry_t geometry;

    /* W34: explicit neocortex LoRA targets (model projection specs, e.g. the
     * 28x7 dense projections from the GGUF). Copied by memory_open; NULL/0 ->
     * built-in q_proj/v_proj per-layer defaults from geometry.        */
    const clsv2_target_spec_t *targets;
    size_t num_targets;

    /* CLS register budget in bytes (O(1) w.r.t. ingested tokens AND context
     * length). 0 -> CLSV2_DEFAULT_BUDGET_BYTES (32 MiB, reference default);
     * values above it are clamped to it.                             */
    uint64_t budget_bytes;
    /* Hippocampus token cap; 0 -> clsv2_config_default() (1536).      */
    uint32_t max_hippocampus_tokens;
    uint32_t max_episodic_spans;
    /* Retrieval cap (hippocampus tokens decoded into a query context;
     * keeps the most recent tokens). 0 -> derived by memory_config_default,
     * and an explicit 0 after that means "all retained tokens".      */
    uint32_t max_context_tokens;
    /* External ingest chunk size in source bytes; 0 -> 4096. Each chunk is
     * prefilled/updated separately so CLS workspace stays O(chunk).    */
    uint32_t ingest_chunk_bytes;

    const char *repo_id;          /* HMAC isolation tag; NULL -> "jerry3/session"    */
    const clsv2_backend_t *backend; /* LM backend; NULL -> built-in model-free byte
                                      * salience backend (phase-1 tests/demo).        */
    const memory_tokenizer_t *tokenizer; /* NULL -> built-in byte tokenizer          */
    bool session_cache_kv;        /* clsv2_config_t.session_cache_kv; default true    */
    /* CLS Stage-2 Online-TTT steps per chunk: <0 -> clsv2_config_default() (1),
     * 0 -> TTT off (salience still runs; the engine skips the TTT pass).
     * Only meaningful with a backend that implements ttt_step /
     * eval_and_ttt_chunk (the llama-clsv2 bridge); the built-in backend has no
     * TTT callbacks. */
    int32_t ttt_steps;
} memory_config_t;

/* W34: default register budget = CLSV2_DEFAULT_BUDGET_BYTES (32 MiB), the
 * reference CLS-v2 default. It is O(1): independent of the context window
 * (n_ctx), of ingested token count and of session length. */
uint64_t memory_budget_for_geometry(const memory_geometry_t *geometry);

/* Fill cfg from geometry: derives budget_bytes (32 MiB, O(1)), sets
 * max_context_tokens / max_hippocampus_tokens to 4096 and max_episodic_spans to
 * 48 (four times the reference 1536/24; $JERRY3_HIPPO_TOKENS clamps to
 * [256, 16384], $JERRY3_HIPPO_SPANS to [1, 256]), and ingest_chunk_bytes to
 * 4096. Zeroes pointers (byte tokenizer + built-in backend), repo_id NULL. */
void memory_config_default(memory_config_t *cfg, const memory_geometry_t *geometry);
/* ---- open / close -------------------------------------------------------- */
int memory_open(const memory_config_t *cfg, memory_t **out,
                char *err, size_t err_size);
void memory_close(memory_t *mem);
const char *memory_last_error(const memory_t *mem);

/* ---- ingest / update ----------------------------------------------------- */
/* Ingest one agent turn. role != NULL formats the turn as "<role>: <content>"
 * (plus a trailing newline if missing) so retrieved spans keep speaker
 * provenance; role == NULL ingests content verbatim. Text is split at
 * ingest_chunk_bytes (preferring line/space/UTF-8 boundaries); the first
 * applied chunk creates the register (clsv2_prefill_ex), later chunks/turns
 * use the incremental CLS update (clsv2_update_diff_ex). */
int memory_ingest(memory_t *mem, const char *role, const char *content);
/* Ingest raw text verbatim (same chunked prefill/update path). */
int memory_ingest_text(memory_t *mem, const char *text);
/* Explicit incremental update of existing memory via CLS update_diff
 * (prefills if the register is still empty). */
int memory_update(memory_t *mem, const char *diff_text);
/* Tokenize with the memory's tokenizer (same ids ingest uses).
 * *out_tokens is malloc'd, caller frees. Returns 0 on success. */
int memory_tokenize_text(memory_t *mem, const char *text, size_t len,
                         int32_t **out_tokens, size_t *out_n);
/* Reference neo_gate per token for text (router.py: neo_gate =
 * sigmoid((tau_noise_bpb - ambient)/noise_temp), 0 on noise), computed by a
 * route-only prefill diag. *out_gate malloc'd [n], caller frees. 0 on ok. */
int memory_neo_gate(memory_t *mem, const char *text, size_t len,
                    float **out_gate, size_t *out_n);

/* ---- query / retrieve ---------------------------------------------------- */
/* Query identifiers tested against the spill Bloom (W29): the symbols
 * clsv2_site_extract() found in the query, in extraction order. */
#define MEMORY_MAX_QUERY_SYMBOLS 16u
#define MEMORY_QUERY_SYMBOL_MAX 128u

typedef struct memory_context {
    char *text;                    /* malloc'd NUL-terminated retained memory text */
    size_t bytes;
    size_t tokens;                 /* hippocampus tokens decoded                  */
    bool truncated;                /* capped by max_context_tokens               */
    bool needs_exact;              /* spill.should_escalate_to_ol: caller must   */
                                   /* fall back to exact prefill/full context    */
    clsv2_spill_decision_t spill;  /* CLS Stage-4 decision for this query        */
    /* W29 escalated exact re-read: the query symbols and which of them hit the
     * evicted-symbol Bloom (only evaluated when needs_exact is set). */
    size_t num_query_symbols;
    char query_symbols[MEMORY_MAX_QUERY_SYMBOLS][MEMORY_QUERY_SYMBOL_MAX];
    bool query_symbol_evicted[MEMORY_MAX_QUERY_SYMBOLS];
} memory_context_t;

/* Materialize the CLS session KV once (lazy), evaluate the Stage-4 spill
 * boundary on identifiers extracted from prompt, and decode the bounded
 * hippocampus token store into out->text. Caller frees with
 * memory_context_free(). Returns -1 if no memory has been ingested. */
int memory_query(memory_t *mem, const char *prompt, memory_context_t *out);
void memory_context_free(memory_context_t *ctx);

/* ---- persistence (session dir) ------------------------------------------- */
/* Write the serialized CLS register atomically to <session_dir>/cls_register.bin
 * (CLSV2REG v1 binary; C-only layout). Creates session_dir if needed. */
int memory_persist(memory_t *mem, const char *session_dir);
/* Load <session_dir>/cls_register.bin into mem. Verifies the repo-id hash and
 * HMAC isolation tag against mem's config before adopting the register;
 * mismatches fail closed (-1) and leave mem unchanged. */
int memory_load(memory_t *mem, const char *session_dir, char *err, size_t err_size);

/* ---- W30/W34 neocortex version ------------------------------------------- */
/* Monotonic counter bumped whenever reg.neocortex could change (after a
 * successful prefill/update_diff chunk, after memory_load). Returns 0 while
 * there is no register. */
uint64_t memory_neocortex_version(const memory_t *mem);

/* ---- W34 neocortex adapter array (register fast weights) ------------------ */
/* Register plan rank / target count (0/-1 if no register yet). */
int  memory_neocortex_rank(memory_t *mem, uint32_t *out_rank, size_t *out_targets);
/* Unpack the register's packed INT8 neocortex into a malloc'd array of
 * clsv2_lora_adapter_t (plan target order; A = [rank*d_in], B = [d_out*rank],
 * Adam moments NULL). Uses the register's canonical lora_scale
 * (clsv2_lora_scale(lora_alpha, rank)); is_zero registers unpack B = 0.
 * Free with memory_adapters_free(). Returns 0 on success, 1 when there is no
 * register/plan, -1 on error. */
int  memory_neocortex_adapters(memory_t *mem, clsv2_lora_adapter_t **out_adapters,
                               size_t *out_n);
void memory_adapters_free(clsv2_lora_adapter_t *adapters, size_t n);
/* Pack adapters (same order/shapes as the plan) back into the register's
 * neocortex (INT8, canonical lora_scale, is_zero flag) and bump the version.
 * Returns 0 on success. */
int  memory_neocortex_store(memory_t *mem, const clsv2_lora_adapter_t *adapters,
                            size_t n, bool is_zero);
/* Borrowed bounded hippocampus token store (valid until the next ingest). */
int  memory_hippocampus_tokens(memory_t *mem, const int32_t **out_ids, size_t *out_n);
/* True while there is no register or its neocortex is the zero adapter set
 * (no TTT update has been stored yet). */
bool memory_neocortex_is_zero(const memory_t *mem);



/* ---- status -------------------------------------------------------------- */
typedef struct memory_status {
    char     repo_id[128];
    uint32_t vocab_size;          /* effective CLS vocab (256 in byte-token mode)  */
    uint32_t tokenizer_vocab;     /* geometry.vocab_size                           */
    uint32_t num_layers;
    uint32_t d_model;
    uint32_t context_tokens;
    uint32_t max_context_tokens;
    uint32_t ttt_steps;           /* effective CLS Stage-2 TTT steps per chunk     */
    uint64_t budget_bytes;
    uint64_t register_bytes;      /* O(1) exact register size (0 if empty)         */
    uint64_t neocortex_bytes;
    uint64_t hippocampus_bytes;
    uint32_t hippocampus_tokens;  /* valid retained tokens                         */
    uint32_t hippocampus_capacity;
    uint32_t retained_spans;
    uint32_t evicted_spans;
    uint32_t evicted_symbols;
    uint32_t neocortex_rank;
    uint32_t neocortex_targets;
    uint64_t ingest_calls;
    uint64_t update_calls;
    uint64_t ingest_tokens;       /* monotonic tokens ingested via this handle     */
    uint64_t chunks_applied;      /* CLS prefill + update_diff chunk calls         */
    uint64_t query_calls;
    bool     has_register;
    bool     session_materialized;
    uint32_t last_spill_status;   /* clsv2_spill_status_t of last query            */
    bool     last_needs_exact;
    uint32_t last_evicted_symbol_hits;
    float    last_spill_fill_ratio;
    bool     has_last_spill;
} memory_status_t;

void memory_status(const memory_t *mem, memory_status_t *out);

#endif /* JERRY3_MEMORY_H */
