/* Jerry-3 — CLS-v2 memory host module (W14 / R5, phase 1).
 *
 * See src/memory.h for the API contract and docs/ARCHITECTURE.md
 * for how CLS replaces unbounded KV/context growth. This translation unit has
 * no llama.h dependency; it only calls libclsv2 (vendor/cls).
 */
#include "memory.h"
#include "util.h"

#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#define MEMORY_DEFAULT_REPO_ID "jerry3/session"
#define MEMORY_REGISTER_FILE "cls_register.bin"
#define MEMORY_CHUNK_BYTES_DEFAULT 4096u
#define MEMORY_MAX_REGISTER_FILE_BYTES (512ull * 1024ull * 1024ull)

struct memory {
    memory_config_t cfg;              /* borrowed pointers, copied scalars      */
    char repo_id[128];
    clsv2_config_t cls_cfg;
    clsv2_salience_config_t sal_cfg;
    clsv2_backend_t backend;
    memory_tokenizer_t tokenizer;     /* copied; tokenizer.ud borrowed         */
    bool have_tokenizer;
    clsv2_target_spec_t *gen_targets; /* owned when backend targets omitted    */
    size_t gen_num_targets;
    struct { uint32_t unused; } builtin_ctx;

    clsv2_register_t reg;
    bool has_reg;
    uint64_t neo_version;             /* bumped when reg.neocortex may change */
    clsv2_session_t session;
    bool session_valid;

    uint64_t ingest_calls;
    uint64_t update_calls;
    uint64_t ingest_tokens;
    uint64_t chunks_applied;
    uint64_t query_calls;

    bool has_last_spill;
    uint32_t last_spill_status;
    bool last_needs_exact;
    uint32_t last_evicted_symbol_hits;
    float last_spill_fill_ratio;

    char last_error[192];
};

/* ------------------------------------------------------------------ */
/* small helpers                                                       */
/* ------------------------------------------------------------------ */

static int mem_fail(memory_t *m, const char *fmt, ...) {
    if (m) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(m->last_error, sizeof(m->last_error), fmt, ap);
        va_end(ap);
    }
    return -1;
}

static const char *cls_status_str(clsv2_status_t st) {
    switch (st) {
        case CLSV2_OK: return "ok";
        case CLSV2_ERR_INVALID_ARG: return "invalid_arg";
        case CLSV2_ERR_NOMEM: return "nomem";
        case CLSV2_ERR_BAD_FORMAT: return "bad_format";
        case CLSV2_ERR_BUFFER_TOO_SMALL: return "buffer_too_small";
        case CLSV2_ERR_NOT_SUPPORTED: return "not_supported";
        case CLSV2_ERR_ISOLATION_FAIL: return "isolation_fail";
        case CLSV2_ERR_BACKEND: return "backend";
    }
    return "unknown";
}

static int mkdir_p(const char *path) {
    char tmp[PATH_MAX];
    if (!path || !*path) return -1;
    if (snprintf(tmp, sizeof(tmp), "%s", path) >= (int)sizeof(tmp)) return -1;
    size_t n = strlen(tmp);
    while (n > 1 && tmp[n - 1] == '/') tmp[--n] = '\0';
    for (char *p = tmp + 1; *p; ++p) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
            *p = '/';
        }
    }
    if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
    struct stat st;
    if (stat(tmp, &st) != 0 || !S_ISDIR(st.st_mode)) return -1;
    return 0;
}

static int join_path(const char *dir, const char *name, char *out, size_t cap) {
    size_t dlen = strlen(dir);
    int n = snprintf(out, cap, "%s%s%s", dir, (dlen > 0 && dir[dlen - 1] == '/') ? "" : "/", name);
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

/* ------------------------------------------------------------------ */
/* built-in model-free byte backend (flat calibrated salience)         */
/* ------------------------------------------------------------------ */

/* Deterministic byte-level salience: constant calibrated surprisal (2.0 bits,
 * entropy 1.0 < 0.72*log2(256)). With no intrinsic peaks, retention is driven
 * by CLS's Stage-1 plugin/SiteTable spans plus the recency tail. This exists
 * so the memory path can be exercised/tested without a model; phase 2 replaces
 * it with llama.cpp callbacks (eval_salience / eval_and_ttt_chunk). */
static int memory_builtin_eval_salience(void *ctx, const int32_t *tokens, size_t len,
                                        const clsv2_salience_config_t *scfg,
                                        clsv2_salience_step_t *out_steps) {
    (void)ctx; (void)tokens; (void)scfg;
    for (size_t i = 0; i < len; ++i) {
        out_steps[i].surprisal_bits = 2.0f;
        out_steps[i].entropy_bits = 1.0f;
        out_steps[i].top2_mass = 0.90f;
        out_steps[i].topk_mass = 0.95f;
        out_steps[i].bimodal_fork = 0.0f;
        out_steps[i].oligomodal_fork = 0.0f;
        out_steps[i].raw_fork_score = 0.0f;
        out_steps[i].raw_violation_ratio = 0.0f;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* config                                                              */
/* ------------------------------------------------------------------ */

uint64_t memory_budget_for_geometry(const memory_geometry_t *geometry) {
    /* W34 (reference CLS-v2 default): O(1) register budget = 32 MiB, independent
     * of the context window. Larger budgets are clamped to this cap. */
    (void) geometry;
    return (uint64_t) CLSV2_DEFAULT_BUDGET_BYTES;
}

void memory_config_default(memory_config_t *cfg, const memory_geometry_t *geometry) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    if (geometry) cfg->geometry = *geometry;
    cfg->budget_bytes = memory_budget_for_geometry(&cfg->geometry);
    /* Fact memory (hippocampus): 4096 tokens / 48 episodic spans, up from
     * reference 1536/24. Cost is prefix re-decode only on refresh
     * (>=512 pending tokens or adapter change): 4096 tokens at phone
     * prefill is a few seconds, amortized over a coding session, and the
     * 32k context budget subtracts it. JERRY3_HIPPO_TOKENS /
     * JERRY3_HIPPO_SPANS override. */
    cfg->max_context_tokens = 4096u;
    cfg->max_hippocampus_tokens = 4096u;
    cfg->max_episodic_spans = 48u;
    {
        const char * e = getenv("JERRY3_HIPPO_TOKENS");
        if (e && *e) { long v = strtol(e, NULL, 10); if (v >= 256 && v <= 16384) {
            cfg->max_context_tokens = (uint32_t) v;
            cfg->max_hippocampus_tokens = (uint32_t) v; } }
        e = getenv("JERRY3_HIPPO_SPANS");
        if (e && *e) { long v = strtol(e, NULL, 10); if (v >= 1 && v <= 256)
            cfg->max_episodic_spans = (uint32_t) v; }
    }
    cfg->ingest_chunk_bytes = MEMORY_CHUNK_BYTES_DEFAULT;
    cfg->session_cache_kv = true;
    cfg->ttt_steps = 0; /* W34: engine TTT off; per-layer TTT via GPU-TTT */
    cfg->targets = NULL;
    cfg->num_targets = 0;
}

/* Derive default neocortex LoRA target specs from GGUF geometry: two projection
 * targets per layer (q_proj/v_proj, d_in=d_out=d_model). The CLS budget planner
 * selects the rank that fits; names are informational (adapter slots only). */
static int memory_build_targets(memory_t *m) {
    uint32_t nl = m->cfg.geometry.num_layers;
    uint32_t d = m->cfg.geometry.d_model;
    if (nl == 0 || d == 0) return 0;
    if (nl > 512u || d > 65536u) return -1;
    size_t n = (size_t)nl * 2u;
    clsv2_target_spec_t *t = (clsv2_target_spec_t *)calloc(n, sizeof(*t));
    if (!t) return -1;
    for (uint32_t l = 0; l < nl; ++l) {
        snprintf(t[l * 2u].name, sizeof(t[l * 2u].name), "blk.%u.q_proj", (unsigned)l);
        t[l * 2u].d_in = d;
        t[l * 2u].d_out = d;
        snprintf(t[l * 2u + 1u].name, sizeof(t[l * 2u + 1u].name), "blk.%u.v_proj", (unsigned)l);
        t[l * 2u + 1u].d_in = d;
        t[l * 2u + 1u].d_out = d;
    }
    m->gen_targets = t;
    m->gen_num_targets = n;
    return 0;
}

static void memory_invalidate_session(memory_t *m) {
    if (m->session_valid) {
        clsv2_session_free(&m->session);
        m->session_valid = false;
    }
    memset(&m->session, 0, sizeof(m->session));
}

/* ------------------------------------------------------------------ */
/* open / close                                                        */
/* ------------------------------------------------------------------ */

int memory_open(const memory_config_t *cfg, memory_t **out, char *err, size_t err_size) {
    if (err && err_size) err[0] = '\0';
    if (out) *out = NULL;
    if (!cfg || !out) {
        if (err && err_size) snprintf(err, err_size, "invalid memory config");
        return -1;
    }
    memory_t *m = (memory_t *)calloc(1, sizeof(*m));
    if (!m) {
        if (err && err_size) snprintf(err, err_size, "out of memory");
        return -1;
    }
    m->cfg = *cfg;
    if (cfg->repo_id && *cfg->repo_id) {
        snprintf(m->repo_id, sizeof(m->repo_id), "%s", cfg->repo_id);
    } else {
        snprintf(m->repo_id, sizeof(m->repo_id), "%s", MEMORY_DEFAULT_REPO_ID);
    }
    m->cfg.repo_id = m->repo_id; /* own copy; caller pointer is not retained */

    /* Tokenizer seam: NULL => byte mode (effective CLS vocab 256). */
    if (cfg->tokenizer) {
        if (!cfg->tokenizer->tokenize || !cfg->tokenizer->detokenize) {
            if (err && err_size) snprintf(err, err_size, "tokenizer callbacks missing");
            memory_close(m);
            return -1;
        }
        if (cfg->geometry.vocab_size == 0) {
            if (err && err_size) snprintf(err, err_size, "geometry.vocab_size must be > 0 with a tokenizer");
            memory_close(m);
            return -1;
        }
        m->tokenizer = *cfg->tokenizer;
        m->have_tokenizer = true;
        m->backend.vocab_size = cfg->geometry.vocab_size;
    } else {
        if (cfg->geometry.vocab_size < 256u) {
            if (err && err_size) snprintf(err, err_size, "byte tokenizer requires geometry.vocab_size >= 256");
            memory_close(m);
            return -1;
        }
        m->have_tokenizer = false;
        m->backend.vocab_size = 256u; /* byte vocabulary: token id == byte */
    }

    m->backend.num_layers = cfg->geometry.num_layers;
    if (cfg->backend) {
        m->backend = *cfg->backend;
        m->backend.vocab_size = m->have_tokenizer ? cfg->geometry.vocab_size : 256u;
        if (m->backend.num_layers == 0) m->backend.num_layers = cfg->geometry.num_layers;
    } else {
        m->backend.user_ctx = &m->builtin_ctx;
        m->backend.eval_salience = memory_builtin_eval_salience;
    }
    /* Targets (W34): explicit cfg->targets (model projections) win over the
     * backend's own target list; then backend targets; otherwise derive from
     * geometry. */
    if (cfg->targets && cfg->num_targets > 0) {
        m->gen_targets = (clsv2_target_spec_t *) calloc(cfg->num_targets,
                                                        sizeof(*m->gen_targets));
        if (!m->gen_targets) {
            if (err && err_size) snprintf(err, err_size, "out of memory copying neocortex targets");
            memory_close(m);
            return -1;
        }
        memcpy(m->gen_targets, cfg->targets, cfg->num_targets * sizeof(*m->gen_targets));
        m->gen_num_targets = cfg->num_targets;
        m->backend.targets = m->gen_targets;
        m->backend.num_targets = m->gen_num_targets;
    } else if (!m->backend.targets || m->backend.num_targets == 0) {
        if (memory_build_targets(m) != 0) {
            if (err && err_size) snprintf(err, err_size, "failed to build default neocortex targets");
            memory_close(m);
            return -1;
        }
        m->backend.targets = m->gen_targets;
        m->backend.num_targets = m->gen_num_targets;
    }

    /* CLS configuration: O(1) register budget + bounded hippocampus. */
    m->cls_cfg = clsv2_config_default();
    uint64_t budget = cfg->budget_bytes ? cfg->budget_bytes
                                        : memory_budget_for_geometry(&cfg->geometry);
    if (budget > (uint64_t)CLSV2_DEFAULT_BUDGET_BYTES) {
        budget = (uint64_t)CLSV2_DEFAULT_BUDGET_BYTES;
    }
    m->cls_cfg.budget_bytes = budget;
    if (cfg->max_hippocampus_tokens > 0) {
        m->cls_cfg.max_hippocampus_tokens = cfg->max_hippocampus_tokens;
    }
    if (cfg->max_episodic_spans > 0) {
        m->cls_cfg.max_episodic_spans = cfg->max_episodic_spans;
    }
    m->cls_cfg.session_cache_kv = cfg->session_cache_kv;
    /* Retention decay cadence: reference decays B once per
     * prefill/update_diff warm-start (neocortex.py:689-709). Engine
     * update_diff runs on every ingest here, so disable engine decay;
     * agent applies 0.96 once per consolidation chunk instead. */
    m->cls_cfg.retention_decay = 1.0f;
    if (cfg->ttt_steps >= 0) {
        m->cls_cfg.ttt_steps = (uint32_t)(cfg->ttt_steps > 8 ? 8 : cfg->ttt_steps);
    }
    m->sal_cfg = clsv2_salience_config_default();

    clsv2_status_t st = clsv2_config_validate(&m->cls_cfg);
    if (st != CLSV2_OK) {
        if (err && err_size) snprintf(err, err_size, "invalid CLS config (%s)", cls_status_str(st));
        memory_close(m);
        return -1;
    }
    if (m->cfg.ingest_chunk_bytes == 0) m->cfg.ingest_chunk_bytes = MEMORY_CHUNK_BYTES_DEFAULT;
    if (m->cfg.ingest_chunk_bytes < 16u) m->cfg.ingest_chunk_bytes = 16u;

    *out = m;
    return 0;
}

void memory_close(memory_t *m) {
    if (!m) return;
    memory_invalidate_session(m);
    if (m->has_reg) clsv2_register_free(&m->reg);
    free(m->gen_targets);
    free(m);
}

const char *memory_last_error(const memory_t *m) {
    return (m && m->last_error[0]) ? m->last_error : "";
}

/* ------------------------------------------------------------------ */
/* tokenize / chunk / apply                                            */
/* ------------------------------------------------------------------ */

typedef struct {
    int32_t *tokens;
    size_t count;
    int32_t *offsets_s;
    int32_t *offsets_e;
} mem_tokens_t;

static void mem_tokens_free(mem_tokens_t *t) {
    if (!t) return;
    free(t->tokens);
    free(t->offsets_s);
    free(t->offsets_e);
    memset(t, 0, sizeof(*t));
}

static int memory_tokenize(memory_t *m, const char *text, size_t len, mem_tokens_t *out) {
    memset(out, 0, sizeof(*out));
    if (len == 0) return 0;
    if (m->have_tokenizer) {
        int32_t *toks = NULL;
        size_t n = 0;
        if (m->tokenizer.tokenize(m->tokenizer.ud, text, len, &toks, &n) != 0) {
            return mem_fail(m, "tokenizer callback failed");
        }
        if (n > 0 && !toks) {
            return mem_fail(m, "tokenizer returned %zu tokens with NULL buffer", n);
        }
        uint32_t vocab = m->have_tokenizer ? m->cfg.geometry.vocab_size : 256u;
        for (size_t i = 0; i < n; ++i) {
            if (toks[i] < 0 || (uint32_t)toks[i] >= vocab) {
                free(toks);
                return mem_fail(m, "tokenizer produced out-of-vocab token %d", (int)toks[i]);
            }
        }
        out->tokens = toks;
        out->count = n;
        return 0;
    }
    /* Byte tokenizer: token id = UTF-8 byte; exact char<->token offsets (A6). */
    int32_t *toks = (int32_t *)malloc(len * sizeof(int32_t));
    int32_t *os = (int32_t *)malloc(len * sizeof(int32_t));
    int32_t *oe = (int32_t *)malloc(len * sizeof(int32_t));
    if (!toks || !os || !oe) {
        free(toks); free(os); free(oe);
        return mem_fail(m, "out of memory tokenizing %zu bytes", len);
    }
    for (size_t i = 0; i < len; ++i) {
        toks[i] = (int32_t)(uint8_t)text[i];
        os[i] = (int32_t)i;
        oe[i] = (int32_t)(i + 1u);
    }
    out->tokens = toks;
    out->offsets_s = os;
    out->offsets_e = oe;
    out->count = len;
    return 0;
}

int memory_tokenize_text(memory_t *mem, const char *text, size_t len,
                         int32_t **out_tokens, size_t *out_n) {
    if (!mem || !text || !out_tokens || !out_n) return -1;
    *out_tokens = NULL;
    *out_n = 0;
    mem_tokens_t tok;
    if (memory_tokenize(mem, text, len, &tok) != 0) return -1;
    *out_tokens = tok.tokens;
    *out_n = tok.count;
    free(tok.offsets_s);
    free(tok.offsets_e);
    return 0;
}

int memory_neo_gate(memory_t *mem, const char *text, size_t len,
                    float **out_gate, size_t *out_n) {
    if (!mem || !text || !out_gate || !out_n) return -1;
    *out_gate = NULL; *out_n = 0;
    mem_tokens_t tok;
    if (memory_tokenize(mem, text, len, &tok) != 0) return -1;
    if (tok.count == 0) { mem_tokens_free(&tok); return 0; }
    clsv2_config_t cfg = mem->cls_cfg;
    cfg.ttt_steps = 0u;
    clsv2_backend_t backend = mem->backend;
    backend.targets = NULL; backend.num_targets = 0; backend.ttt_step = NULL;
    clsv2_prefill_opts_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.source_bytes = (const uint8_t *)text;
    opts.source_len = len;
    opts.offset_starts = tok.offsets_s;
    opts.offset_ends = tok.offsets_e;
    clsv2_register_t reg; clsv2_prefill_diag_t diag;
    memset(&reg, 0, sizeof(reg)); memset(&diag, 0, sizeof(diag));
    clsv2_status_t st = clsv2_prefill_ex(&cfg, &mem->sal_cfg, &backend,
                                         tok.tokens, tok.count, NULL, &opts, &diag, &reg);
    mem_tokens_free(&tok);
    if (st != CLSV2_OK) { clsv2_prefill_diag_free(&diag); clsv2_register_free(&reg); return -1; }
    size_t n = diag.sig.len;
    float *g = (float *)malloc((n ? n : 1) * sizeof(float));
    if (!g) { clsv2_prefill_diag_free(&diag); clsv2_register_free(&reg); return -1; }
    for (size_t i = 0; i < n; ++i) g[i] = diag.neo_gate ? diag.neo_gate[i] : 1.0f;
    clsv2_prefill_diag_free(&diag);
    clsv2_register_free(&reg);
    *out_gate = g; *out_n = n;
    return 0;
}

/* Choose a chunk length <= limit, preferring a line/space/UTF-8 boundary. */
static size_t memory_next_chunk_len(const char *s, size_t n, size_t limit) {
    if (n <= limit) return n;
    for (size_t i = limit; i > limit / 2u; --i) {
        if (s[i - 1u] == '\n') return i;
    }
    for (size_t i = limit; i > limit / 2u; --i) {
        if (s[i - 1u] == ' ' || s[i - 1u] == '\t') return i;
    }
    size_t cut = limit;
    while (cut > 1u && ((unsigned char)s[cut] & 0xC0u) == 0x80u) --cut;
    return cut;
}

/* Apply one text chunk to the CLS register: prefill when empty, incremental
 * update_diff otherwise. Returns tokens consumed via *out_tokens (optional). */
static int memory_apply_chunk(memory_t *m, const char *text, size_t len, size_t *out_tokens) {
    if (out_tokens) *out_tokens = 0;
    mem_tokens_t tok;
    if (memory_tokenize(m, text, len, &tok) != 0) return -1;
    if (tok.count == 0) {
        mem_tokens_free(&tok);
        return 0;
    }
    clsv2_prefill_opts_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.source_bytes = (const uint8_t *)text;
    opts.source_len = len;
    opts.offset_starts = tok.offsets_s;
    opts.offset_ends = tok.offsets_e;

    int rc = 0;
    if (!m->has_reg) {
        clsv2_register_t reg;
        clsv2_status_t st = clsv2_prefill_ex(&m->cls_cfg, &m->sal_cfg, &m->backend,
                                             tok.tokens, tok.count, m->repo_id,
                                             &opts, NULL, &reg);
        if (st != CLSV2_OK) {
            rc = mem_fail(m, "clsv2_prefill_ex failed (%s)", cls_status_str(st));
        } else {
            m->reg = reg;
            m->has_reg = true;
            m->neo_version++;
            memory_invalidate_session(m);
        }
    } else {
        clsv2_status_t st = clsv2_update_diff_ex(&m->cls_cfg, &m->sal_cfg, &m->backend,
                                                 &m->reg, tok.tokens, tok.count, &opts);
        if (st != CLSV2_OK) {
            rc = mem_fail(m, "clsv2_update_diff_ex failed (%s)", cls_status_str(st));
        } else {
            m->neo_version++;
            memory_invalidate_session(m);
        }
    }
    if (rc == 0 && out_tokens) *out_tokens = tok.count;
    mem_tokens_free(&tok);
    return rc;
}

typedef enum {
    MEMORY_OP_INGEST = 0,
    MEMORY_OP_UPDATE = 1
} memory_op_t;

static int memory_ingest_impl(memory_t *m, const char *text, size_t len, memory_op_t op) {
    if (!m) return -1;
    if (!text) return mem_fail(m, "null text");
    if (len == 0) return 0;
    const size_t limit = m->cfg.ingest_chunk_bytes;
    size_t off = 0;
    size_t total_tokens = 0;
    while (off < len) {
        size_t clen = memory_next_chunk_len(text + off, len - off, limit);
        if (clen == 0) break;
        size_t got = 0;
        if (memory_apply_chunk(m, text + off, clen, &got) != 0) return -1;
        total_tokens += got;
        m->chunks_applied += 1;
        off += clen;
    }
    if (op == MEMORY_OP_UPDATE) {
        m->update_calls += 1;
    } else {
        m->ingest_calls += 1;
    }
    m->ingest_tokens += total_tokens;
    return 0;
}

int memory_ingest_text(memory_t *m, const char *text) {
    if (!m) return -1;
    if (!text) return mem_fail(m, "null text");
    return memory_ingest_impl(m, text, strlen(text), MEMORY_OP_INGEST);
}

int memory_ingest(memory_t *m, const char *role, const char *content) {
    if (!m) return -1;
    if (!content) return mem_fail(m, "null content");
    if (!role || !*role) return memory_ingest_text(m, content);
    j3_buf_t buf;
    j3_buf_init(&buf);
    int rc = j3_buf_append_str(&buf, role);
    if (rc == 0) rc = j3_buf_append_str(&buf, ": ");
    if (rc == 0) rc = j3_buf_append_str(&buf, content);
    size_t clen = strlen(content);
    if (rc == 0 && (clen == 0 || content[clen - 1u] != '\n')) rc = j3_buf_append_char(&buf, '\n');
    if (rc != 0) {
        j3_buf_free(&buf);
        return mem_fail(m, "out of memory formatting ingest turn");
    }
    rc = memory_ingest_impl(m, buf.data ? buf.data : "", buf.len, MEMORY_OP_INGEST);
    j3_buf_free(&buf);
    return rc;
}

int memory_update(memory_t *m, const char *diff_text) {
    if (!m) return -1;
    if (!diff_text) return mem_fail(m, "null update text");
    return memory_ingest_impl(m, diff_text, strlen(diff_text), MEMORY_OP_UPDATE);
}

/* ------------------------------------------------------------------ */
/* query / retrieve                                                    */
/* ------------------------------------------------------------------ */

/* W34: spill-decision-only backend. The host serves answers from the llama
 * context (hippocampus KV materialized by the session prefix + adapter attached
 * in-graph), so the CLS query path here must not run bridge materialize_kv /
 * query_step model decodes; clsv2_query still evaluates the spill boundary on
 * the query symbols and returns the session-bound result. */
static void memory_spill_backend(const memory_t *m, clsv2_backend_t *out) {
    *out = m->backend;
    out->ttt_step = NULL;
    out->eval_and_ttt_chunk = NULL;
    out->eval_hidden_mean = NULL;
    out->materialize_kv = NULL;
    out->query_step = NULL;
    out->materialize_raw_fallback = NULL;
    out->free_raw_fallback = NULL;
}

static int memory_ensure_session(memory_t *m) {
    if (m->session_valid) return 0;
    if (!m->has_reg) return mem_fail(m, "no memory register (ingest first)");
    clsv2_backend_t sb;
    memory_spill_backend(m, &sb);
    clsv2_status_t st = clsv2_materialize_session(&sb, &m->reg, &m->session);
    if (st != CLSV2_OK) {
        return mem_fail(m, "clsv2_materialize_session failed (%s)", cls_status_str(st));
    }
    m->session_valid = true;
    return 0;
}

static int memory_decode_tokens(memory_t *m, const int32_t *ids, size_t n,
                                char **out_text, size_t *out_len) {
    *out_text = NULL;
    *out_len = 0;
    if (n == 0 || !ids) {
        char *empty = j3_strdup("");
        if (!empty) return mem_fail(m, "out of memory");
        *out_text = empty;
        return 0;
    }
    if (m->have_tokenizer) {
        char *text = NULL;
        size_t blen = 0;
        if (m->tokenizer.detokenize(m->tokenizer.ud, ids, n, &text, &blen) != 0 || !text) {
            free(text);
            return mem_fail(m, "detokenizer callback failed");
        }
        if (blen == 0) blen = strlen(text);
        *out_text = text;
        *out_len = blen;
        return 0;
    }
    char *text = (char *)malloc(n + 1u);
    if (!text) return mem_fail(m, "out of memory decoding %zu tokens", n);
    for (size_t i = 0; i < n; ++i) {
        int32_t t = ids[i];
        text[i] = (t >= 0 && t <= 255) ? (char)(uint8_t)t : '?';
    }
    text[n] = '\0';
    *out_text = text;
    *out_len = n;
    return 0;
}

int memory_query(memory_t *m, const char *prompt, memory_context_t *out) {
    if (!m || !prompt || !out) return -1;
    memset(out, 0, sizeof(*out));
    if (!m->has_reg) return mem_fail(m, "no memory register (ingest first)");
    if (memory_ensure_session(m) != 0) return -1;

    /* Query tokens + identifiers for the Stage-4 spill boundary. */
    mem_tokens_t qtok;
    if (memory_tokenize(m, prompt, strlen(prompt), &qtok) != 0) return -1;
    clsv2_site_record_t recs[16];
    size_t nrec = clsv2_site_extract(prompt, strlen(prompt), recs, 16u);
    const char *syms[16];
    size_t nsym = 0;
    for (size_t i = 0; i < nrec && nsym < 16u; ++i) {
        if (recs[i].symbol[0]) syms[nsym++] = recs[i].symbol;
    }

    clsv2_query_result_t qres;
    clsv2_backend_t sb;
    memory_spill_backend(m, &sb);
    clsv2_status_t st = clsv2_query(&sb, &m->session, qtok.tokens, qtok.count,
                                    nsym ? syms : NULL, nsym, &qres);
    mem_tokens_free(&qtok);
    if (st != CLSV2_OK) {
        return mem_fail(m, "clsv2_query failed (%s)", cls_status_str(st));
    }

    m->query_calls += 1;
    m->has_last_spill = true;
    m->last_spill_status = (uint32_t)qres.spill.status;
    m->last_needs_exact = qres.spill.should_escalate_to_ol;
    m->last_evicted_symbol_hits = qres.spill.matched_symbol_count;
    m->last_spill_fill_ratio = qres.spill.bloom_fill_ratio;

    out->spill = qres.spill;
    out->needs_exact = qres.spill.should_escalate_to_ol;
    clsv2_query_result_free(&qres);

    /* W29: expose the query identifiers and which of them hit the evicted-symbol
     * Bloom, so the caller can escalate on needs_exact and re-read the source of
     * the exact (evicted) symbol first. */
    out->num_query_symbols = nsym < MEMORY_MAX_QUERY_SYMBOLS ? nsym : MEMORY_MAX_QUERY_SYMBOLS;
    for (size_t i = 0; i < out->num_query_symbols; ++i) {
        snprintf(out->query_symbols[i], sizeof(out->query_symbols[i]), "%s", syms[i]);
    }
    if (out->needs_exact) {
        for (size_t i = 0; i < out->num_query_symbols; ++i) {
            out->query_symbol_evicted[i] =
                clsv2_spill_contains_symbol(&m->reg.hippocampus.spill, syms[i]);
        }
    }

    /* Decode the bounded hippocampus token store (most recent max_context_tokens). */
    size_t nt = m->reg.hippocampus.num_tokens;
    const int32_t *ids = m->reg.hippocampus.token_ids;
    size_t cap = m->cfg.max_context_tokens;
    size_t start = 0;
    bool truncated = false;
    if (cap > 0 && nt > cap) {
        start = nt - cap;
        truncated = true;
    }
    size_t cnt = nt - start;
    if (memory_decode_tokens(m, ids ? ids + start : NULL, cnt,
                             &out->text, &out->bytes) != 0) {
        free(out->text);
        memset(out, 0, sizeof(*out));
        return -1;
    }
    out->tokens = cnt;
    out->truncated = truncated;
    return 0;
}

void memory_context_free(memory_context_t *ctx) {
    if (!ctx) return;
    free(ctx->text);
    memset(ctx, 0, sizeof(*ctx));
}

/* ------------------------------------------------------------------ */
/* persistence                                                         */
/* ------------------------------------------------------------------ */

int memory_persist(memory_t *m, const char *session_dir) {
    if (!m) return -1;
    if (!m->has_reg) return mem_fail(m, "no memory register to persist");
    if (!session_dir || !*session_dir) return mem_fail(m, "null session dir");
    if (mkdir_p(session_dir) != 0) {
        return mem_fail(m, "cannot create session dir '%s': %s", session_dir, strerror(errno));
    }
    char path[PATH_MAX];
    char tmp[PATH_MAX];
    if (join_path(session_dir, MEMORY_REGISTER_FILE, path, sizeof(path)) != 0 ||
        join_path(session_dir, MEMORY_REGISTER_FILE ".tmp", tmp, sizeof(tmp)) != 0) {
        return mem_fail(m, "session dir path too long");
    }
    size_t need = 0;
    clsv2_status_t st = clsv2_register_serialize(&m->reg, NULL, 0, &need);
    /* Size query returns BUFFER_TOO_SMALL with *out_len = required bytes. */
    if ((st != CLSV2_OK && st != CLSV2_ERR_BUFFER_TOO_SMALL) || need == 0) {
        return mem_fail(m, "serialize size query failed (%s)", cls_status_str(st));
    }
    uint8_t *buf = (uint8_t *)malloc(need);
    if (!buf) return mem_fail(m, "out of memory serializing register");
    st = clsv2_register_serialize(&m->reg, buf, need, &need);
    if (st != CLSV2_OK) {
        free(buf);
        return mem_fail(m, "clsv2_register_serialize failed (%s)", cls_status_str(st));
    }
    FILE *f = fopen(tmp, "wb");
    if (!f) {
        free(buf);
        return mem_fail(m, "cannot open '%s': %s", tmp, strerror(errno));
    }
    bool ok = fwrite(buf, 1, need, f) == need && fflush(f) == 0 && fsync(fileno(f)) == 0;
    if (fclose(f) != 0) ok = false;
    free(buf);
    if (!ok) {
        unlink(tmp);
        return mem_fail(m, "failed writing '%s'", tmp);
    }
    if (rename(tmp, path) != 0) {
        unlink(tmp);
        return mem_fail(m, "failed renaming '%s': %s", path, strerror(errno));
    }
    return 0;
}

int memory_load(memory_t *m, const char *session_dir, char *err, size_t err_size) {
    if (err && err_size) err[0] = '\0';
    if (!m || !session_dir || !*session_dir) {
        if (err && err_size) snprintf(err, err_size, "invalid memory_load arguments");
        return -1;
    }
    char path[PATH_MAX];
    if (join_path(session_dir, MEMORY_REGISTER_FILE, path, sizeof(path)) != 0) {
        if (err && err_size) snprintf(err, err_size, "session dir path too long");
        return -1;
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
        if (err && err_size) snprintf(err, err_size, "cannot open '%s': %s", path, strerror(errno));
        return -1;
    }
    if (fseeko(f, 0, SEEK_END) != 0) {
        fclose(f);
        if (err && err_size) snprintf(err, err_size, "cannot seek '%s'", path);
        return -1;
    }
    off_t sz = ftello(f);
    if (sz <= 0 || (uint64_t)sz > MEMORY_MAX_REGISTER_FILE_BYTES) {
        fclose(f);
        if (err && err_size) snprintf(err, err_size, "bad register file size in '%s'", path);
        return -1;
    }
    if (fseeko(f, 0, SEEK_SET) != 0) {
        fclose(f);
        if (err && err_size) snprintf(err, err_size, "cannot seek '%s'", path);
        return -1;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) {
        fclose(f);
        if (err && err_size) snprintf(err, err_size, "out of memory reading register");
        return -1;
    }
    bool read_ok = fread(buf, 1, (size_t)sz, f) == (size_t)sz;
    fclose(f);
    if (!read_ok) {
        free(buf);
        if (err && err_size) snprintf(err, err_size, "short read on '%s'", path);
        return -1;
    }
    clsv2_register_t reg;
    clsv2_status_t st = clsv2_register_deserialize(buf, (size_t)sz, &reg);
    free(buf);
    if (st != CLSV2_OK) {
        if (err && err_size) snprintf(err, err_size, "clsv2_register_deserialize failed (%s)",
                                      cls_status_str(st));
        return -1;
    }
    /* Fail closed: repo-id hash + HMAC over neo+hip blobs must match our config. */
    if (!clsv2_register_verify_isolation(&reg, m->repo_id,
                                         m->cls_cfg.isolation_hmac_key,
                                         m->cls_cfg.isolation_hmac_key_len)) {
        clsv2_register_free(&reg);
        if (err && err_size) snprintf(err, err_size, "register isolation check failed (repo/key mismatch)");
        return -1;
    }
    if (clsv2_register_exact_bytes(&reg) > reg.config.budget_bytes) {
        clsv2_register_free(&reg);
        if (err && err_size) snprintf(err, err_size, "register exceeds its configured budget");
        return -1;
    }
    memory_invalidate_session(m);
    if (m->has_reg) clsv2_register_free(&m->reg);
    m->reg = reg;
    m->has_reg = true;
    m->neo_version++;
    return 0;
}

/* ------------------------------------------------------------------ */
/* W30 in-register output-weight adapter export                        */
/* ------------------------------------------------------------------ */

uint64_t memory_neocortex_version(const memory_t *m) {
    if (!m || !m->has_reg) return 0;
    return m->neo_version;
}

int memory_neocortex_rank(memory_t *mem, uint32_t *out_rank, size_t *out_targets) {
    if (out_rank) *out_rank = 0;
    if (out_targets) *out_targets = 0;
    if (!mem || !mem->has_reg) return 1;
    if (out_rank) *out_rank = mem->reg.neocortex.plan.rank;
    if (out_targets) *out_targets = mem->reg.neocortex.plan.num_targets;
    return 0;
}

int memory_neocortex_adapters(memory_t *mem, clsv2_lora_adapter_t **out_adapters,
                              size_t *out_n) {
    if (out_adapters) *out_adapters = NULL;
    if (out_n) *out_n = 0;
    if (!mem || !out_adapters || !out_n) return -1;
    if (!mem->has_reg) return 1;
    const clsv2_packed_neocortex_t *pn = &mem->reg.neocortex;
    const size_t n = pn->plan.num_targets;
    const uint32_t rank = pn->plan.rank;
    if (rank == 0 || n == 0 || !pn->plan.targets) return 1;
    if (!pn->q_weights || !pn->scales) {
        return mem_fail(mem, "packed neocortex has no data");
    }
    const float lora_scale = clsv2_lora_scale(mem->cls_cfg.lora_alpha, rank);
    const float inv_scale = 1.0f / (lora_scale > 1e-8f ? lora_scale : 1e-8f);

    clsv2_lora_adapter_t *ads = (clsv2_lora_adapter_t *) calloc(n, sizeof(*ads));
    if (!ads) return mem_fail(mem, "out of memory allocating %zu adapters", n);
    size_t off = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t di = pn->plan.targets[i].d_in;
        const uint32_t dout = pn->plan.targets[i].d_out;
        const size_t na = (size_t) rank * di;
        const size_t nb = (size_t) dout * rank;
        clsv2_lora_adapter_t *ad = &ads[i];
        ad->d_in = di;
        ad->d_out = dout;
        ad->rank = rank;
        ad->A = (float *) malloc(na * sizeof(float));
        ad->B = (float *) malloc(nb * sizeof(float));
        if (!ad->A || !ad->B) {
            memory_adapters_free(ads, n);
            return mem_fail(mem, "out of memory unpacking adapter %zu", i);
        }
        const float sa = pn->scales[i * 2u];
        const float sb = pn->is_zero ? 0.0f : pn->scales[i * 2u + 1u] * inv_scale;
        for (size_t j = 0; j < na; ++j) ad->A[j] = (float) pn->q_weights[off + j] * sa;
        off += na;
        for (size_t j = 0; j < nb; ++j) {
            ad->B[j] = pn->is_zero ? 0.0f
                                    : (float) pn->q_weights[off + j] * sb;
        }
        off += nb;
    }
    *out_adapters = ads;
    *out_n = n;
    return 0;
}

void memory_adapters_free(clsv2_lora_adapter_t *adapters, size_t n) {
    if (!adapters) return;
    for (size_t i = 0; i < n; ++i) clsv2_lora_free(&adapters[i]);
    free(adapters);
}

int memory_neocortex_store(memory_t *mem, const clsv2_lora_adapter_t *adapters,
                           size_t n, bool is_zero) {
    if (!mem || !adapters) return -1;
    if (!mem->has_reg) return mem_fail(mem, "no memory register (ingest first)");
    const clsv2_neocortex_plan_t *plan = &mem->reg.neocortex.plan;
    if (plan->rank == 0 || plan->num_targets == 0 || !plan->targets) {
        return mem_fail(mem, "register has no neocortex plan");
    }
    if (n != plan->num_targets) {
        return mem_fail(mem, "adapter count %zu != plan targets %zu", n, plan->num_targets);
    }
    for (size_t i = 0; i < n; ++i) {
        if (adapters[i].rank != plan->rank || adapters[i].d_in != plan->targets[i].d_in ||
            adapters[i].d_out != plan->targets[i].d_out || !adapters[i].A || !adapters[i].B) {
            return mem_fail(mem, "adapter %zu shape mismatch (rank=%u d_in=%u d_out=%u)",
                            i, (unsigned) adapters[i].rank, (unsigned) adapters[i].d_in,
                            (unsigned) adapters[i].d_out);
        }
    }
    const float lora_scale = clsv2_lora_scale(mem->cls_cfg.lora_alpha, plan->rank);
    /* Final pre-pack trust clamp at 0.97x (reference neocortex.py:1001-1009;
     * INT8 round-trip headroom). Mutates caller adapters in place. */
    {
        const float prepack_cap = mem->cls_cfg.trust_region_max_norm > 0.0f
            ? mem->cls_cfg.trust_region_max_norm * 0.97f : 0.0f;
        for (size_t i = 0; i < n; ++i) {
            float nf = 0.0f;
            clsv2_lora_clamp_trust_region(adapters[i].A, adapters[i].B, plan->rank,
                                          plan->targets[i].d_in, plan->targets[i].d_out,
                                          lora_scale, prepack_cap, &nf);
        }
    }
    clsv2_packed_neocortex_t pn;
    clsv2_status_t st = clsv2_neocortex_pack_int8(plan, adapters, lora_scale, is_zero, &pn);
    if (st != CLSV2_OK) {
        return mem_fail(mem, "clsv2_neocortex_pack_int8 failed (%s)", cls_status_str(st));
    }
    clsv2_packed_neocortex_free(&mem->reg.neocortex);
    mem->reg.neocortex = pn;
    /* The isolation tag covers the serialized neocortex: refresh it so later
     * incremental updates/persist see a consistent register. */
    st = clsv2_register_refresh_isolation(&mem->reg, NULL, 0);
    if (st != CLSV2_OK) {
        return mem_fail(mem, "clsv2_register_refresh_isolation failed (%s)", cls_status_str(st));
    }
    mem->neo_version++;
    return 0;
}

bool memory_neocortex_is_zero(const memory_t *mem) {
    if (!mem || !mem->has_reg) return true;
    return mem->reg.neocortex.is_zero || mem->reg.neocortex.plan.rank == 0 ||
           mem->reg.neocortex.plan.num_targets == 0;
}

int memory_hippocampus_tokens(memory_t *mem, const int32_t **out_ids, size_t *out_n) {
    if (out_ids) *out_ids = NULL;
    if (out_n) *out_n = 0;
    if (!mem || !out_ids || !out_n) return -1;
    if (!mem->has_reg) return 1;
    *out_ids = mem->reg.hippocampus.token_ids;
    *out_n = mem->reg.hippocampus.num_tokens;
    return 0;
}

/* ------------------------------------------------------------------ */
/* status                                                              */
/* ------------------------------------------------------------------ */

void memory_status(const memory_t *m, memory_status_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!m) return;
    snprintf(out->repo_id, sizeof(out->repo_id), "%s", m->repo_id);
    out->vocab_size = m->backend.vocab_size;
    out->tokenizer_vocab = m->cfg.geometry.vocab_size;
    out->num_layers = m->cfg.geometry.num_layers;
    out->d_model = m->cfg.geometry.d_model;
    out->context_tokens = m->cfg.geometry.context_tokens;
    out->max_context_tokens = m->cfg.max_context_tokens;
    out->ttt_steps = m->cls_cfg.ttt_steps;
    out->budget_bytes = m->cls_cfg.budget_bytes;
    out->neocortex_targets = (uint32_t)m->backend.num_targets;
    out->ingest_calls = m->ingest_calls;
    out->update_calls = m->update_calls;
    out->ingest_tokens = m->ingest_tokens;
    out->chunks_applied = m->chunks_applied;
    out->query_calls = m->query_calls;
    out->has_register = m->has_reg;
    out->session_materialized = m->session_valid;
    out->has_last_spill = m->has_last_spill;
    out->last_spill_status = m->last_spill_status;
    out->last_needs_exact = m->last_needs_exact;
    out->last_evicted_symbol_hits = m->last_evicted_symbol_hits;
    out->last_spill_fill_ratio = m->last_spill_fill_ratio;
    if (m->has_reg) {
        out->register_bytes = clsv2_register_exact_bytes(&m->reg);
        out->neocortex_bytes = clsv2_packed_neocortex_exact_bytes(&m->reg.neocortex);
        out->hippocampus_bytes = clsv2_packed_hippocampus_exact_bytes(&m->reg.hippocampus);
        out->hippocampus_tokens = (uint32_t)m->reg.hippocampus.num_tokens;
        out->hippocampus_capacity = (uint32_t)m->reg.hippocampus.token_capacity;
        out->retained_spans = (uint32_t)(m->reg.hippocampus.retained_span_count + 0.5f);
        out->evicted_spans = (uint32_t)(m->reg.hippocampus.evicted_span_count + 0.5f);
        out->evicted_symbols = (uint32_t)(m->reg.hippocampus.evicted_symbol_count + 0.5f);
        out->neocortex_rank = m->reg.neocortex.plan.rank;
    }
}
