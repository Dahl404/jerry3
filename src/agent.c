#include "agent.h"
#include "chat_native.h"
#include "escalate.h"
#include "llm_jerry.h"
#include "memory.h"
#include "json_util.h"
#include "session.h"
#include "toolparse.h"
#include "tools.h"
#include "util.h"

#include <dirent.h>
#include <errno.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <strings.h>
#include <time.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

/* W29: number of most-recent `read` tool paths kept for exact re-read. */
#define AGENT_RECENT_READ_MAX 8u

struct agent_ctx {
    struct jerry_llm_session * llm;
    struct jerry_native_templates * native_tmpl;
    session_log_t * log;
    jerry_msg_list_t messages;
    const jerry_tool_t * tools;
    size_t n_tools;
    jerry_tool_def_t * tool_defs;
    size_t n_tool_defs;
    agent_callbacks_t cbs;
    int32_t n_predict;
    int max_steps;
    bool enable_thinking;
    bool verbose;
    bool show_prompt;
    bool sleep_mode;   /* TTT runs only here (or JERRY3_CLS_TTT=1) */
    bool sleep_direct; /* chunk text already exact; skip accumulator */
    j3_buf_t gen_buf;
    /* W16 live emotion probe state */
    bool emotion_probe;
    /* W21 CLS-v2 bounded memory (prompt-level phase 2) */
    uint32_t n_ctx;
    memory_t * mem;
    bool mem_on;
    int mem_cap;
    char mem_repo[64];
    char mem_dir[PATH_MAX];
    /* W34: model neocortex targets (owned) + TTT/attach bookkeeping. */
    clsv2_target_spec_t * cls_targets;
    size_t cls_num_targets;
    uint64_t cls_ttt_passes;
    uint64_t cls_ttt_skips;
    bool cls_lora_on;
    bool cls_adapters_dirty; /* register adapters changed since last attach */
    bool cls_synced_once;
    bool cls_boundary_pending; /* CLS serving sync allowed at window boundary only */
    uint64_t compactions;
    int64_t cls_prefix_window; /* compaction count at last hippo materialize, -1 none */
    /* TTT consolidation gate: original CLS-v2 shingle-novelty habituation
     * state (neocortex.py prefill gate, clsv2_engine_ttt_chunk_gate). */
    clsv2_shingle_set_t cls_seen;
    bool cls_seen_init;
    uint64_t cls_gate_chunks;
    bool cls_hs_excursion; /* homeostat fired during last generation */
    /* Consolidation chunk accumulator: original CLS-v2 consolidates in
     * 256-token chunks (chunk_size, overlap 32) during prefill, not per
     * chat turn. Ingested text (all roles) accumulates here until a full
     * chunk exists; only then do novelty gate + TTT run, on the chunk. */
    j3_buf_t cls_chunk_buf;
    /* Persistent AdamW state across consolidation chunks (reference: one
     * optimizer for the whole prefill). Register pack/unpack carries A/B
     * only, so m/v/step live here, concatenated per adapter. */
    float * cls_adam_state;
    size_t cls_adam_elems;
    uint64_t cls_adam_step;
    /* W29 CLS escalation: recent `read` tool paths (most recent first) and the
     * count of needs_exact steps that injected a bounded exact excerpt. */
    char * recent_reads[AGENT_RECENT_READ_MAX];
    size_t n_recent_reads;
    uint64_t escalate_excerpts;
    /* Esc = stop everything: set from the host thread (agent_cancel), polled
     * by the turn loop, the generation cancel poll and the bash tool. */
    atomic_bool cancel;
};

void agent_cancel(agent_ctx_t * ctx) {
    if (!ctx) return;
    atomic_store(&ctx->cancel, true);
    jerry_tools_request_cancel();
}

void agent_clear_cancel(agent_ctx_t * ctx) {
    if (!ctx) return;
    atomic_store(&ctx->cancel, false);
    jerry_tools_clear_cancel();
}

bool agent_cancel_requested(const agent_ctx_t * ctx) {
    return ctx ? atomic_load(&((agent_ctx_t *) ctx)->cancel) : false;
}

/* jerry_llm_gen_params.should_stop: polled between prefill chunks and at each
 * generated-token boundary. */
static bool agent_should_stop(void * ud) {
    return agent_cancel_requested((const agent_ctx_t *) ud);
}

static void agent_err(char * err, size_t err_size, const char * msg) {
    if (err && err_size) {
        snprintf(err, err_size, "%s", msg);
    }
}

const char * agent_default_system_prompt(void) {
    return "You are a helpful assistant.";
}

const char * agent_session_path(const agent_ctx_t * ctx) {
    return ctx ? session_path(ctx->log) : "";
}

const jerry_msg_list_t * agent_messages(const agent_ctx_t * ctx) {
    return ctx ? &ctx->messages : NULL;
}

static void agent_on_emotion(const jerry_llm_emotion_event_t * ev, void * ud) {
    agent_ctx_t * ctx = (agent_ctx_t *) ud;
    if (!ctx || !ev) {
        return;
    }
    if (ev->hs_active) {
        ctx->cls_hs_excursion = true;
    }
    if (!ctx->cbs.on_emotion) {
        return;
    }
    j3_emotion_readout_t rd;
    memset(&rd, 0, sizeof(rd));
    rd.n_states = ev->n_states;
    if (rd.n_states > J3_EMOTION_MAX_STATES) {
        rd.n_states = J3_EMOTION_MAX_STATES;
    }
    for (int i = 0; i < rd.n_states; ++i) {
        const char * nm = ev->names[i] ? ev->names[i] : "";
        snprintf(rd.names[i], sizeof(rd.names[i]), "%s", nm);
        rd.scores[i] = ev->scores[i];
    }
    snprintf(rd.top_text, sizeof(rd.top_text), "%s", ev->top_text);
    rd.hs_on = ev->hs_on;
    rd.hs_gain = ev->hs_gain;
    rd.hs_active = ev->hs_active;
    snprintf(rd.hs_active_names, sizeof(rd.hs_active_names), "%s", ev->hs_active_names);
    ctx->cbs.on_emotion(&rd, ctx->cbs.ud);
}

static void agent_on_piece(const char * piece, int32_t len, void * ud) {
    agent_ctx_t * ctx = (agent_ctx_t *) ud;
    if (!ctx || len <= 0) {
        return;
    }
    if (j3_buf_append(&ctx->gen_buf, piece, (size_t) len) != 0) {
        return;
    }
    if (ctx->cbs.on_token) {
        ctx->cbs.on_token(piece, (size_t) len, ctx->cbs.ud);
    }
}

/* W26: monotonic ms for CLS ingest/query timing logs. */
static double agent_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1e3 + (double) ts.tv_nsec / 1e6;
}

/* W34: CLS TTT toggle. Per-layer Online-TTT (dual NPU-forward / GPU-backward
 * over the model's 7 dense projections per layer) is the reference neocortex
 * update; on by default, JERRY3_CLS_TTT=0 disables the TTT pass (register
 * adapters are still synced into generation if present). */
static void agent_progress(agent_ctx_t * ctx, const char * label, float frac) {
    if (ctx && ctx->cbs.on_progress) ctx->cbs.on_progress(label, frac, ctx->cbs.ud);
}

/* Daytime: hippocampus ingest only, no GPU-TTT in the hot path.
 * TTT runs in sleep consolidation, or if JERRY3_CLS_TTT=1 explicitly
 * restores the old every-chunk daytime behaviour. */
static bool agent_cls_ttt_enabled(agent_ctx_t * ctx) {
    if (ctx && ctx->sleep_mode) return true;
    const char * v = getenv("JERRY3_CLS_TTT");
    return v && (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y');
}

/* W34: attach the register's neocortex adapters (all targets) to the
 * generation context, or detach when the register holds the zero adapter set.
 * The ctx adapter set is what materialize (hippocampus prefix) and generation
 * run under (in-graph LoRA application). */
static void agent_cls_sync_register(agent_ctx_t * ctx) {
    if (!ctx || !ctx->mem_on || !ctx->mem || !ctx->llm) {
        return;
    }
    /* Attach rewrites the 91MB adapter GGUF, fsyncs, reloads the LoRA and
     * invalidates hippocampus-prefix + prompt KV. Only do it when the
     * register adapters actually changed (TTT store, or first sync);
     * ingest alone does not change them. */
    if (!ctx->cls_adapters_dirty && ctx->cls_synced_once) {
        return;
    }
    /* CLS serving freeze: ingest continues all window, but the adapter set
     * and hippocampus prefix only change at a window boundary (compaction),
     * so prompt KV reuse is never invalidated mid-task. */
    if (ctx->cls_synced_once && !ctx->cls_boundary_pending) {
        return;
    }
    ctx->cls_boundary_pending = false;
    ctx->cls_adapters_dirty = false;
    ctx->cls_synced_once = true;
    uint32_t rank = 0;
    size_t n_targets = 0;
    if (memory_neocortex_rank(ctx->mem, &rank, &n_targets) != 0 || rank == 0 ||
        n_targets == 0 || !ctx->cls_targets || n_targets != ctx->cls_num_targets) {
        return;
    }
    if (memory_neocortex_is_zero(ctx->mem)) {
        if (ctx->cls_lora_on) {
            jerry_llm_session_cls_attach_adapters(ctx->llm, NULL, NULL, 0, 0);
            ctx->cls_lora_on = false;
        }
        return;
    }
    clsv2_lora_adapter_t * ads = NULL;
    size_t n = 0;
    const int rc = memory_neocortex_adapters(ctx->mem, &ads, &n);
    if (rc == 0) {
        /* A delta-W with B == 0 is a no-op adapter (engine re-packs a warm-start
         * neocortex as is_zero=false even when no TTT step ran): skip it. */
        bool b_nz = false;
        for (size_t i = 0; i < n && !b_nz; ++i) {
            const size_t nb = (size_t) ads[i].d_out * (size_t) ads[i].rank;
            for (size_t k = 0; k < nb; ++k) {
                if (ads[i].B[k] != 0.0f) {
                    b_nz = true;
                    break;
                }
            }
        }
        if (!b_nz) {
            if (ctx->cls_lora_on) {
                jerry_llm_session_cls_attach_adapters(ctx->llm, NULL, NULL, 0, 0);
                ctx->cls_lora_on = false;
            }
        } else if (jerry_llm_session_cls_attach_adapters(ctx->llm, ctx->cls_targets, ads, n,
                                                         rank) == 0) {
            ctx->cls_lora_on = true;
        } else {
            fprintf(stderr, "jerry3: cls neocortex lora: sync failed rank=%u targets=%zu\n",
                    (unsigned) rank, n);
        }
    } else if (rc < 0) {
        fprintf(stderr, "jerry3: cls neocortex adapters: unpack failed: %s\n",
                memory_last_error(ctx->mem));
    }
    memory_adapters_free(ads, n);
}


/* Consolidation gate. Ingest is unconditional: every turn enters the CLS
 * register/hippocampus, which is what retains unbounded context. TTT
 * (neocortex weight update) is selective, following the original CLS-v2
 * methodology the engine applies when it owns TTT
 * (clsv2_engine_ttt_chunk_gate, mirroring neocortex.py prefill):
 *   - shingle novelty (8-token shingles, stride 4) below hab_min_novelty
 *     (0.08) after the first chunk = habituated, skip;
 *   - the per-token habituation NLL gate inside GPU-TTT still applies.
 * Agent-level additions, same principle (prediction error drives learning):
 *   - assistant text is self-generated: higher novelty bar (0.35), so Jerry
 *     does not consolidate his own output (or a degenerate loop) by default;
 *   - a homeostat excursion during generation (confused/surprised drift the
 *     regulator had to correct) overrides the assistant bar: that turn
 *     carried information the model did not expect.
 * Env: JERRY3_CLS_TTT_GATE=0 disables, JERRY3_CLS_TTT_MIN_NOVELTY,
 * JERRY3_CLS_TTT_ASSISTANT_MIN_NOVELTY override thresholds. */
static float agent_env_f(const char * name, float dflt) {
    const char * v = getenv(name);
    if (!v || !*v) return dflt;
    char * end = NULL;
    const float f = strtof(v, &end);
    return (end && end != v) ? f : dflt;
}

static bool agent_cls_ttt_gate(agent_ctx_t * ctx, const char * role,
                               const char * text, float * out_lr_scale) {
    if (out_lr_scale) *out_lr_scale = 1.0f;
    const char * g = getenv("JERRY3_CLS_TTT_GATE");
    if (g && g[0] == '0') {
        return true;
    }
    if (!ctx->cls_seen_init) {
        if (clsv2_shingle_set_init(&ctx->cls_seen, 1u << 15) != CLSV2_OK) {
            return true; /* gate unavailable: keep prior behaviour */
        }
        ctx->cls_seen_init = true;
    }
    if (ctx->cls_seen.count > ctx->cls_seen.capacity * 3u / 4u) {
        clsv2_shingle_set_reset(&ctx->cls_seen);
        ctx->cls_gate_chunks = 0;
    }
    int32_t * toks = NULL;
    size_t n = 0;
    if (memory_tokenize_text(ctx->mem, text, strlen(text), &toks, &n) != 0 ||
        n <= 1u) {
        free(toks);
        return false;
    }
    const float novelty = clsv2_chunk_shingle_novelty(toks, n, &ctx->cls_seen,
                                                      8u, 4u);
    free(toks);
    const bool first = (ctx->cls_gate_chunks == 0);
    ctx->cls_gate_chunks++;
    const float min_nov = agent_env_f("JERRY3_CLS_TTT_MIN_NOVELTY", 0.08f);
    const bool run = first || novelty >= min_nov;
    /* Original: eff_lr = ttt_lr * novelty_scale (floor 0.15 first chunk,
     * min_nov later), per 256-token chunk. */
    float nov_scale = novelty;
    const float floor_nov = first ? 0.15f : min_nov;
    if (nov_scale < floor_nov) nov_scale = floor_nov;
    if (out_lr_scale) *out_lr_scale = nov_scale;
    fprintf(stderr,
            "jerry3: cls ttt gate: chunk role=%s novelty=%.3f min=%.2f "
            "tokens=%zu lr_scale=%.4f -> %s\n",
            role, (double) novelty, (double) min_nov, n,
            (double) nov_scale,
            run ? "consolidate" : "skip (retained in register)");
    if (!run) {
        ctx->cls_ttt_skips++;
    }
    return run;
}

/* W34: per-layer TTT update of the register's neocortex over the text just
 * ingested ("<role>: <content>\n", matching memory_ingest), then sync the
 * updated adapter set to the generation context. A TTT failure leaves the
 * register unchanged (the previous adapters stay active). */
static void agent_cls_ttt_update(agent_ctx_t * ctx, const char * role, const char * content) {
    if (!ctx || !ctx->mem_on || !ctx->mem || !ctx->llm || !role) {
        return;
    }
    if (!agent_cls_ttt_enabled(ctx)) {
        agent_cls_sync_register(ctx);
        return;
    }
    char * text = NULL;
    if (ctx->sleep_direct) {
        /* Sleep replay already cut an exact chunk with role markers in it. */
        text = content ? strdup(content) : NULL;
        if (!text) return;
        goto consolidate;
    }
    {
    const size_t clen = content ? strlen(content) : 0u;
    const size_t rlen = strlen(role);
    text = (char *) malloc(rlen + 2u + clen + 2u);
    if (!text) {
        return;
    }
    memcpy(text, role, rlen);
    memcpy(text + rlen, ": ", 2u);
    if (clen) memcpy(text + rlen + 2u, content, clen);
    size_t tl = rlen + 2u + clen;
    if (tl == 0 || text[tl - 1u] != '\n') {
        text[tl++] = '\n';
    }
    text[tl] = '\0';

    /* Accumulate into a consolidation chunk (original chunk_size=256
     * tokens). All roles accumulate; ingest already retained the text in
     * the register regardless. TTT runs only on a full chunk, which is
     * also what makes novelty/habituation meaningful. */
    if (j3_buf_append_str(&ctx->cls_chunk_buf, text) != 0) {
        free(text);
        agent_cls_sync_register(ctx);
        return;
    }
    free(text);
    text = NULL;
    {
        int32_t * ctoks = NULL;
        size_t cn = 0;
        const float chunk_env = agent_env_f("JERRY3_CLS_TTT_CHUNK_TOKENS", 256.0f);
        const size_t chunk_tokens = chunk_env >= 16.0f ? (size_t) chunk_env : 256u;
        if (memory_tokenize_text(ctx->mem, ctx->cls_chunk_buf.data,
                                 ctx->cls_chunk_buf.len, &ctoks, &cn) != 0) {
            agent_cls_sync_register(ctx);
            return;
        }
        free(ctoks);
        if (cn < chunk_tokens) {
            fprintf(stderr,
                    "jerry3: cls ttt: chunk %zu/%zu tokens, deferring consolidation\n",
                    cn, chunk_tokens);
            agent_cls_sync_register(ctx);
            return;
        }
        /* Flush exactly chunk_tokens worth; keep remainder for next chunk.
         * Tokenizer offsets are not exposed, so binary-search the largest
         * byte prefix whose token count <= chunk_tokens. */
        size_t cut = ctx->cls_chunk_buf.len;
        if (cn > chunk_tokens) {
            size_t lo_b = 0, hi_b = ctx->cls_chunk_buf.len;
            while (lo_b < hi_b) {
                const size_t mid = lo_b + (hi_b - lo_b + 1u) / 2u;
                int32_t * mt = NULL;
                size_t mn = 0;
                if (memory_tokenize_text(ctx->mem, ctx->cls_chunk_buf.data,
                                         mid, &mt, &mn) != 0) {
                    break;
                }
                free(mt);
                if (mn <= chunk_tokens) lo_b = mid;
                else hi_b = mid - 1u;
            }
            if (lo_b > 0 && lo_b < ctx->cls_chunk_buf.len) cut = lo_b;
        }
        text = (char *) malloc(cut + 1u);
        if (!text) {
            agent_cls_sync_register(ctx);
            return;
        }
        memcpy(text, ctx->cls_chunk_buf.data, cut);
        text[cut] = '\0';
        {
            const size_t rem = ctx->cls_chunk_buf.len - cut;
            memmove(ctx->cls_chunk_buf.data, ctx->cls_chunk_buf.data + cut, rem);
            ctx->cls_chunk_buf.len = rem;
            if (ctx->cls_chunk_buf.data) ctx->cls_chunk_buf.data[rem] = '\0';
        }
    }
    }
consolidate:
    agent_progress(ctx, "consolidating: gate", 0.05f);
    float lr_scale = 1.0f;
    if (!agent_cls_ttt_gate(ctx, role, text, &lr_scale)) {
        agent_progress(ctx, NULL, -1.0f);
        free(text);
        agent_cls_sync_register(ctx);
        return;
    }
    ctx->cls_hs_excursion = false;

    uint32_t rank = 0;
    size_t n_targets = 0;
    if (memory_neocortex_rank(ctx->mem, &rank, &n_targets) == 0 && rank > 0 &&
        n_targets > 0 && n_targets == ctx->cls_num_targets && ctx->cls_targets) {
        clsv2_lora_adapter_t * ads = NULL;
        size_t n = 0;
        if (memory_neocortex_adapters(ctx->mem, &ads, &n) == 0 && n == n_targets) {
            size_t adam_elems = 0;
            for (size_t i = 0; i < n; ++i) {
                adam_elems += 2u * ((size_t) ads[i].rank * ads[i].d_in +
                                     (size_t) ads[i].d_out * ads[i].rank);
            }
            if (ctx->cls_adam_state && ctx->cls_adam_elems == adam_elems) {
                float * p = ctx->cls_adam_state;
                for (size_t i = 0; i < n; ++i) {
                    const size_t na = (size_t) ads[i].rank * ads[i].d_in;
                    const size_t nb = (size_t) ads[i].d_out * ads[i].rank;
                    if (ads[i].mA) { memcpy(ads[i].mA, p, na * sizeof(float)); } p += na;
                    if (ads[i].vA) { memcpy(ads[i].vA, p, na * sizeof(float)); } p += na;
                    if (ads[i].mB) { memcpy(ads[i].mB, p, nb * sizeof(float)); } p += nb;
                    if (ads[i].vB) { memcpy(ads[i].vB, p, nb * sizeof(float)); } p += nb;
                    ads[i].step = ctx->cls_adam_step;
                }
            }
            /* Retention decay once per consolidation chunk (reference
             * warm-start decay 0.96 on B, neocortex.py:689-709); engine
             * per-ingest decay is disabled in memory config. */
            for (size_t i = 0; i < n; ++i) {
                const size_t nb = (size_t) ads[i].d_out * ads[i].rank;
                if (ads[i].B) {
                    for (size_t j = 0; j < nb; ++j) ads[i].B[j] *= 0.96f;
                }
            }
            float * neo_gate = NULL; size_t neo_gate_n = 0;
            double gate_mean = 1.0;
            if (memory_neo_gate(ctx->mem, text, strlen(text), &neo_gate, &neo_gate_n) == 0 && neo_gate_n > 0) {
                double ssum = 0.0;
                for (size_t i = 0; i < neo_gate_n; ++i) ssum += neo_gate[i];
                gate_mean = ssum / (double) neo_gate_n;
            } else { free(neo_gate); neo_gate = NULL; neo_gate_n = 0; }
            fprintf(stderr, "jerry3: cls ttt neo_gate mean=%.4f n=%zu\n", gate_mean, neo_gate_n);
            agent_progress(ctx, "consolidating: training", 0.35f);
            const float lora_scale = clsv2_lora_scale(1.0f, rank);
            const double t0 = agent_now_ms();
            jerry_cls_gputtt_stats_t st;
            const int trc = gate_mean < 0.05 ? 2 :
                jerry_llm_session_cls_gputtt_adapters(
                ctx->llm, text, ads, n, rank, lora_scale, lr_scale,
                neo_gate, neo_gate_n, &st);
            free(neo_gate);
            agent_progress(ctx, "consolidating: storing", 0.9f);
            if (trc == 0) {
                float * ns = (float *) realloc(ctx->cls_adam_state,
                                               adam_elems * sizeof(float));
                if (ns) {
                    ctx->cls_adam_state = ns;
                    ctx->cls_adam_elems = adam_elems;
                    float * p = ns;
                    for (size_t i = 0; i < n; ++i) {
                        const size_t na = (size_t) ads[i].rank * ads[i].d_in;
                        const size_t nb = (size_t) ads[i].d_out * ads[i].rank;
                        if (ads[i].mA) memcpy(p, ads[i].mA, na * sizeof(float)); else memset(p, 0, na * sizeof(float)); p += na;
                        if (ads[i].vA) memcpy(p, ads[i].vA, na * sizeof(float)); else memset(p, 0, na * sizeof(float)); p += na;
                        if (ads[i].mB) memcpy(p, ads[i].mB, nb * sizeof(float)); else memset(p, 0, nb * sizeof(float)); p += nb;
                        if (ads[i].vB) memcpy(p, ads[i].vB, nb * sizeof(float)); else memset(p, 0, nb * sizeof(float)); p += nb;
                    }
                    ctx->cls_adam_step = n > 0 ? ads[0].step : 0;
                }
                if (memory_neocortex_store(ctx->mem, ads, n, false) == 0) {
                    ctx->cls_ttt_passes++;
                    ctx->cls_adapters_dirty = true;
                    fprintf(stderr,
                            "jerry3: cls ttt: applied role=%s rank=%u targets=%zu ms=%.1f\n",
                            role, (unsigned) rank, n, agent_now_ms() - t0);
                } else {
                    fprintf(stderr, "jerry3: cls ttt: register store failed: %s\n",
                            memory_last_error(ctx->mem));
                }
            } else if (trc == 2) {
                fprintf(stderr, "jerry3: cls ttt: skipped, neo_gate mean < 0.05 (noise chunk)\n");
            } else {
                fprintf(stderr, "jerry3: cls ttt: pass failed role=%s ms=%.1f\n",
                        role, agent_now_ms() - t0);
            }
        }
        memory_adapters_free(ads, n);
    }
    free(text);
    agent_progress(ctx, "consolidating: syncing", 0.97f);
    agent_cls_sync_register(ctx);
    agent_progress(ctx, NULL, -1.0f);
}

/* W21/W34: best-effort CLS memory ingest (route + hippocampus pack; the
 * neocortex TTT update follows via agent_cls_ttt_update). A failure warns but
 * never fails the turn. */
static void agent_mem_ingest(agent_ctx_t * ctx, const char * role, const char * content) {
    if (!ctx || !ctx->mem_on || !ctx->mem || !role) {
        return;
    }
    const double t0 = agent_now_ms();
    const int rc = memory_ingest(ctx->mem, role, content ? content : "");
    if (rc != 0) {
        fprintf(stderr, "jerry3: cls memory ingest (%s) failed: %s\n",
                role, memory_last_error(ctx->mem));
    } else {
        fprintf(stderr, "jerry3: cls ingest: role=%s bytes=%zu ms=%.1f\n",
                role, content ? strlen(content) : (size_t) 0, agent_now_ms() - t0);
        agent_cls_ttt_update(ctx, role, content);
    }
}

/* W21: best-effort register persist to ctx->mem_dir (skipped when empty). */
static void agent_mem_persist(agent_ctx_t * ctx) {
    if (!ctx || !ctx->mem_on || !ctx->mem || !ctx->mem_dir[0]) {
        return;
    }
    memory_status_t st;
    memory_status(ctx->mem, &st);
    if (!st.has_register) {
        return;
    }
    if (memory_persist(ctx->mem, ctx->mem_dir) != 0) {
        fprintf(stderr, "jerry3: cls memory persist failed: %s\n",
                memory_last_error(ctx->mem));
    }
}


/* ---- Sleep consolidation -------------------------------------------------
 * Daytime ingest is hippocampus-only; TTT is deferred to `jerry3 sleep`,
 * which replays the session JSONL log(s) in gated 256-token chunks.
 * State (~/.jerry3/sleep_watermark.txt, $JERRY3_SLEEP_WATERMARK):
 *   <path>\t<byte offset consolidated>\n ... pending_len=<n>\n<raw pending>
 * Pending is the unconsolidated tail (<1 chunk) so resume is exact.
 * Register + state are checkpointed after every chunk. */
typedef struct { char * path; long long off; } sleep_wm_t;
/* One replayable input file for sleep / TTT corpus consolidation. */
typedef enum {
    SLEEP_FILE_TEXT = 0,   /* raw document text, line by line              */
    SLEEP_FILE_JSONL = 1,  /* one JSON record per line                     */
    SLEEP_FILE_JSON = 2    /* one JSON record or an array of records       */
} sleep_file_kind_t;
typedef struct { char * path; sleep_file_kind_t kind; } sleep_file_t;
typedef struct { sleep_wm_t * v; size_t n, cap; j3_buf_t pending; } sleep_state_t;

static void sleep_state_path(char * out, size_t n) {
    const char * e = getenv("JERRY3_SLEEP_WATERMARK");
    if (e && *e) { snprintf(out, n, "%s", e); return; }
    const char * home = getenv("HOME");
    snprintf(out, n, "%s/.jerry3/sleep_watermark.txt", home && *home ? home : ".");
}
static long long sleep_wm_get(sleep_state_t * s, const char * path) {
    for (size_t i = 0; i < s->n; ++i)
        if (strcmp(s->v[i].path, path) == 0) return s->v[i].off;
    return 0;
}
static void sleep_wm_set(sleep_state_t * s, const char * path, long long off) {
    for (size_t i = 0; i < s->n; ++i)
        if (strcmp(s->v[i].path, path) == 0) { s->v[i].off = off; return; }
    if (s->n == s->cap) {
        size_t nc = s->cap ? s->cap * 2 : 16;
        sleep_wm_t * nv = (sleep_wm_t *) realloc(s->v, nc * sizeof(*nv));
        if (!nv) return;
        s->v = nv; s->cap = nc;
    }
    s->v[s->n].path = strdup(path);
    s->v[s->n].off = off;
    if (s->v[s->n].path) s->n++;
}
static void sleep_state_load(sleep_state_t * s, const char * path) {
    memset(s, 0, sizeof(*s));
    j3_buf_init(&s->pending);
    FILE * f = fopen(path, "rb");
    if (!f) return;
    char * line = NULL; size_t cap = 0; ssize_t r;
    while ((r = getline(&line, &cap, f)) > 0) {
        if (strncmp(line, "pending_len=", 12) == 0) {
            long want = strtol(line + 12, NULL, 10);
            if (want > 0) {
                char * buf = (char *) malloc((size_t) want + 1);
                if (buf) {
                    size_t got = fread(buf, 1, (size_t) want, f);
                    buf[got] = '\0';
                    j3_buf_append(&s->pending, buf, got);
                    free(buf);
                }
            }
            break;
        }
        char * tab = strrchr(line, '\t');
        if (!tab) continue;
        *tab = '\0';
        sleep_wm_set(s, line, strtoll(tab + 1, NULL, 10));
    }
    free(line);
    fclose(f);
}
static int sleep_state_save(sleep_state_t * s, const char * path) {
    char tmp[PATH_MAX];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    /* ensure parent dir */
    char dir[PATH_MAX]; snprintf(dir, sizeof(dir), "%s", path);
    char * slash = strrchr(dir, '/');
    if (slash) { *slash = '\0'; mkdir(dir, 0700); }
    FILE * f = fopen(tmp, "wb");
    if (!f) return -1;
    for (size_t i = 0; i < s->n; ++i)
        fprintf(f, "%s\t%lld\n", s->v[i].path, s->v[i].off);
    fprintf(f, "pending_len=%zu\n", s->pending.len);
    if (s->pending.len) fwrite(s->pending.data, 1, s->pending.len, f);
    if (fflush(f) != 0 || fsync(fileno(f)) != 0) { fclose(f); return -1; }
    if (fclose(f) != 0) return -1;
    return rename(tmp, path);
}
static void sleep_state_free(sleep_state_t * s) {
    for (size_t i = 0; i < s->n; ++i) free(s->v[i].path);
    free(s->v);
    j3_buf_free(&s->pending);
}
static int sleep_cmp_str(const void * a, const void * b) {
    return strcmp(*(char * const *) a, *(char * const *) b);
}

/* Cut the largest byte prefix of buf with <= chunk_tokens tokens.
 * Returns bytes cut, or 0 if buf holds < chunk_tokens. */
static size_t sleep_cut_chunk(agent_ctx_t * ctx, j3_buf_t * buf, size_t chunk_tokens) {
    int32_t * toks = NULL; size_t n = 0;
    if (memory_tokenize_text(ctx->mem, buf->data, buf->len, &toks, &n) != 0) return 0;
    free(toks);
    if (n < chunk_tokens) return 0;
    if (n == chunk_tokens) return buf->len;
    size_t lo = 0, hi = buf->len;
    while (lo < hi) {
        size_t mid = lo + (hi - lo + 1) / 2;
        int32_t * mt = NULL; size_t mn = 0;
        if (memory_tokenize_text(ctx->mem, buf->data, mid, &mt, &mn) != 0) break;
        free(mt);
        if (mn <= chunk_tokens) lo = mid; else hi = mid - 1;
    }
    return lo;
}

/* Append one JSONL/JSON record to the consolidation accumulator. Session logs
 * use {"type": ..., "content": ...}; the common training-dataset shapes are
 * accepted too so a dataset can be fed as-is:
 *   {"prompt": ..., "completion": ...}
 *   {"instruction": ..., "input": ..., "output": ...}   (input optional)
 *   {"question": ..., "answer": ...}
 *   {"text": ...}                                       (raw document)
 *   {"messages": [{"role": ..., "content": ...}, ...]}  (sharegpt/openai)
 * Returns true when something was appended. */
static bool sleep_jsonl_record(const j3_json_val_t * obj, j3_buf_t * acc) {
    if (!obj || obj->kind != J3_JSON_OBJECT) return false;
    {
        const char * type = j3_json_str(j3_json_obj_get(obj, "type"));
        const char * content = j3_json_str(j3_json_obj_get(obj, "content"));
        if (type && content && *content) {
            const char * role = NULL;
            if (strcmp(type, "user") == 0) role = "user";
            else if (strcmp(type, "assistant") == 0) role = "assistant";
            else if (strcmp(type, "tool") == 0 || strcmp(type, "tool_result") == 0) role = "tool";
            /* system/meta/tool_call skipped: prompt, not experience */
            if (role) {
                j3_buf_append_str(acc, role);
                j3_buf_append_str(acc, ": ");
                j3_buf_append_str(acc, content);
                j3_buf_append_str(acc, "\n");
                return true;
            }
        }
    }
    {
        const char * prompt = j3_json_str(j3_json_obj_get(obj, "prompt"));
        const char * completion = j3_json_str(j3_json_obj_get(obj, "completion"));
        if (prompt && *prompt) {
            j3_buf_append_str(acc, "user: ");
            j3_buf_append_str(acc, prompt);
            j3_buf_append_str(acc, "\n");
            if (completion && *completion) {
                j3_buf_append_str(acc, "assistant: ");
                j3_buf_append_str(acc, completion);
                j3_buf_append_str(acc, "\n");
            }
            return true;
        }
    }
    {
        const char * instr = j3_json_str(j3_json_obj_get(obj, "instruction"));
        const char * input = j3_json_str(j3_json_obj_get(obj, "input"));
        const char * out = j3_json_str(j3_json_obj_get(obj, "output"));
        if (instr && *instr) {
            j3_buf_append_str(acc, "user: ");
            j3_buf_append_str(acc, instr);
            if (input && *input) {
                j3_buf_append_str(acc, "\n");
                j3_buf_append_str(acc, input);
            }
            j3_buf_append_str(acc, "\n");
            if (out && *out) {
                j3_buf_append_str(acc, "assistant: ");
                j3_buf_append_str(acc, out);
                j3_buf_append_str(acc, "\n");
            }
            return true;
        }
    }
    {
        const char * q = j3_json_str(j3_json_obj_get(obj, "question"));
        const char * a = j3_json_str(j3_json_obj_get(obj, "answer"));
        if (q && *q) {
            j3_buf_append_str(acc, "user: ");
            j3_buf_append_str(acc, q);
            j3_buf_append_str(acc, "\n");
            if (a && *a) {
                j3_buf_append_str(acc, "assistant: ");
                j3_buf_append_str(acc, a);
                j3_buf_append_str(acc, "\n");
            }
            return true;
        }
    }
    {
        const char * text = j3_json_str(j3_json_obj_get(obj, "text"));
        if (text && *text) {
            j3_buf_append_str(acc, "doc: ");
            j3_buf_append_str(acc, text);
            j3_buf_append_str(acc, "\n");
            return true;
        }
    }
    {
        const j3_json_val_t * msgs = j3_json_obj_get(obj, "messages");
        if (msgs && msgs->kind == J3_JSON_ARRAY && j3_json_len(msgs) > 0) {
            bool any = false;
            const size_t nm = j3_json_len(msgs);
            for (size_t i = 0; i < nm; ++i) {
                const j3_json_val_t * m = j3_json_at(msgs, i);
                const char * role = j3_json_str(j3_json_obj_get(m, "role"));
                const char * c = j3_json_str(j3_json_obj_get(m, "content"));
                if (!role || !c || !*c) continue;
                if (strcmp(role, "system") == 0 || strcmp(role, "developer") == 0) continue;
                j3_buf_append_str(acc, role);
                j3_buf_append_str(acc, ": ");
                j3_buf_append_str(acc, c);
                j3_buf_append_str(acc, "\n");
                any = true;
            }
            return any;
        }
    }
    return false;
}

/* The neocortex plan (rank + target list) only exists once a register has
 * been created, which normally happens on the first daytime ingest. A corpus
 * run on a fresh session dir has no register yet, so bootstrap one from the
 * first chunk (plain ingest: no TTT, Stage-1 salience only). */
static void sleep_ensure_register(agent_ctx_t * ctx, const char * chunk) {
    uint32_t rank = 0;
    size_t n_targets = 0;
    if (memory_neocortex_rank(ctx->mem, &rank, &n_targets) == 0) {
        return; /* register exists */
    }
    if (memory_ingest(ctx->mem, "doc", chunk) != 0) {
        fprintf(stderr, "jerry3: ttt: register bootstrap failed: %s\n",
                memory_last_error(ctx->mem));
        return;
    }
    fprintf(stderr, "jerry3: ttt: register bootstrapped from first chunk\n");
}

/* Feed the accumulator through chunked TTT until it holds < chunk_tokens.
 * `cur` is the per-file byte watermark reported in the checkpoint line. */
static void sleep_drain_chunks(agent_ctx_t * ctx, j3_buf_t * acc,
                               sleep_state_t * st, const char * path,
                               const char * tag, size_t chunk_tokens,
                               long long cur, uint64_t * chunks, double t0,
                               const char * state_path) {
    size_t cut;
    while ((cut = sleep_cut_chunk(ctx, acc, chunk_tokens)) > 0) {
        char * chunk = (char *) malloc(cut + 1);
        if (!chunk) break;
        memcpy(chunk, acc->data, cut); chunk[cut] = '\0';
        size_t rem = acc->len - cut;
        memmove(acc->data, acc->data + cut, rem);
        acc->len = rem; if (acc->data) acc->data[rem] = '\0';
        uint64_t before = ctx->cls_ttt_passes;
        ctx->sleep_direct = true;
        sleep_ensure_register(ctx, chunk);
        agent_cls_ttt_update(ctx, tag, chunk);
        ctx->sleep_direct = false;
        free(chunk);
        (*chunks)++;
        /* Checkpoint: register, then watermark+pending. */
        agent_mem_persist(ctx);
        sleep_wm_set(st, path, cur);
        st->pending.len = 0;
        if (st->pending.data) st->pending.data[0] = '\0';
        if (acc->len) j3_buf_append(&st->pending, acc->data, acc->len);
        sleep_state_save(st, state_path);
        fprintf(stderr,
                "jerry3: %s: chunk %llu %s off=%lld trained=%d passes=%llu skips=%llu elapsed=%.1fs\n",
                tag, (unsigned long long) *chunks, path, cur,
                ctx->cls_ttt_passes > before ? 1 : 0,
                (unsigned long long) ctx->cls_ttt_passes,
                (unsigned long long) ctx->cls_ttt_skips,
                (agent_now_ms() - t0) / 1000.0);
    }
}

/* Shared replay loop for sleep (session logs) and TTT corpus consolidation:
 * all files go through the same gated 256-token chunk pipeline, checkpointing
 * register + per-file byte watermark after each chunk (resumable). */
static int sleep_run_files(agent_ctx_t * ctx, sleep_file_t * files, size_t nf,
                           const char * tag, char * err, size_t err_size) {
    ctx->sleep_mode = true;
    char state_path[PATH_MAX];
    sleep_state_path(state_path, sizeof(state_path));
    sleep_state_t st;
    sleep_state_load(&st, state_path);
    j3_buf_t acc; j3_buf_init(&acc);
    if (st.pending.len) j3_buf_append(&acc, st.pending.data, st.pending.len);

    const float chunk_env = agent_env_f("JERRY3_CLS_TTT_CHUNK_TOKENS", 256.0f);
    const size_t chunk_tokens = chunk_env >= 16.0f ? (size_t) chunk_env : 256u;
    uint64_t chunks = 0;
    const double t0 = agent_now_ms();
    fprintf(stderr, "jerry3: %s: %zu file(s), pending=%zu B, chunk=%zu tok\n",
            tag, nf, acc.len, chunk_tokens);

    for (size_t fi = 0; fi < nf; ++fi) {
        /* Whole-file JSON: parse once, feed each record; no byte watermark. */
        if (files[fi].kind == SLEEP_FILE_JSON) {
            FILE * jf = fopen(files[fi].path, "rb");
            if (!jf) {
                fprintf(stderr, "jerry3: %s: skip unreadable %s\n", tag, files[fi].path);
                continue;
            }
            fseeko(jf, 0, SEEK_END);
            const long long jsz = ftello(jf);
            fseeko(jf, 0, SEEK_SET);
            if (jsz <= 0 || jsz > 48LL * 1024 * 1024) {
                fprintf(stderr,
                        "jerry3: %s: skip %s (size %lld B; JSON cap 48 MiB, use .jsonl)\n",
                        tag, files[fi].path, jsz);
                fclose(jf);
                continue;
            }
            /* Whole-file JSON: the watermark records the file length, so an
             * unchanged file is skipped on resume (use .jsonl for chunk-level
             * resume of large datasets). */
            if (sleep_wm_get(&st, files[fi].path) == jsz) {
                fclose(jf);
                continue;
            }
            char * jbuf = (char *) malloc((size_t) jsz + 1u);
            if (!jbuf) { fclose(jf); continue; }
            const size_t got = fread(jbuf, 1, (size_t) jsz, jf);
            jbuf[got] = '\0';
            fclose(jf);
            char jerr[128]; jerr[0] = '\0';
            j3_json_val_t * root = j3_json_parse(jbuf, jerr, sizeof(jerr));
            free(jbuf);
            if (!root) {
                fprintf(stderr, "jerry3: %s: skip %s (bad JSON: %s)\n",
                        tag, files[fi].path, jerr[0] ? jerr : "parse error");
                continue;
            }
            if (root->kind == J3_JSON_ARRAY) {
                const size_t nrec = j3_json_len(root);
                for (size_t i = 0; i < nrec; ++i) {
                    sleep_jsonl_record(j3_json_at(root, i), &acc);
                    sleep_drain_chunks(ctx, &acc, &st, files[fi].path, tag,
                                       chunk_tokens, 0, &chunks, t0, state_path);
                }
            } else {
                sleep_jsonl_record(root, &acc);
                sleep_drain_chunks(ctx, &acc, &st, files[fi].path, tag,
                                   chunk_tokens, 0, &chunks, t0, state_path);
            }
            j3_json_free(root);
            sleep_wm_set(&st, files[fi].path, jsz);
            st.pending.len = 0;
            if (st.pending.data) st.pending.data[0] = '\0';
            if (acc.len) j3_buf_append(&st.pending, acc.data, acc.len);
            sleep_state_save(&st, state_path);
            continue;
        }
        FILE * f = fopen(files[fi].path, "rb");
        if (!f) {
            fprintf(stderr, "jerry3: %s: skip unreadable %s\n", tag, files[fi].path);
            continue;
        }
        long long off = sleep_wm_get(&st, files[fi].path);
        struct stat fst;
        if (stat(files[fi].path, &fst) == 0 && off > (long long) fst.st_size) off = 0;
        if (off > 0) fseeko(f, (off_t) off, SEEK_SET);
        char * line = NULL; size_t lcap = 0; ssize_t lr;
        long long cur = off;
        while ((lr = getline(&line, &lcap, f)) > 0) {
            cur += lr;
            if (files[fi].kind == SLEEP_FILE_JSONL) {
                char perr[128]; perr[0] = '\0';
                j3_json_val_t * obj = j3_json_parse(line, perr, sizeof(perr));
                if (obj) {
                    sleep_jsonl_record(obj, &acc);
                    j3_json_free(obj);
                }
            } else {
                j3_buf_append(&acc, line, (size_t) lr);
            }
            sleep_drain_chunks(ctx, &acc, &st, files[fi].path, tag,
                               chunk_tokens, cur, &chunks, t0, state_path);
        }
        free(line);
        fclose(f);
        sleep_wm_set(&st, files[fi].path, cur);
        st.pending.len = 0;
        if (st.pending.data) st.pending.data[0] = '\0';
        if (acc.len) j3_buf_append(&st.pending, acc.data, acc.len);
        sleep_state_save(&st, state_path);
    }

    const char * flush = getenv("JERRY3_SLEEP_FLUSH_PARTIAL");
    if (acc.len && flush && flush[0] == '1') {
        ctx->sleep_direct = true;
        agent_cls_ttt_update(ctx, tag, acc.data);
        ctx->sleep_direct = false;
        chunks++;
        acc.len = 0; if (acc.data) acc.data[0] = '\0';
        st.pending.len = 0; if (st.pending.data) st.pending.data[0] = '\0';
        agent_mem_persist(ctx);
        sleep_state_save(&st, state_path);
    }
    fprintf(stderr,
            "jerry3: %s: done chunks=%llu passes=%llu skips=%llu pending=%zu B elapsed=%.1fs\n",
            tag, (unsigned long long) chunks,
            (unsigned long long) ctx->cls_ttt_passes,
            (unsigned long long) ctx->cls_ttt_skips, acc.len,
            (agent_now_ms() - t0) / 1000.0);
    j3_buf_free(&acc);
    sleep_state_free(&st);
    (void) err; (void) err_size;
    return 0;
}

static int sleep_cmp_file(const void * a, const void * b) {
    return strcmp(((const sleep_file_t *) a)->path,
                  ((const sleep_file_t *) b)->path);
}

static void sleep_files_push(sleep_file_t ** files, size_t * nf, size_t * cf,
                             char * own_path, sleep_file_kind_t kind) {
    if (*nf == *cf) {
        size_t nc = *cf ? *cf * 2 : 16;
        sleep_file_t * nv = (sleep_file_t *) realloc(*files, nc * sizeof(*nv));
        if (!nv) {
            free(own_path);
            return;
        }
        *files = nv; *cf = nc;
    }
    (*files)[*nf].path = own_path;
    (*files)[*nf].kind = kind;
    (*nf)++;
}

static void sleep_files_free(sleep_file_t * files, size_t nf) {
    for (size_t i = 0; i < nf; ++i) free(files[i].path);
    free(files);
}

/* Extension of the basename (including the dot), or "" when there is none. */
static const char * sleep_path_ext(const char * path) {
    const char * base = strrchr(path, '/');
    base = base ? base + 1 : path;
    const char * dot = strrchr(base, '.');
    return dot ? dot : "";
}

/* Corpus text detection: sniff up to 4 KiB and reject files with NUL bytes. */
static bool sleep_file_is_text(const char * path) {
    FILE * f = fopen(path, "rb");
    if (!f) return false;
    unsigned char buf[4096];
    const size_t n = fread(buf, 1, sizeof(buf), f);
    fclose(f);
    for (size_t i = 0; i < n; ++i) {
        if (buf[i] == 0) return false;
    }
    return true;
}

/* Recursively collect corpus files: .jsonl/.ndjson as records, .json as a
 * record or array of records, everything else non-binary as raw text.
 * Directory entries are sorted so a replay order is deterministic. */
static int sleep_collect_corpus(const char * path, sleep_file_t ** files,
                                size_t * nf, size_t * cf, int depth) {
    if (depth > 16) return 0;
    struct stat st;
    if (stat(path, &st) != 0) return -1;
    if (S_ISDIR(st.st_mode)) {
        DIR * d = opendir(path);
        if (!d) return -1;
        char ** names = NULL; size_t nn = 0, cn = 0;
        struct dirent * de;
        while ((de = readdir(d)) != NULL) {
            if (de->d_name[0] == '.') continue;
            if (nn == cn) {
                size_t nc = cn ? cn * 2 : 16;
                char ** nv = (char **) realloc(names, nc * sizeof(*nv));
                if (!nv) break;
                names = nv; cn = nc;
            }
            names[nn] = strdup(de->d_name);
            if (names[nn]) nn++;
        }
        closedir(d);
        qsort(names, nn, sizeof(char *), sleep_cmp_str);
        int rc = 0;
        for (size_t i = 0; i < nn; ++i) {
            char child[PATH_MAX];
            snprintf(child, sizeof(child), "%s/%s", path, names[i]);
            if (sleep_collect_corpus(child, files, nf, cf, depth + 1) != 0) rc = -1;
            free(names[i]);
        }
        free(names);
        return rc;
    }
    if (!S_ISREG(st.st_mode)) return 0;
    const char * ext = sleep_path_ext(path);
    sleep_file_kind_t kind = SLEEP_FILE_TEXT;
    if (strcasecmp(ext, ".jsonl") == 0 || strcasecmp(ext, ".ndjson") == 0) {
        kind = SLEEP_FILE_JSONL;
    } else if (strcasecmp(ext, ".json") == 0) {
        kind = SLEEP_FILE_JSON;
    } else if (!sleep_file_is_text(path)) {
        return 0; /* binary: skip */
    }
    char * own = strdup(path);
    if (!own) return -1;
    sleep_files_push(files, nf, cf, own, kind);
    return 0;
}

int agent_sleep_consolidate(agent_ctx_t * ctx, const char * session_dir,
                            const char * session_file, char * err, size_t err_size) {
    if (!ctx || !ctx->mem_on || !ctx->mem) {
        agent_err(err, err_size, "sleep: CLS memory unavailable");
        return -1;
    }
    /* Collect log files. */
    sleep_file_t * files = NULL; size_t nf = 0, cf = 0;
    const char * dir = (session_dir && *session_dir) ? session_dir : session_default_dir();
    if (session_file && *session_file) {
        char * own = strdup(session_file);
        if (!own) { agent_err(err, err_size, "sleep: out of memory"); return -1; }
        sleep_files_push(&files, &nf, &cf, own, SLEEP_FILE_JSONL);
    } else {
        DIR * d = opendir(dir);
        if (!d) { agent_err(err, err_size, "sleep: cannot open session dir"); return -1; }
        struct dirent * de;
        while ((de = readdir(d)) != NULL) {
            size_t ln = strlen(de->d_name);
            if (ln < 7 || strcmp(de->d_name + ln - 6, ".jsonl") != 0) continue;
            char full[PATH_MAX];
            snprintf(full, sizeof(full), "%s/%s", dir, de->d_name);
            char * own = strdup(full);
            if (own) sleep_files_push(&files, &nf, &cf, own, SLEEP_FILE_JSONL);
        }
        closedir(d);
        qsort(files, nf, sizeof(*files), sleep_cmp_file);
    }
    int rc = sleep_run_files(ctx, files, nf, "sleep", err, err_size);
    sleep_files_free(files, nf);
    return rc;
}

int agent_ttt_corpus_consolidate(agent_ctx_t * ctx,
                                 const char * const * paths, size_t n_paths,
                                 char * err, size_t err_size) {
    if (!ctx || !ctx->mem_on || !ctx->mem) {
        agent_err(err, err_size, "ttt: CLS memory unavailable");
        return -1;
    }
    if (!paths || n_paths == 0) {
        agent_err(err, err_size, "ttt: no corpus paths given");
        return -1;
    }
    sleep_file_t * files = NULL; size_t nf = 0, cf = 0;
    for (size_t i = 0; i < n_paths; ++i) {
        if (!paths[i] || !*paths[i]) continue;
        if (sleep_collect_corpus(paths[i], &files, &nf, &cf, 0) != 0) {
            char msg[PATH_MAX + 64];
            snprintf(msg, sizeof(msg), "ttt: cannot read corpus path '%s'", paths[i]);
            agent_err(err, err_size, msg);
            sleep_files_free(files, nf);
            return -1;
        }
    }
    if (nf == 0) {
        agent_err(err, err_size, "ttt: no text files found in corpus");
        sleep_files_free(files, nf);
        return -1;
    }
    int rc = sleep_run_files(ctx, files, nf, "ttt", err, err_size);
    sleep_files_free(files, nf);
    return rc;
}

/* W21: content of the most recent user message (query seed for memory_query). */
static const char * agent_last_user_text(const agent_ctx_t * ctx) {
    for (size_t i = ctx->messages.count; i > 0; --i) {
        const jerry_msg_t * m = &ctx->messages.items[i - 1u];
        if (m->role == JERRY_ROLE_USER) {
            return m->content ? m->content : "";
        }
    }
    return NULL;
}

/* W29: register budget override from JERRY3_CLS_BUDGET_BYTES (uint64 bytes;
 * unset/0/invalid -> 0 = geometry default; memory_open clamps > CLS default). */
static uint64_t agent_cls_budget_override(void) {
    const char * v = getenv("JERRY3_CLS_BUDGET_BYTES");
    if (!v || !*v) {
        return 0;
    }
    char * end = NULL;
    errno = 0;
    const unsigned long long n = strtoull(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0' || n == 0) {
        return 0;
    }
    return (uint64_t) n;
}

/* W29: remember a successful `read` tool path (most recent first, deduped,
 * bounded to AGENT_RECENT_READ_MAX) for the needs_exact exact re-read. */
static void agent_recent_read_push(agent_ctx_t * ctx, const char * path) {
    if (!ctx || !path || !*path) {
        return;
    }
    for (size_t i = 0; i < ctx->n_recent_reads; ++i) {
        if (ctx->recent_reads[i] && strcmp(ctx->recent_reads[i], path) == 0) {
            free(ctx->recent_reads[i]);
            memmove(&ctx->recent_reads[i], &ctx->recent_reads[i + 1u],
                    (ctx->n_recent_reads - i - 1u) * sizeof(ctx->recent_reads[0]));
            ctx->n_recent_reads--;
            break;
        }
    }
    if (ctx->n_recent_reads >= AGENT_RECENT_READ_MAX) {
        free(ctx->recent_reads[AGENT_RECENT_READ_MAX - 1u]);
        ctx->n_recent_reads = AGENT_RECENT_READ_MAX - 1u;
    }
    char * copy = j3_strdup(path);
    if (!copy) {
        return;
    }
    memmove(&ctx->recent_reads[1], &ctx->recent_reads[0],
            ctx->n_recent_reads * sizeof(ctx->recent_reads[0]));
    ctx->recent_reads[0] = copy;
    ctx->n_recent_reads++;
}

static void agent_recent_read_clear(agent_ctx_t * ctx) {
    for (size_t i = 0; i < AGENT_RECENT_READ_MAX; ++i) {
        free(ctx->recent_reads[i]);
        ctx->recent_reads[i] = NULL;
    }
    ctx->n_recent_reads = 0;
}

/* W29: prompt block appended after the capacity notice: the bounded exact
 * excerpt and the source it was re-read from. */
static char * agent_excerpt_block(const char * origin, const char * excerpt) {
    j3_buf_t b;
    j3_buf_init(&b);
    if (j3_buf_append_str(&b, "\n\nExact excerpt re-read from ") != 0 ||
        j3_buf_append_str(&b, origin) != 0 ||
        j3_buf_append_str(&b, " (memory capacity exceeded):\n") != 0 ||
        j3_buf_append_str(&b, excerpt) != 0) {
        j3_buf_free(&b);
        return NULL;
    }
    return b.data ? b.data : j3_strdup("");
}

/* W29 CLS escalation: on needs_exact, re-read the exact source of a target
 * symbol. Targets: the evicted-hit query symbols (from mctx) when any, else
 * all query symbols. Searches the recent `read` files from disk (most recent
 * first, bounded to ESCALATE_FILE_MAX_BYTES each), then the current
 * ctx->messages tool-result contents. Returns a malloc'd prompt block or NULL
 * when nothing was found; matched_sym/source report what was used. */
static char * agent_escalate_harvest(agent_ctx_t * ctx, const memory_context_t * mctx,
                                     char * matched_sym, size_t matched_cap,
                                     char * source, size_t source_cap) {
    if (matched_sym && matched_cap) matched_sym[0] = '\0';
    if (source && source_cap) source[0] = '\0';
    if (!ctx || !mctx || !matched_sym || !matched_cap || !source || !source_cap) {
        return NULL;
    }
    const char * targets[ESCALATE_MAX_SYMBOLS];
    size_t n_targets = 0;
    const size_t n_syms = mctx->num_query_symbols < MEMORY_MAX_QUERY_SYMBOLS
        ? mctx->num_query_symbols : MEMORY_MAX_QUERY_SYMBOLS;
    for (size_t i = 0; i < n_syms && n_targets < ESCALATE_MAX_SYMBOLS; ++i) {
        if (mctx->query_symbol_evicted[i] && mctx->query_symbols[i][0]) {
            targets[n_targets++] = mctx->query_symbols[i];
        }
    }
    if (n_targets == 0) {
        for (size_t i = 0; i < n_syms && n_targets < ESCALATE_MAX_SYMBOLS; ++i) {
            if (mctx->query_symbols[i][0]) {
                targets[n_targets++] = mctx->query_symbols[i];
            }
        }
    }
    if (n_targets == 0) {
        return NULL;
    }

    char excerpt[ESCALATE_EXCERPT_MAX + 1u];
    char sym[ESCALATE_SYMBOL_MAX];
    for (size_t i = 0; i < ctx->n_recent_reads; ++i) {
        const char * path = ctx->recent_reads[i];
        if (!path || !*path) {
            continue;
        }
        if (escalate_extract_from_file(path, targets, n_targets, ESCALATE_FILE_MAX_BYTES,
                                       excerpt, sizeof(excerpt), sym, sizeof(sym)) >= 0) {
            char * block = agent_excerpt_block(path, excerpt);
            if (!block) {
                return NULL;
            }
            snprintf(matched_sym, matched_cap, "%s", sym);
            snprintf(source, source_cap, "%s", path);
            return block;
        }
    }
    /* Fallback: tool-result messages already in ctx->messages (most recent first). */
    for (size_t i = ctx->messages.count; i > 0; --i) {
        const jerry_msg_t * m = &ctx->messages.items[i - 1u];
        if (m->role != JERRY_ROLE_TOOL || !m->content || !m->content[0]) {
            continue;
        }
        if (escalate_extract_excerpt(m->content, strlen(m->content), targets, n_targets,
                                     excerpt, sizeof(excerpt), sym, sizeof(sym)) >= 0) {
            char * block = agent_excerpt_block("tool result", excerpt);
            if (!block) {
                return NULL;
            }
            snprintf(matched_sym, matched_cap, "%s", sym);
            snprintf(source, source_cap, "message");
            return block;
        }
    }
    return NULL;
}

/* W21: prompt-only view of ctx->messages: a copy of the system message
 * (index 0) with the memory block or capacity notice appended, followed by
 * the recent window messages[window_start..count). Only view->items and the
 * replaced system content are owned; all other message fields are borrowed.
 * W29: on needs_exact the notice is followed by exact_block[0..exact_len)
 * (a bounded exact excerpt re-read on escalation) when one was harvested.
 * W32: on needs_exact the bounded memory block (mem_text) is still appended
 * after the notice/excerpt, under a header marking it as partial. */
/* Elide the middle of an over-long message body for the prompt view only
 * (ctx->messages is never modified). Head+tail kept so the model sees what
 * the content was and how it ended; marker tells it to re-read if needed. */
static char * elide_middle(const char * s, size_t cap) {
    static const char marker[] =
        "\n[... elided for context window; re-read the source if needed ...]\n";
    const size_t len = strlen(s);
    if (cap <= sizeof(marker) + 64u) cap = sizeof(marker) + 64u;
    const size_t keep = cap - (sizeof(marker) - 1u);
    const size_t head = keep * 2u / 3u;
    const size_t tail = keep - head;
    char * out = (char *) malloc(cap + 1u);
    if (!out) return NULL;
    memcpy(out, s, head);
    memcpy(out + head, marker, sizeof(marker) - 1u);
    memcpy(out + head + sizeof(marker) - 1u, s + len - tail, tail);
    out[cap] = '\0';
    return out;
}

/* Prompt-only view: system message + messages[window_start..), minus the
 * dropped range [drop_from, drop_until) (oldest tool exchanges of the
 * current turn, dropped atomically by the budget loop), with non-system
 * bodies over content_cap bytes middle-elided (0 = no cap). Owned strings
 * created for the view are returned in *owned (caller frees each + array);
 * *owned_sys is one of them when set. */
static int build_prompt_view(const agent_ctx_t * ctx, size_t window_start,
                             size_t drop_from, size_t drop_until,
                             size_t content_cap,
                             bool needs_exact,
                             const char * exact_block, size_t exact_len,
                             jerry_msg_list_t * view, char ** owned_sys,
                             char *** owned, size_t * n_owned) {
    memset(view, 0, sizeof(*view));
    *owned_sys = NULL;
    *owned = NULL;
    *n_owned = 0;
    const size_t total = ctx->messages.count;
    if (total == 0 || window_start > total) {
        return 0;
    }
    if (drop_from < window_start) drop_from = window_start;
    if (drop_until < drop_from) drop_until = drop_from;
    if (drop_until > total) drop_until = total;
    const size_t n = 1u + (total - window_start) - (drop_until - drop_from);
    jerry_msg_t * items = (jerry_msg_t *) calloc(n, sizeof(*items));
    char ** own = (char **) calloc(2u * n + 1u, sizeof(*own));
    if (!items || !own) {
        free(items);
        free(own);
        return -1;
    }
    size_t n_own = 0;
    items[0] = ctx->messages.items[0];

    if (needs_exact) {
        static const char notice[] =
            "\n\nNotice: memory capacity was exceeded for this query; older details may be missing — re-read the source if needed.";
        const char * base = items[0].content ? items[0].content : "";
        const size_t xlen = (exact_block && exact_len > 0) ? exact_len : 0u;
        const size_t blen = strlen(base) + strlen(notice) + xlen + 1u;
        char * combined = (char *) malloc(blen);
        if (!combined) {
            free(items);
            free(own);
            return -1;
        }
        if (xlen > 0) {
            snprintf(combined, blen, "%s%s%.*s", base, notice, (int) xlen, exact_block);
        } else {
            snprintf(combined, blen, "%s%s", base, notice);
        }
        items[0].content = combined;
        *owned_sys = combined;
        own[n_own++] = combined;
    }
    size_t w = 1u;
    for (size_t i = window_start; i < total; ++i) {
        if (i >= drop_from && i < drop_until) continue;
        items[w] = ctx->messages.items[i];
        if (content_cap > 0 && items[w].role != JERRY_ROLE_SYSTEM) {
            if (items[w].content && strlen(items[w].content) > content_cap) {
                char * e = elide_middle(items[w].content, content_cap);
                if (!e) goto oom;
                items[w].content = e;
                own[n_own++] = e;
            }
            if (items[w].reasoning && strlen(items[w].reasoning) > content_cap) {
                char * e = elide_middle(items[w].reasoning, content_cap);
                if (!e) goto oom;
                items[w].reasoning = e;
                own[n_own++] = e;
            }
        }
        w++;
    }
    view->items = items;
    view->count = w;
    view->cap = n;
    *owned = own;
    *n_owned = n_own;
    return 0;
oom:
    for (size_t i = 0; i < n_own; ++i) free(own[i]);
    free(own);
    free(items);
    *owned_sys = NULL;
    return -1;
}

static void free_prompt_view_owned(char ** owned, size_t n_owned) {
    for (size_t i = 0; i < n_owned; ++i) free(owned[i]);
    free(owned);
}

int agent_open(const agent_config_t * cfg, const agent_callbacks_t * cbs,
               agent_ctx_t ** out, char * err, size_t err_size) {
    if (out) *out = NULL;
    if (err && err_size) err[0] = '\0';
    if (!cfg || !cfg->model_path || !out) {
        agent_err(err, err_size, "invalid agent config (model path required)");
        return -1;
    }

    agent_ctx_t * ctx = (agent_ctx_t *) calloc(1, sizeof(*ctx));
    if (ctx) ctx->cls_prefix_window = -1;
    if (!ctx) {
        agent_err(err, err_size, "out of memory");
        return -1;
    }
    atomic_init(&ctx->cancel, false);
    jerry_tools_clear_cancel();
    jerry_msg_list_init(&ctx->messages);
    j3_buf_init(&ctx->gen_buf);
    j3_buf_init(&ctx->cls_chunk_buf);
    /* No arbitrary limits by default: <=0 means unlimited (generation runs
     * to EOG/stop/context room, tool loop runs until a final answer).
     * Positive cfg values cap explicitly; env overrides when positive. */
    ctx->n_predict = cfg->n_predict;
    ctx->max_steps = cfg->max_steps;
    { const char * e = getenv("JERRY3_N_PREDICT");
      if (e && *e) { long v = strtol(e, NULL, 10); if (v > 0) ctx->n_predict = (int32_t) v; } }
    { const char * e = getenv("JERRY3_MAX_STEPS");
      if (e && *e) { long v = strtol(e, NULL, 10); if (v > 0) ctx->max_steps = (int) v; } }
    ctx->enable_thinking = cfg->enable_thinking;
    ctx->verbose = cfg->verbose;
    ctx->sleep_mode = cfg->sleep_mode;
    ctx->show_prompt = cfg->show_prompt;
    if (cbs) {
        ctx->cbs = *cbs;
    }

    /* Load existing session messages before opening the append handle.
     * Sleep mode creates no session and appends nothing: it replays logs. */
    bool loaded = cfg->sleep_mode;
    if (!cfg->sleep_mode && cfg->session_file && *cfg->session_file) {
        struct stat st;
        if (stat(cfg->session_file, &st) == 0 && st.st_size > 0) {
            if (session_load_messages(cfg->session_file, &ctx->messages, err, err_size) != 0) {
                agent_close(ctx);
                return -1;
            }
            loaded = ctx->messages.count > 0;
        }
    }

    if (!cfg->sleep_mode &&
        session_open(&ctx->log, cfg->session_dir, cfg->session_file,
                     cfg->model_path, err, err_size) != 0) {
        agent_close(ctx);
        return -1;
    }

    if (!loaded) {
        const char * sys = (cfg->system_prompt && *cfg->system_prompt)
            ? cfg->system_prompt : agent_default_system_prompt();
        if (jerry_msg_list_add_simple(&ctx->messages, JERRY_ROLE_SYSTEM, sys) != 0 ||
            session_append_message(ctx->log, &ctx->messages.items[ctx->messages.count - 1]) != 0) {
            agent_err(err, err_size, "failed to append system message");
            agent_close(ctx);
            return -1;
        }
    }

    struct jerry_llm_options lo;
    memset(&lo, 0, sizeof(lo));
    lo.model_path = cfg->model_path;
    lo.device_name = cfg->device_name ? cfg->device_name : "HTP0";
    lo.npu_libs_dir = cfg->npu_libs_dir;
    lo.threads = cfg->threads > 0 ? cfg->threads : 1;
    lo.n_ctx = cfg->n_ctx >= 32 ? cfg->n_ctx : 32768;
    lo.n_predict = ctx->n_predict;
    lo.moe_slot_bank = cfg->moe_slot_bank;
    lo.moe_decode_window = cfg->moe_decode_window;
    lo.moe_prefetch_k = cfg->moe_prefetch_k;
    lo.moe_prefill_resident = cfg->moe_prefill_resident;
    if (jerry_llm_session_open(&lo, &ctx->llm) != 0) {
        agent_err(err, err_size, "failed to load model (llm session open)");
        agent_close(ctx);
        return -1;
    }
    ctx->n_ctx = lo.n_ctx;

    /* W16: enable the live emotion probe before any steering so the neutral
     * baseline (snap_base) is captured with steering off on the first prefill. */
    if (cfg->emotion_probe) {
        const int nst = jerry_llm_session_emotion_enable(
            ctx->llm, cfg->emotions_dir, -1, -1,
            cfg->emotion_stride > 0 ? cfg->emotion_stride : 1);
        if (nst > 0) {
            ctx->emotion_probe = true;
        } else {
            fprintf(stderr, "jerry3: emotion probe unavailable; continuing without it\n");
        }
    }

    /* W20: affect homeostat + optional calibration probe log. */
    if (cfg->emotion_probe && ctx->emotion_probe) {
        if (cfg->homeostat) {
            if (jerry_llm_session_homeostat_enable(ctx->llm, cfg->homeostat_config) != 0) {
                fprintf(stderr, "jerry3: homeostat unavailable; continuing without it\n");
            }
        }
        if (cfg->emotion_log && *cfg->emotion_log) {
            jerry_llm_session_set_probe_log(ctx->llm, cfg->emotion_log);
        }
    }

    /* W21: CLS-v2 bounded memory (prompt-level phase 2). Register lives in
     * the active session directory (the directory of the session JSONL that
     * session_open resolved from cfg->session_dir / $JERRY3_SESSION_DIR /
     * ~/.jerry3/sessions or an explicit --session path). */
    {
        const char * sp = ctx->log ? session_path(ctx->log)
            : (cfg->session_file && *cfg->session_file) ? cfg->session_file
            : (cfg->session_dir && *cfg->session_dir) ? cfg->session_dir
            : session_default_dir();
        if (!ctx->log && !(cfg->session_file && *cfg->session_file)) {
            snprintf(ctx->mem_dir, sizeof(ctx->mem_dir), "%s", sp);
            sp = NULL;
        }
        if (sp) {
        const char * slash = sp ? strrchr(sp, '/') : NULL;
        if (slash && slash > sp) {
            size_t dlen = (size_t) (slash - sp);
            if (dlen >= sizeof(ctx->mem_dir)) {
                dlen = sizeof(ctx->mem_dir) - 1u;
            }
            memcpy(ctx->mem_dir, sp, dlen);
            ctx->mem_dir[dlen] = '\0';
        } else if (slash) {
            snprintf(ctx->mem_dir, sizeof(ctx->mem_dir), "/");
        } else {
            snprintf(ctx->mem_dir, sizeof(ctx->mem_dir), "%s", session_default_dir());
        }
        }
    }
    if (cfg->cls_memory) {
        memory_geometry_t geo;
        memset(&geo, 0, sizeof(geo));
        if (jerry_llm_session_geometry(ctx->llm, &geo.vocab_size, &geo.num_layers,
                                       &geo.d_model, &geo.context_tokens) != 0) {
            fprintf(stderr, "jerry3: cls memory unavailable: geometry query failed\n");
        } else {
            memory_config_t mc;
            memory_config_default(&mc, &geo);
            /* W29: JERRY3_CLS_BUDGET_BYTES overrides the geometry-derived budget
             * (short sessions need enough ingest pressure to hit needs_exact). */
            const uint64_t budget_override = agent_cls_budget_override();
            if (budget_override > 0) {
                mc.budget_bytes = budget_override;
            }
            memory_tokenizer_t tk;
            jerry_llm_session_memory_tokenizer(ctx->llm, &tk);
            mc.tokenizer = &tk;
            /* W26: the CLS backend is the fork's llama-clsv2 bridge over this
             * session (real-logits Stage-1 salience, Stage-2 TTT, KV
             * materialize/query). If the bridge cannot be opened, fall back to
             * the built-in model-free flat salience backend (mc.backend NULL). */
            clsv2_backend_t be;
            memset(&be, 0, sizeof(be));
            bool bridge_ok =
                jerry_llm_session_cls_bridge_open(ctx->llm) == 0 &&
                jerry_llm_session_cls_backend(ctx->llm, &be) == 0 &&
                be.eval_salience != NULL;
            if (bridge_ok) {
                mc.backend = &be;
            } else {
                fprintf(stderr, "jerry3: cls bridge unavailable; falling back to builtin salience\n");
            }
            /* W34: neocortex = the model's 7 dense projections per layer from
             * the GGUF; per-layer TTT is the dual NPU/GPU pass (agent_cls_ttt_update),
             * so the engine's in-context TTT pass stays off. */
            {
                clsv2_target_spec_t * specs = NULL;
                size_t nspecs = 0;
                if (jerry_llm_session_cls_targets(ctx->llm, &specs, &nspecs) == 0 &&
                    specs && nspecs > 0) {
                    ctx->cls_targets = specs;
                    ctx->cls_num_targets = nspecs;
                    mc.targets = specs;
                    mc.num_targets = nspecs;
                } else {
                    fprintf(stderr, "jerry3: cls targets: model projection discovery failed; using defaults\n");
                }
            }
            mc.ttt_steps = 0;
            snprintf(ctx->mem_repo, sizeof(ctx->mem_repo), "%s", "jerry3/session");
            mc.repo_id = ctx->mem_repo;
            char merr[512];
            merr[0] = '\0';
            if (memory_open(&mc, &ctx->mem, merr, sizeof(merr)) != 0) {
                fprintf(stderr, "jerry3: cls memory unavailable: %s\n",
                        merr[0] ? merr : "open failed");
                ctx->mem = NULL;
                ctx->mem_on = false;
            } else {
                ctx->mem_on = true;
                char lerr[512];
                lerr[0] = '\0';
                if (memory_load(ctx->mem, ctx->mem_dir, lerr, sizeof(lerr)) == 0) {
                    if (ctx->verbose) {
                        fprintf(stderr, "[agent] cls memory loaded from %s\n", ctx->mem_dir);
                    }
                } else if (ctx->verbose) {
                    fprintf(stderr, "[agent] cls memory: starting empty (%s)\n",
                            lerr[0] ? lerr : "no register");
                }
                memory_status_t st;
                memory_status(ctx->mem, &st);
                if (budget_override > 0) {
                    fprintf(stderr,
                            "jerry3: cls budget override: requested=%llu B effective=%llu B (JERRY3_CLS_BUDGET_BYTES)\n",
                            (unsigned long long) budget_override,
                            (unsigned long long) st.budget_bytes);
                }
                ctx->mem_cap = (int) st.max_context_tokens;
                fprintf(stderr,
                        "jerry3: cls memory: on repo=%s register=%llu B budget=%llu B cap=%u tok\n",
                        st.repo_id, (unsigned long long) st.register_bytes,
                        (unsigned long long) st.budget_bytes,
                        (unsigned) st.max_context_tokens);
                if (st.neocortex_targets > 0) {
                    fprintf(stderr, "jerry3: cls plan: targets=%u neocortex_budget=%llu B "
                            "hippocampus_tokens=%u rank=%u\n",
                            (unsigned) st.neocortex_targets,
                            (unsigned long long) (st.budget_bytes / 10ull * 9ull),
                            (unsigned) st.hippocampus_tokens,
                            (unsigned) st.neocortex_rank);
                }
                agent_cls_sync_register(ctx);
                if (bridge_ok) {
                    fprintf(stderr, "jerry3: cls backend: llama-clsv2 bridge (real logits; ttt=%u)\n",
                            (unsigned) st.ttt_steps);
                } else {
                    fprintf(stderr, "jerry3: cls backend: builtin\n");
                }
                /* W34: attach the reloaded register's neocortex adapters
                 * (non-zero adapters only) to the generation context. */
                agent_cls_sync_register(ctx);
            }
        }
    }

    fprintf(stderr,"jerry3: agent_open stage tools\n");
    ctx->tools = jerry_tools_builtin(&ctx->n_tools);
    ctx->tool_defs = jerry_tools_defs(ctx->tools, ctx->n_tools, &ctx->n_tool_defs);
    if (!ctx->tool_defs || ctx->n_tool_defs == 0) {
        agent_err(err, err_size, "failed to build tool definitions");
        agent_close(ctx);
        return -1;
    }

    /* W15: native llama-server chat path — common_chat_templates_init(model) reads
     * the GGUF chat template, bos/eos tokens and caps directly from the loaded model. */
    char nerr[512];
    nerr[0] = '\0';
    fprintf(stderr,"jerry3: agent_open stage native templates\n");
    ctx->native_tmpl = jerry_native_templates_init(jerry_llm_session_model(ctx->llm),
                                                   NULL, NULL, NULL, nerr, sizeof(nerr));
    if (!ctx->native_tmpl) {
        char msg[640];
        snprintf(msg, sizeof(msg), "failed to init native chat templates: %s",
                 nerr[0] ? nerr : "unknown error");
        agent_err(err, err_size, msg);
        agent_close(ctx);
        return -1;
    }

    fprintf(stderr,"jerry3: agent_open done\n");
    *out = ctx;
    return 0;
}

void agent_close(agent_ctx_t * ctx) {
    if (!ctx) {
        return;
    }
    agent_mem_persist(ctx);
    agent_recent_read_clear(ctx);
    if (ctx->cls_seen_init) {
        clsv2_shingle_set_free(&ctx->cls_seen);
        ctx->cls_seen_init = false;
    }
    free(ctx->cls_targets);
    ctx->cls_targets = NULL;
    ctx->cls_num_targets = 0;
    if (ctx->mem) {
        memory_close(ctx->mem);
        ctx->mem = NULL;
        ctx->mem_on = false;
    }
    jerry_tools_defs_free(ctx->tool_defs);
    if (ctx->llm) {
        jerry_llm_session_close(ctx->llm);
    }
    if (ctx->native_tmpl) {
        jerry_native_templates_free(ctx->native_tmpl);
    }
    if (ctx->log) {
        session_close(ctx->log);
    }
    jerry_msg_list_free(&ctx->messages);
    j3_buf_free(&ctx->gen_buf);
    j3_buf_free(&ctx->cls_chunk_buf);
    free(ctx);
}

static void gen_buf_reset(agent_ctx_t * ctx) {
    ctx->gen_buf.len = 0;
    if (ctx->gen_buf.data) {
        ctx->gen_buf.data[0] = '\0';
    }
}

static int append_and_log(agent_ctx_t * ctx, jerry_role_t role, const char * content,
                          const char * reasoning, const char * tool_name,
                          const jerry_tool_call_t * calls, size_t n_calls,
                          char * err, size_t err_size) {
    if (jerry_msg_list_add_reloaded(&ctx->messages, role, content, reasoning, tool_name,
                                    NULL, calls, n_calls) != 0) {
        agent_err(err, err_size, "out of memory appending message");
        return -1;
    }
    if (session_append_message(ctx->log, &ctx->messages.items[ctx->messages.count - 1]) != 0) {
        agent_err(err, err_size, "failed to append session log message");
        return -1;
    }
    return 0;
}


/* Context compaction: when the window approaches budget, generate a
 * structured handoff (current state, plan, facts, decisions, next action)
 * and seed the next window with it. CLS ingest/consolidation underneath is
 * the durable tier; this is the working-memory handoff. Returns 0 ok
 * (compacted or not needed), -1 on failure (caller falls back to trim). */
static int agent_maybe_compact(agent_ctx_t * ctx, char * err, size_t err_size) {
    long threshold = 40000;
    const char * e = getenv("JERRY3_COMPACT_TOKENS");
    if (e && *e) { long v = strtol(e, NULL, 10); if (v >= 1024) threshold = v; }
    size_t bytes = 0;
    for (size_t i = 0; i < ctx->messages.count; i++) {
        if (ctx->messages.items[i].content) bytes += strlen(ctx->messages.items[i].content);
        if (ctx->messages.items[i].reasoning) bytes += strlen(ctx->messages.items[i].reasoning);
    }
    if ((long)(bytes / 4) < threshold || ctx->messages.count < 4) return 0;
    fprintf(stderr, "jerry3: compaction: est %zu tokens >= %ld, generating handoff\n",
            bytes / 4, threshold);
    /* Temporary view: all messages + compaction instruction. */
    jerry_msg_list_t view;
    jerry_msg_list_init(&view);
    for (size_t i = 0; i < ctx->messages.count; i++) {
        jerry_msg_t * m = &ctx->messages.items[i];
        if (jerry_msg_list_add_reloaded(&view, m->role, m->content, m->reasoning,
                                        m->tool_name, m->tool_call_id,
                                        m->tool_calls, m->n_tool_calls) != 0) {
            jerry_msg_list_free(&view);
            return -1;
        }
    }
    static const char instr[] =
        "Context compaction. Write a handoff summary that will seed the next "
        "context window so work continues without loss. Use these sections: "
        "Current state. Plan and current step. Established facts (exact file "
        "paths, values, code state, verbatim). Decisions made and why. "
        "Open questions. Next action. Be specific and complete; do not call tools.";
    if (jerry_msg_list_add_simple(&view, JERRY_ROLE_USER, instr) != 0) {
        jerry_msg_list_free(&view);
        return -1;
    }
    struct jerry_native_params * np = NULL;
    int arc = jerry_native_apply(ctx->native_tmpl, &view, NULL, 0, true,
                                 ctx->enable_thinking, &np, err, err_size);
    jerry_msg_list_free(&view);
    if (arc != 0) return -1;
    gen_buf_reset(ctx);
    struct jerry_llm_gen_params gp;
    memset(&gp, 0, sizeof(gp));
    gp.prompt = jerry_native_prompt(np);
    gp.n_predict = 2048;
    gp.add_special = true;
    gp.on_piece = agent_on_piece;
    gp.on_emotion = agent_on_emotion;
    gp.ud = ctx;
    struct jerry_llm_gen_result gres;
    int grc = jerry_llm_session_generate(ctx->llm, &gp, &gres);
    jerry_native_params_free(np);
    if (grc != 0 || !ctx->gen_buf.data || ctx->gen_buf.len == 0) return -1;
    char * handoff = j3_strdup(ctx->gen_buf.data);
    gen_buf_reset(ctx);
    if (!handoff) return -1;
    /* New window: system + handoff + most recent user message. */
    char * sys = j3_strdup(ctx->messages.items[0].content);
    char * last_user = NULL;
    for (size_t i = ctx->messages.count; i > 0; i--) {
        if (ctx->messages.items[i-1].role == JERRY_ROLE_USER) {
            last_user = j3_strdup(ctx->messages.items[i-1].content);
            break;
        }
    }
    jerry_msg_list_free(&ctx->messages);
    jerry_msg_list_init(&ctx->messages);
    jerry_msg_list_add_simple(&ctx->messages, JERRY_ROLE_SYSTEM, sys ? sys : "");
    jerry_msg_list_add_simple(&ctx->messages, JERRY_ROLE_USER, handoff);
    if (last_user && strcmp(last_user, handoff) != 0)
        jerry_msg_list_add_simple(&ctx->messages, JERRY_ROLE_USER, last_user);
    free(sys); free(last_user); free(handoff);
    ctx->compactions++;
    /* Window boundary: CLS serving syncs once here, then freezes again. */
    ctx->cls_boundary_pending = true;
    agent_cls_sync_register(ctx);
    fprintf(stderr, "jerry3: compaction: window %llu seeded, cls synced at boundary\n",
            (unsigned long long) ctx->compactions);
    return 0;
}

static int agent_run_turn_impl(agent_ctx_t * ctx, const char * user_text,
                               char ** out_answer, char * err, size_t err_size) {
    if (out_answer) *out_answer = NULL;
    if (err && err_size) err[0] = '\0';
    if (!ctx || !user_text || !out_answer) {
        agent_err(err, err_size, "invalid agent turn arguments");
        return AGENT_TURN_ERROR;
    }

    if (append_and_log(ctx, JERRY_ROLE_USER, user_text, NULL, NULL, NULL, 0,
                       err, err_size) != 0) {
        return AGENT_TURN_ERROR;
    }
    agent_mem_ingest(ctx, "user", user_text);

    for (int step = 0; ctx->max_steps <= 0 || step < ctx->max_steps; ++step) {
        /* Esc = stop everything: leave the turn at the step boundary. The
         * message this turn started with stays in history unanswered. */
        if (agent_cancel_requested(ctx)) {
            *out_answer = j3_strdup("");
            agent_err(err, err_size, "cancelled");
            gen_buf_reset(ctx);
            return AGENT_TURN_CANCELLED;
        }
        /* Prompt-processing commit point: a host message that was queued while
         * the previous step ran is appended now, BEFORE this step's prompt is
         * built and prefilled, so the model reads it at this prompt processing
         * instead of only after the whole turn ends. It becomes a normal user
         * message in history (and memory ingest), and the step loop continues. */
        if (ctx->cbs.take_injected_user) {
            for (;;) {
                char * injected = ctx->cbs.take_injected_user(ctx->cbs.ud);
                if (!injected) break;
                if (!*injected) {
                    free(injected);
                    continue;
                }
                const int irc = append_and_log(ctx, JERRY_ROLE_USER, injected,
                                               NULL, NULL, NULL, 0, err, err_size);
                if (irc == 0) {
                    agent_mem_ingest(ctx, "user", injected);
                }
                free(injected);
                if (irc != 0) {
                    *out_answer = j3_strdup("");
                    return AGENT_TURN_ERROR;
                }
            }
        }
        if (agent_maybe_compact(ctx, err, err_size) != 0) {
            fprintf(stderr, "jerry3: compaction failed; falling back to prompt trim\n");
        }
        if (step > 0 && step % 50 == 0) {
            /* Warning only, never a stop: operator is watching. */
            fprintf(stderr, "jerry3: tool loop at step %d (no limit; continuing)\n", step);
        }
        /* W21: CLS memory prompt assembly. When memory is on, query the bounded
         * register for the current user text and render a prompt-only view
         * (system + memory block, recent window) that is trimmed to the token
         * budget; ctx->messages itself is never modified by the memory block. */
        memory_context_t mctx;
        memset(&mctx, 0, sizeof(mctx));
        bool have_mctx = false;
        int step_mem_tokens = 0;
        bool step_needs_exact = false;
        char * step_exact_block = NULL;
        const bool use_mem = ctx->mem_on && ctx->mem &&
                             ctx->messages.count > 0 &&
                             ctx->messages.items[0].role == JERRY_ROLE_SYSTEM;
        if (use_mem) {
            const char * qtext = agent_last_user_text(ctx);
            const double tq0 = agent_now_ms();
            if (qtext && memory_query(ctx->mem, qtext, &mctx) == 0) {
                have_mctx = true;
                step_mem_tokens = (int) mctx.tokens;
                fprintf(stderr,
                        "jerry3: cls query: tokens=%zu cap=%d bytes=%zu spill=%u ms=%.1f\n",
                        mctx.tokens, ctx->mem_cap, mctx.bytes,
                        (unsigned) mctx.spill.status, agent_now_ms() - tq0);
                step_needs_exact = mctx.needs_exact;
            } else if (ctx->verbose) {
                fprintf(stderr, "[agent] cls memory query unavailable: %s\n",
                        memory_last_error(ctx->mem));
            }
            if (step_needs_exact) {
                /* W29: escalate on needs_exact - bounded exact re-read of the
                 * needed source instead of only showing the capacity notice. */
                char esym[ESCALATE_SYMBOL_MAX];
                char esrc[PATH_MAX];
                step_exact_block = agent_escalate_harvest(ctx, have_mctx ? &mctx : NULL,
                                                          esym, sizeof(esym),
                                                          esrc, sizeof(esrc));
                if (step_exact_block) {
                    ctx->escalate_excerpts++;
                }
                fprintf(stderr,
                        "jerry3: cls escalate: sym=%s source=%s excerpt=%zu%s\n",
                        esym[0] ? esym : "none",
                        esrc[0] ? esrc : "none",
                        step_exact_block ? strlen(step_exact_block) : (size_t) 0,
                        step_exact_block ? "" : " (memory capacity exceeded; no exact source found)");
                /* W34: no decoded memory text is injected into the prompt; the
                 * bounded hippocampus tokens are the KV prefix materialized below
                 * (CLS serving path) and the exact excerpt (if any) sits in the
                 * system notice. */
            }
        }

        /* W15: render prompt + tool grammar + parser through the native
         * common/ path. The prompt is always budget-trimmed to fit n_ctx
         * (not only when CLS memory is on): slot + prompt + output reserve
         * must fit, otherwise generation hard-fails. Trimming is view-only;
         * ctx->messages and the session log keep everything (CLS ingests
         * it, sleep consolidates it). Stages, oldest first:
         *   1. drop whole user exchanges (sliding window);
         *   2. drop oldest assistant+tool groups within the current turn
         *      (a long tool loop grows the prompt with no new user
         *      boundary to slide to -- the 29559+4096 > 32768 failure);
         *   3. shrink/drop the exact excerpt;
         *   4. middle-elide over-long message bodies, halving the cap.
         * The most recent assistant+tool group is always kept whole until
         * stage 4, and even then only elided, never dropped. */
        struct jerry_native_params * np = NULL;
        {
            /* Hippocampus prefix accounting: the prompt starts after the
             * reserved slot (hippo rounded up to 512, pad-filled), so
             * subtract the slot, not the hippo token count. The slot can
             * still grow at materialize time if hippo grew past it, so
             * budget for max(current slot, rounded hippo). */
            size_t hippo_n = 0;
            if (use_mem) {
                const int32_t * hids = NULL;
                if (memory_hippocampus_tokens(ctx->mem, &hids, &hippo_n) != 0) {
                    hippo_n = 0;
                }
            }
            const int slot_now = (int) jerry_llm_session_cls_prefix_slot(ctx->llm);
            const int slot_hippo = hippo_n > 0
                ? (int) (((hippo_n + 511u) / 512u) * 512u) : 0;
            const int slot = slot_now > slot_hippo ? slot_now : slot_hippo;
            /* Output reserve: an explicit n_predict cap reserves itself.
             * Unlimited generation still needs room to emit a thinking +
             * tool-call step, so reserve a floor (default 2048,
             * JERRY3_OUTPUT_RESERVE); this only bounds how much prompt we
             * keep -- with a short prompt generation still runs to EOG or
             * the full remaining context. */
            int reserve = (int) ctx->n_predict;
            if (reserve <= 0) {
                reserve = 2048;
                const char * e = getenv("JERRY3_OUTPUT_RESERVE");
                if (e && *e) {
                    const long v = strtol(e, NULL, 10);
                    if (v >= 0) reserve = (int) v;
                }
            }
            /* Logical prompt budget is the crosskv rolling window, not
             * main KV cells: main KV is capped at hippo budget + decode
             * reserve, and crosskv rolls/evicts retained positions to
             * fit those cells. Budgeting the prompt against main KV
             * would shrink the active window to the native limit. */
            /* Native Q8 window: prompt budget is n_ctx itself. Compaction
             * (state/plan/facts summary seeding the next window) replaces
             * the old cross-KV rolling window for unbounded activity. */
            int logical_ctx = (int) ctx->n_ctx;
            const int max_reserve = logical_ctx - slot - 1024;
            if (reserve > max_reserve) reserve = max_reserve > 256 ? max_reserve : 256;
            if (reserve < 0) reserve = 0;
            const int budget_tokens = logical_ctx - slot - reserve - 64;
            size_t window_start = 1;
            size_t drop_from = 0, drop_until = 0;
            size_t content_cap = 0;
            size_t exact_len = step_exact_block ? strlen(step_exact_block) : 0u;
            for (;;) {
                jerry_msg_list_t view;
                char * owned_sys = NULL;
                char ** owned = NULL;
                size_t n_owned = 0;
                if (build_prompt_view(ctx, window_start, drop_from, drop_until,
                                      content_cap,
                                      step_needs_exact, step_exact_block, exact_len,
                                      &view, &owned_sys, &owned, &n_owned) != 0) {
                    free(step_exact_block);
                    memory_context_free(&mctx);
                    agent_err(err, err_size, "out of memory building prompt view");
                    return -1;
                }
                const int arc = jerry_native_apply(ctx->native_tmpl, &view,
                                                   ctx->tool_defs, ctx->n_tool_defs,
                                                   /* add_generation_prompt */ true,
                                                   ctx->enable_thinking,
                                                   &np, err, err_size);
                free_prompt_view_owned(owned, n_owned);
                free(view.items);
                if (arc != 0) {
                    free(step_exact_block);
                    memory_context_free(&mctx);
                    return -1;
                }
                const int count = jerry_llm_session_token_count(ctx->llm,
                                                                jerry_native_prompt(np));
                if (count < 0 || count <= budget_tokens) {
                    if (count < 0 && ctx->verbose) {
                        fprintf(stderr, "[agent] prompt token count unavailable; skipping budget trim\n");
                    }
                    break;
                }
                /* Stage 1: drop the oldest exchange: advance the window
                 * start to the next USER boundary. */
                size_t next = 0;
                for (size_t i = window_start + 1u; i < ctx->messages.count; ++i) {
                    if (ctx->messages.items[i].role == JERRY_ROLE_USER) {
                        next = i;
                        break;
                    }
                }
                if (next != 0) {
                    fprintf(stderr,
                            "jerry3: prompt trim: %d tokens > budget %d (slot=%d reserve=%d); window %zu -> %zu\n",
                            count, budget_tokens, slot, reserve, window_start, next);
                    window_start = next;
                    drop_from = drop_until = 0;
                    jerry_native_params_free(np);
                    np = NULL;
                    continue;
                }
                /* Stage 2: current turn only. Drop the oldest
                 * assistant+tool group after the latest user message,
                 * keeping the most recent group. A group is an assistant
                 * message plus its following tool messages; dropping them
                 * together keeps tool calls/results paired for the
                 * template. */
                {
                    size_t last_user = window_start;
                    for (size_t i = window_start; i < ctx->messages.count; ++i) {
                        if (ctx->messages.items[i].role == JERRY_ROLE_USER) last_user = i;
                    }
                    /* Groups after last_user, as [start, end) ranges. */
                    size_t g_start = 0, g_end = 0, last_g_start = 0;
                    size_t scan = drop_until > last_user + 1u ? drop_until : last_user + 1u;
                    for (size_t i = scan; i < ctx->messages.count; ) {
                        if (ctx->messages.items[i].role != JERRY_ROLE_ASSISTANT) { i++; continue; }
                        size_t j = i + 1u;
                        while (j < ctx->messages.count &&
                               ctx->messages.items[j].role == JERRY_ROLE_TOOL) j++;
                        if (g_start == 0) { g_start = i; g_end = j; }
                        last_g_start = i;
                        i = j;
                    }
                    if (g_start != 0 && g_start < last_g_start) {
                        if (drop_from == 0) drop_from = g_start;
                        drop_until = g_end;
                        fprintf(stderr,
                                "jerry3: prompt trim: %d tokens > budget %d (slot=%d reserve=%d); dropping tool exchange [%zu,%zu) of current turn\n",
                                count, budget_tokens, slot, reserve, g_start, g_end);
                        jerry_native_params_free(np);
                        np = NULL;
                        continue;
                    }
                }
                /* Stage 3: shrink then drop the exact excerpt. */
                if (exact_len > 0) {
                    const size_t next_len = exact_len / 2u < 128u ? 0u : exact_len / 2u;
                    fprintf(stderr,
                            "jerry3: prompt trim: %d tokens > budget %d; exact excerpt %zu -> %zu bytes\n",
                            count, budget_tokens, exact_len, next_len);
                    exact_len = next_len;
                    jerry_native_params_free(np);
                    np = NULL;
                    continue;
                }
                /* Stage 4: middle-elide over-long bodies, halving the cap
                 * (bytes; ~4 bytes/token, starts generous). Floor keeps
                 * head+tail+marker readable; if even that overflows the
                 * system prompt alone is too big and generation will
                 * report it -- nothing else can be shed. */
                {
                    const size_t next_cap = content_cap == 0 ? 16384u : content_cap / 2u;
                    if (next_cap >= 512u) {
                        fprintf(stderr,
                                "jerry3: prompt trim: %d tokens > budget %d; eliding bodies over %zu bytes\n",
                                count, budget_tokens, next_cap);
                        content_cap = next_cap;
                        jerry_native_params_free(np);
                        np = NULL;
                        continue;
                    }
                }
                fprintf(stderr,
                        "jerry3: prompt trim: %d tokens > budget %d after all stages; sending minimal prompt\n",
                        count, budget_tokens);
                break;
            }
        }
        free(step_exact_block);
        memory_context_free(&mctx);
        const char * prompt = jerry_native_prompt(np);
        if (ctx->show_prompt) {
            fprintf(stderr, "\n----- rendered prompt (%zu bytes) -----\n%s\n----- end prompt -----\n",
                    strlen(prompt), prompt);
        }

        /* Native apply already stripped the template leading bos_token when the
         * model's add_bos flag is set; tokenize like llama-server (add_special=true). */
        gen_buf_reset(ctx);

        size_t n_pats = jerry_native_trigger_pattern_count(np);
        const char ** pats = NULL;
        if (n_pats > 0) {
            pats = (const char **) malloc(n_pats * sizeof(*pats));
            if (!pats) {
                jerry_native_params_free(np);
                agent_err(err, err_size, "out of memory for grammar triggers");
                return -1;
            }
            for (size_t i = 0; i < n_pats; ++i) {
                pats[i] = jerry_native_trigger_pattern(np, i);
            }
        }
        size_t n_toks = jerry_native_trigger_token_count(np);
        int32_t * toks = NULL;
        if (n_toks > 0) {
            toks = (int32_t *) malloc(n_toks * sizeof(*toks));
            if (!toks) {
                free(pats);
                jerry_native_params_free(np);
                agent_err(err, err_size, "out of memory for grammar trigger tokens");
                return -1;
            }
            for (size_t i = 0; i < n_toks; ++i) {
                toks[i] = jerry_native_trigger_token(np, i);
            }
        }
        size_t n_stops = jerry_native_stop_count(np);
        const char ** stop_arr = NULL;
        if (n_stops > 0) {
            stop_arr = (const char **) malloc((n_stops + 1) * sizeof(*stop_arr));
            if (!stop_arr) {
                free(pats);
                free(toks);
                jerry_native_params_free(np);
                agent_err(err, err_size, "out of memory for stop strings");
                return -1;
            }
            for (size_t i = 0; i < n_stops; ++i) {
                stop_arr[i] = jerry_native_stop(np, i);
            }
            stop_arr[n_stops] = NULL;
        }

        struct jerry_llm_gen_params gp;
        memset(&gp, 0, sizeof(gp));
        gp.prompt = prompt;
        gp.n_predict = ctx->n_predict;
        gp.add_special = true;
        gp.stops = stop_arr ? (const char * const *) stop_arr : NULL;
        gp.on_piece = agent_on_piece;
        gp.on_emotion = agent_on_emotion;
        gp.should_stop = agent_should_stop;
        gp.ud = ctx;
        const char * grammar = jerry_native_grammar(np);
        gp.grammar = (grammar && grammar[0]) ? grammar : NULL;
        gp.grammar_lazy = jerry_native_grammar_lazy(np);
        gp.trigger_patterns = pats;
        gp.n_trigger_patterns = n_pats;
        gp.trigger_tokens = toks;
        gp.n_trigger_tokens = n_toks;

        if (ctx->verbose) {
            fprintf(stderr,
                    "[agent] step %d: prompt=%zu bytes grammar=%zu bytes lazy=%d triggers=%zu/%zu stops=%zu generating...\n",
                    step + 1, strlen(prompt), grammar ? strlen(grammar) : (size_t) 0,
                    gp.grammar_lazy ? 1 : 0, n_pats, n_toks, n_stops);
        }
        /* W34: materialize the bounded hippocampus token store as the session
         * KV prefix under the currently attached adapters (CLS materialize step;
         * cached per register version + adapter generation). */
        /* Hippocampus prefix frozen within a window; rematerialize only at
         * the compaction boundary (or first step). */
        if (use_mem && ctx->cls_prefix_window != (int64_t) ctx->compactions) {
            ctx->cls_prefix_window = (int64_t) ctx->compactions;
            const int32_t * hids = NULL;
            size_t hn = 0;
            if (memory_hippocampus_tokens(ctx->mem, &hids, &hn) == 0) {
                const uint64_t hver = memory_neocortex_version(ctx->mem);
                if (jerry_llm_session_cls_prefix(ctx->llm, hids, (int32_t) hn, hver) != 0) {
                    fprintf(stderr,
                            "jerry3: cls prefix: materialize failed (hippo_tokens=%zu); "
                            "generating without prefix\n", hn);
                }
            }
        }
        struct jerry_llm_gen_result gres;
        const int grc = jerry_llm_session_generate(ctx->llm, &gp, &gres);
        free(pats);
        free(toks);
        free(stop_arr);
        if (grc != 0) {
            jerry_native_params_free(np);
            agent_err(err, err_size, "llm generation failed");
            return AGENT_TURN_ERROR;
        }
        if (gres.cancelled) {
            /* Esc = stop everything: the partial generation is dropped (no
             * assistant message, no tool calls executed) and the turn ends
             * with the agent idle; the loop continues with the next turn. */
            jerry_native_params_free(np);
            gen_buf_reset(ctx);
            *out_answer = j3_strdup("");
            if (!*out_answer) {
                agent_err(err, err_size, "out of memory");
                return AGENT_TURN_ERROR;
            }
            agent_err(err, err_size, "cancelled");
            return AGENT_TURN_CANCELLED;
        }
        const double tps = (gres.n_generated > 0 && gres.t_decode_ms > 0.0)
            ? (double) gres.n_generated * 1000.0 / gres.t_decode_ms : 0.0;
        if (ctx->verbose) {
            fprintf(stderr,
                    "[agent] step %d: prompt_tokens=%d generated=%d prefill_ms=%.1f decode_ms=%.1f tok_s=%.2f\n",
                    step + 1, (int) gres.n_prompt_tokens, (int) gres.n_generated,
                    gres.t_prefill_ms, gres.t_decode_ms, tps);
        }
        if (ctx->cbs.on_stats) {
            agent_stats_t stats;
            memset(&stats, 0, sizeof(stats));
            stats.prompt_tokens = gres.n_prompt_tokens;
            stats.generated = gres.n_generated;
            stats.tok_s = tps;
            stats.mem_tokens = ctx->mem_on ? step_mem_tokens : 0;
            stats.mem_cap = ctx->mem_on ? ctx->mem_cap : 0;
            stats.mem_needs_exact = ctx->mem_on && step_needs_exact;
            stats.escalate_excerpts = ctx->escalate_excerpts;
            ctx->cbs.on_stats(&stats, ctx->cbs.ud);
        }

        const char * raw = ctx->gen_buf.data ? ctx->gen_buf.data : "";
        if (ctx->verbose) {
            fprintf(stderr, "\n[agent] raw generation (%zu bytes):\n%s\n[agent] end raw generation\n",
                    strlen(raw), raw);
        }
        char * reasoning = NULL;
        char * content = NULL;
        jerry_tool_call_t * calls = NULL;
        size_t n_calls = 0;

        /* Authoritative native parse (common_chat_parse with the chat template's
         * generated PEG parser). Fallback to the legacy XML parser only if the
         * native parse rejects the output (safety net; logged when --verbose). */
        jerry_msg_t parsed;
        memset(&parsed, 0, sizeof(parsed));
        char perr[512];
        perr[0] = '\0';
        if (jerry_native_parse(np, raw, false, &parsed, perr, sizeof(perr)) == 0) {
            content = parsed.content;
            reasoning = parsed.reasoning;
            calls = parsed.tool_calls;
            n_calls = parsed.n_tool_calls;
            parsed.content = NULL;
            parsed.reasoning = NULL;
            parsed.tool_calls = NULL;
            parsed.n_tool_calls = 0;
            jerry_msg_free(&parsed);
        } else {
            if (ctx->verbose) {
                fprintf(stderr, "[agent] native parse failed (%s); using legacy toolparse fallback\n", perr);
            }
            jerry_msg_free(&parsed);
            if (jerry_toolparse_split(raw, &reasoning, &content, &calls, &n_calls,
                                      err, err_size) != 0) {
                jerry_native_params_free(np);
                free(reasoning);
                free(content);
                jerry_tool_calls_free(calls, n_calls);
                return -1;
            }
        }
        jerry_native_params_free(np);

        if (append_and_log(ctx, JERRY_ROLE_ASSISTANT, content ? content : "",
                           reasoning, NULL, calls, n_calls, err, err_size) != 0) {
            free(reasoning);
            free(content);
            jerry_tool_calls_free(calls, n_calls);
            return -1;
        }
        agent_mem_ingest(ctx, "assistant",
                         (content && content[0]) ? content
                                                : (reasoning ? reasoning : ""));
        if (ctx->cbs.on_assistant_message) {
            ctx->cbs.on_assistant_message(&ctx->messages.items[ctx->messages.count - 1],
                                          ctx->cbs.ud);
        }

        if (n_calls == 0) {
            *out_answer = j3_strdup(content ? content : "");
            free(reasoning);
            free(content);
            jerry_tool_calls_free(calls, n_calls);
            gen_buf_reset(ctx);
            if (!*out_answer) {
                agent_err(err, err_size, "out of memory");
                return -1;
            }
            return 0;
        }

        for (size_t i = 0; i < n_calls; ++i) {
            const jerry_tool_call_t * call = &calls[i];
            /* Esc = stop everything: do not start another tool once cancelled.
             * The assistant message above already declared every call, so the
             * remaining ones get a cancellation result (call/result pairs stay
             * matched in history for the template) and the turn ends here. */
            if (agent_cancel_requested(ctx)) {
                const char * msg = "ERROR: cancelled by user (Esc)";
                for (size_t j = i; j < n_calls; ++j) {
                    if (session_append_tool_result(ctx->log, calls[j].name,
                                                   msg, true) != 0) {
                        agent_err(err, err_size, "failed to append tool_result event");
                        free(reasoning);
                        free(content);
                        jerry_tool_calls_free(calls, n_calls);
                        return -1;
                    }
                    if (ctx->cbs.on_tool_result) {
                        ctx->cbs.on_tool_result(calls[j].name ? calls[j].name : "",
                                                msg, true, ctx->cbs.ud);
                    }
                    if (append_and_log(ctx, JERRY_ROLE_TOOL, msg, NULL,
                                       calls[j].name, NULL, 0, err, err_size) != 0) {
                        free(reasoning);
                        free(content);
                        jerry_tool_calls_free(calls, n_calls);
                        return -1;
                    }
                    agent_mem_ingest(ctx, "tool", msg);
                }
                free(reasoning);
                free(content);
                jerry_tool_calls_free(calls, n_calls);
                gen_buf_reset(ctx);
                *out_answer = j3_strdup("");
                if (!*out_answer) {
                    agent_err(err, err_size, "out of memory");
                    return -1;
                }
                agent_err(err, err_size, "cancelled");
                return AGENT_TURN_CANCELLED;
            }
            if (ctx->cbs.on_tool_call) {
                ctx->cbs.on_tool_call(call, ctx->cbs.ud);
            }
            if (session_append_tool_call(ctx->log, call) != 0) {
                agent_err(err, err_size, "failed to append tool_call event");
                free(reasoning);
                free(content);
                jerry_tool_calls_free(calls, n_calls);
                return -1;
            }
            bool is_error = false;
            char * result = jerry_tools_dispatch(ctx->tools, ctx->n_tools, call, &is_error);
            /* W29: remember successful `read` paths for the needs_exact exact re-read. */
            if (!is_error && call->name && strcmp(call->name, "read") == 0) {
                const char * read_path = jerry_tool_call_arg(call, "path");
                if (read_path && *read_path) {
                    agent_recent_read_push(ctx, read_path);
                }
            }
            if (session_append_tool_result(ctx->log, call->name, result ? result : "", is_error) != 0) {
                agent_err(err, err_size, "failed to append tool_result event");
                free(result);
                free(reasoning);
                free(content);
                jerry_tool_calls_free(calls, n_calls);
                return -1;
            }
            if (ctx->cbs.on_tool_result) {
                ctx->cbs.on_tool_result(call->name, result ? result : "", is_error, ctx->cbs.ud);
            }
            if (append_and_log(ctx, JERRY_ROLE_TOOL, result ? result : "", NULL,
                               call->name, NULL, 0, err, err_size) != 0) {
                free(result);
                free(reasoning);
                free(content);
                jerry_tool_calls_free(calls, n_calls);
                return -1;
            }
            agent_mem_ingest(ctx, "tool", result ? result : "");
            free(result);
        }

        free(reasoning);
        free(content);
        jerry_tool_calls_free(calls, n_calls);
        gen_buf_reset(ctx);

        if (ctx->max_steps > 0 && step + 1 >= ctx->max_steps) {
            agent_err(err, err_size, "maximum tool steps reached without a final answer");
            return -1;
        }
    }
    agent_err(err, err_size, "tool loop ended unexpectedly");
    return -1;
}

int agent_run_turn(agent_ctx_t * ctx, const char * user_text,
                   char ** out_answer, char * err, size_t err_size) {
    if (out_answer) *out_answer = NULL;
    if (err && err_size) err[0] = '\0';
    if (!ctx || !user_text || !out_answer) {
        agent_err(err, err_size, "invalid agent turn arguments");
        return -1;
    }
    /* W21: persist the bounded register after every completed turn, including
     * error/step-exhaustion paths, so crash/reload keeps memory state. */
    const int rc = agent_run_turn_impl(ctx, user_text, out_answer, err, err_size);
    agent_mem_persist(ctx);
    return rc;
}

int agent_run_turn_deferred_persist(agent_ctx_t * ctx, const char * user_text,
                                    char ** out_answer, char * err, size_t err_size) {
    if (out_answer) *out_answer = NULL;
    if (err && err_size) err[0] = '\0';
    if (!ctx || !user_text || !out_answer) {
        agent_err(err, err_size, "invalid agent turn arguments");
        return -1;
    }
    return agent_run_turn_impl(ctx, user_text, out_answer, err, err_size);
}

void agent_persist_memory(agent_ctx_t * ctx) {
    agent_mem_persist(ctx);
}
