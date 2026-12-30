/* SPDX-License-Identifier: LicenseRef-MITNC-1.0
 *
 * C11/AArch64-NEON port and Android work for Jerry-3 (Dahl404,
 * github.com/Dahl404), derived from the Hybrid CLS-v2 reference design
 * (github.com/Symbolia-Assurance/hybrid-cls-v2). MITNC-1.0 applies.
 *
 * Unified Hybrid CLS-v2 Engine in bare-metal C11.
 * Wires Stages 1-4 together with HMAC-SHA256 per-repo isolation,
 * CLSV2REG binary serialization, O(|diff|) update_diff, and once-per-session
 * materialize_session / query.
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 199309L
#endif
#include "clsv2.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const uint8_t REG_MAGIC[8] = {'C', 'L', 'S', 'V', '2', 'R', 'E', 'G'};
static const uint32_t REG_VERSION = 1u;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static char *dup_str(const char *s) {
    if (!s) s = "";
    size_t n = strlen(s);
    char *out = (char *)malloc(n + 1u);
    if (out) memcpy(out, s, n + 1u);
    return out;
}

clsv2_config_t clsv2_config_default(void) {
    clsv2_config_t c;
    memset(&c, 0, sizeof(c));
    c.budget_bytes = CLSV2_DEFAULT_BUDGET_BYTES;
    c.hippocampus_max_fraction = 0.10f;
    c.tau_noise_bpb = 5.5f;
    c.bloom_bytes = 128u;
    c.bloom_saturation_threshold = 0.50f;
    c.bloom_num_hashes = 4u;
    c.ttt_steps = 1u;
    c.window_span_bytes = 24u;
    c.session_cache_kv = true;
    c.kv_quant_bits = 4u;
    c.salience_mode = CLSV2_SALIENCE_HYBRID;

    c.chunk_size = 256u;
    c.chunk_overlap = 32u;
    c.beta_entropy = 0.5f;
    c.noise_temp = 0.35f;
    c.flank_inner = 16u;
    c.flank_outer = 64u;

    c.ttt_lr = 3e-3f;
    c.ttt_weight_decay = 1e-2f;
    c.ttt_grad_clip = 1.0f;
    c.lora_alpha = 1.0f;
    c.max_lora_rank = 32u;
    c.trust_region_max_norm = 0.15f;
    c.ttt_ref_chunks = 4.0f;
    c.ttt_hab_skip_nll = 0.35f;
    c.ttt_hab_tok_nll = 0.55f;
    c.ttt_hab_min_novelty = 0.08f;
    c.use_hypernet_init = true;
    c.retention_decay = 0.96f;

    c.tail_fraction = 0.20f;
    c.max_hippocampus_tokens = 4096u; /* Jerry fact memory; see memory.c */
    c.max_episodic_spans = 48u;
    c.min_evict_excess_bits = 18.0f;
    c.excess_bits_spill_threshold = 48.0f;
    c.noise_dominant_threshold = 0.80f;

    const char *def_key = CLSV2_DEFAULT_HMAC_KEY;
    size_t klen = strlen(def_key);
    if (klen > sizeof(c.isolation_hmac_key)) klen = sizeof(c.isolation_hmac_key);
    memcpy(c.isolation_hmac_key, def_key, klen);
    c.isolation_hmac_key_len = (uint32_t)klen;
    c.seed = 2026ULL;
    return c;
}

uint64_t clsv2_config_spill_boundary_bytes(const clsv2_config_t *cfg) {
    return cfg ? ((uint64_t)cfg->bloom_bytes + 16u) : 0u;
}

uint64_t clsv2_config_hippocampus_budget_bytes(const clsv2_config_t *cfg) {
    return cfg ? (uint64_t)((double)cfg->budget_bytes * (double)cfg->hippocampus_max_fraction) : 0u;
}

uint64_t clsv2_config_neocortex_budget_bytes(const clsv2_config_t *cfg) {
    if (!cfg) return 0u;
    uint64_t hb = clsv2_config_hippocampus_budget_bytes(cfg);
    return (cfg->budget_bytes > hb) ? (cfg->budget_bytes - hb) : 0u;
}

clsv2_status_t clsv2_config_validate(const clsv2_config_t *cfg) {
    if (!cfg) return CLSV2_ERR_INVALID_ARG;
    if (cfg->budget_bytes < 1024u) return CLSV2_ERR_INVALID_ARG;
    if (!(cfg->hippocampus_max_fraction > 0.0f && cfg->hippocampus_max_fraction <= 0.10f)) {
        return CLSV2_ERR_INVALID_ARG;
    }
    if (cfg->bloom_bytes < 64u) return CLSV2_ERR_INVALID_ARG;
    if (cfg->bloom_num_hashes < 2u || cfg->bloom_num_hashes > 8u) return CLSV2_ERR_INVALID_ARG;
    if (!(cfg->bloom_saturation_threshold >= 0.05f && cfg->bloom_saturation_threshold <= 0.90f)) {
        return CLSV2_ERR_INVALID_ARG;
    }
    if (cfg->kv_quant_bits != 4u && cfg->kv_quant_bits != 8u) return CLSV2_ERR_INVALID_ARG;
    if (cfg->flank_inner == 0u || cfg->flank_outer == 0u) return CLSV2_ERR_INVALID_ARG;
    if (cfg->window_span_bytes < 4u) return CLSV2_ERR_INVALID_ARG;
    if (clsv2_config_hippocampus_budget_bytes(cfg) < clsv2_config_spill_boundary_bytes(cfg)) {
        return CLSV2_ERR_INVALID_ARG;
    }
    return CLSV2_OK;
}

static clsv2_status_t compute_isolation_tag(const clsv2_register_t *reg,
                                            const uint8_t *hmac_key, size_t key_len,
                                            uint8_t out_tag[32]) {
    size_t neo_len = 0, hip_len = 0;
    clsv2_neocortex_serialize(&reg->neocortex, NULL, 0, &neo_len);
    clsv2_hippocampus_serialize(&reg->hippocampus, NULL, 0, &hip_len);

    size_t total = 8u + 32u + 8u + neo_len + hip_len;
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) return CLSV2_ERR_NOMEM;

    uint8_t *p = buf;
    memcpy(p, REG_MAGIC, 8); p += 8;
    memcpy(p, reg->repo_id_hash, 32); p += 32;
    uint32_t nl = (uint32_t)neo_len, hl = (uint32_t)hip_len;
    memcpy(p, &nl, 4); p += 4;
    memcpy(p, &hl, 4); p += 4;

    size_t w = 0;
    clsv2_status_t st = clsv2_neocortex_serialize(&reg->neocortex, p, neo_len, &w);
    if (st != CLSV2_OK) { free(buf); return st; }
    p += neo_len;
    st = clsv2_hippocampus_serialize(&reg->hippocampus, p, hip_len, &w);
    if (st != CLSV2_OK) { free(buf); return st; }

    clsv2_hmac_sha256(hmac_key, key_len, buf, total, out_tag);
    free(buf);
    return CLSV2_OK;
}

static bool ct_eq32(const uint8_t a[32], const uint8_t b[32]) {
    uint8_t diff = 0;
    for (int i = 0; i < 32; ++i) diff |= (uint8_t)(a[i] ^ b[i]);
    return diff == 0;
}

/* Decide whether chunked Online-TTT runs for the non-overlapping chunk [cs, ce) and,
 * if so, its habituation novelty scale. Mirrors neocortex.py prefill():
 *   - noise chunks (mean empirical bpb >= tau) skip TTT and do NOT advance the index
 *   - a repeated chunk (shingle novelty < hab_min_novelty, after the first) is habituated
 *     (skipped, counted in chunks_habituated) and advances the index
 *   - otherwise TTT runs with novelty_scale = max(first ? 0.15 : min_nov, novelty) */
static bool clsv2_engine_ttt_chunk_gate(const int32_t *tokens,
                                        size_t cs, size_t ce,
                                        clsv2_shingle_set_t *seen,
                                        size_t *active_chunk_idx,
                                        uint32_t *chunks_hab,
                                        float min_nov,
                                        float *out_novelty_scale) {
    if (ce <= cs + 1u) return false;
    float novelty = clsv2_chunk_shingle_novelty(tokens + cs, ce - cs, seen, 8u, 4u);
    bool run = true;
    if (*active_chunk_idx > 0 && novelty < min_nov) {
        ++(*chunks_hab);
        run = false;
    } else {
        float floor_nov = (*active_chunk_idx == 0) ? 0.15f : min_nov;
        *out_novelty_scale = (novelty > floor_nov) ? novelty : floor_nov;
    }
    ++(*active_chunk_idx);
    return run;
}

/* A36: reference router.py:1124-1129 — with L > 1, copy index 1 into index 0 for all
 * eight per-token step arrays before anything downstream (ambient, excess, calibration). */
static void engine_first_token_fix(clsv2_salience_signals_t *sig, size_t len) {
    if (!sig || len <= 1u) return;
    sig->surprisal_bits[0]  = sig->surprisal_bits[1];
    sig->entropy_bits[0]    = sig->entropy_bits[1];
    sig->top2_mass[0]       = sig->top2_mass[1];
    sig->topk_mass[0]       = sig->topk_mass[1];
    sig->bimodal_fork[0]    = sig->bimodal_fork[1];
    sig->oligomodal_fork[0] = sig->oligomodal_fork[1];
    sig->fork_score[0]      = sig->fork_score[1];
    sig->violation_ratio[0] = sig->violation_ratio[1];
}

/* A27/A32: pooled hidden-state accumulator over Stage-1 route windows. */
typedef struct engine_hidden_acc {
    double *sum;
    double  wsum;
    size_t  d_model;
} engine_hidden_acc_t;

static void engine_hidden_window(const clsv2_backend_t *backend, const int32_t *tokens,
                                 const clsv2_route_chunk_iter_t *win,
                                 engine_hidden_acc_t *acc) {
    if (!backend || !backend->eval_hidden_mean || backend->d_model == 0 || !acc) return;
    if (!acc->sum) {
        acc->d_model = backend->d_model;
        acc->sum = (double *)calloc(acc->d_model, sizeof(double));
        if (!acc->sum) return;
    }
    if (backend->d_model != acc->d_model || win->pos < win->c_start) return;
    size_t clen = win->c_end - win->c_start;
    size_t local_start = win->pos - win->c_start;
    if (local_start >= clen) return;
    size_t w_c = clen - local_start;
    float *tmp = (float *)calloc(acc->d_model, sizeof(float));
    if (!tmp) return;
    int rc = backend->eval_hidden_mean(backend->user_ctx, tokens + win->c_start, clen,
                                       local_start, tmp, acc->d_model);
    if (rc == 0) {
        for (size_t i = 0; i < acc->d_model; ++i)
            acc->sum[i] += (double)tmp[i] * (double)w_c;
        acc->wsum += (double)w_c;
    }
    free(tmp);
}

static void engine_hidden_finalize(engine_hidden_acc_t *acc, clsv2_salience_signals_t *sig) {
    if (!acc || !acc->sum || acc->wsum <= 0.0 || !sig) return;
    float *out = (float *)calloc(acc->d_model, sizeof(float));
    if (!out) return;
    for (size_t i = 0; i < acc->d_model; ++i) out[i] = (float)(acc->sum[i] / acc->wsum);
    free(sig->h_summary);
    sig->h_summary = out;
    sig->h_summary_len = acc->d_model;
}

/* A32: initialise LoRA adapters with the reference hypernet prior (Gaussian A;
 * B = normalize(h_summary)*1e-3 when a hidden summary of target d_out is available). */
static clsv2_status_t engine_init_adapters(const clsv2_config_t *cfg,
                                           const clsv2_neocortex_plan_t *plan,
                                           const float *h_summary, size_t h_len,
                                           clsv2_lora_adapter_t **out_adapters) {
    *out_adapters = NULL;
    if (plan->rank == 0 || plan->num_targets == 0) return CLSV2_OK;
    clsv2_lora_adapter_t *ad = (clsv2_lora_adapter_t *)calloc(plan->num_targets, sizeof(*ad));
    if (!ad) return CLSV2_ERR_NOMEM;
    for (size_t i = 0; i < plan->num_targets; ++i) {
        const float *h = (cfg->use_hypernet_init && h_summary &&
                          h_len == (size_t)plan->targets[i].d_out) ? h_summary : NULL;
        size_t hl = h ? h_len : 0u;
        uint64_t seed_i = cfg->seed + (uint64_t)i * 0x9E3779B97F4A7C15ULL;
        clsv2_status_t st = clsv2_lora_init_hypernet(&ad[i], plan->targets[i].d_in,
                                                     plan->targets[i].d_out, plan->rank,
                                                     1e-3f, h, hl, seed_i);
        if (st != CLSV2_OK) {
            for (size_t j = 0; j < i; ++j) clsv2_lora_free(&ad[j]);
            free(ad);
            return st;
        }
    }
    *out_adapters = ad;
    return CLSV2_OK;
}

/* A22: final pre-pack trust-region clamp at 0.97 * max_norm (reference
 * neocortex.py:863-867), covering update_diff and INT8 round-trip headroom. */
static void engine_final_prepack_clamp(clsv2_lora_adapter_t *adapters,
                                       const clsv2_neocortex_plan_t *plan,
                                       float scale, float max_norm,
                                       uint32_t *tr_clamps, float *peak_fro) {
    if (!adapters || !plan || plan->rank == 0) return;
    float prepack_cap = (max_norm > 0.0f) ? (max_norm * 0.97f) : 0.0f;
    float mx = 0.0f;
    for (size_t i = 0; i < plan->num_targets; ++i) {
        float nf = 0.0f;
        if (clsv2_lora_clamp_trust_region(adapters[i].A, adapters[i].B, plan->rank,
                                          plan->targets[i].d_in, plan->targets[i].d_out,
                                          scale, prepack_cap, &nf)) {
            if (tr_clamps) ++(*tr_clamps);
        }
        if (nf > mx) mx = nf;
    }
    if (peak_fro) *peak_fro = mx;
}

void clsv2_prefill_diag_free(clsv2_prefill_diag_t *diag) {
    if (!diag) return;
    clsv2_salience_signals_free(&diag->sig);
    free(diag->spans);
    free(diag->neo_gate);
    memset(diag, 0, sizeof(*diag));
}

clsv2_status_t clsv2_prefill_ex(const clsv2_config_t *cfg,
                                const clsv2_salience_config_t *scfg,
                                const clsv2_backend_t *backend,
                                const int32_t *tokens, size_t len,
                                const char *repo_id,
                                const clsv2_prefill_opts_t *opts,
                                clsv2_prefill_diag_t *diag_opt,
                                clsv2_register_t *out_reg) {
    if (!cfg || !backend || !out_reg) return CLSV2_ERR_INVALID_ARG;
    if (diag_opt) memset(diag_opt, 0, sizeof(*diag_opt));
    clsv2_status_t st = clsv2_config_validate(cfg);
    if (st != CLSV2_OK) return st;
    memset(out_reg, 0, sizeof(*out_reg));
    out_reg->config = *cfg;
    out_reg->repo_id = dup_str(repo_id);

    const uint8_t *source_bytes = (opts && opts->source_bytes && opts->source_len > 0)
                                      ? opts->source_bytes : NULL;
    size_t source_len = source_bytes ? opts->source_len : 0u;
    const int32_t *offset_starts = opts ? opts->offset_starts : NULL;
    const int32_t *offset_ends = opts ? opts->offset_ends : NULL;
    /* A6: offset_index is only valid when both arrays are supplied (reference
     * _build_offset_index returns None unless a complete pair is given). */
    const bool have_offsets = (offset_starts != NULL && offset_ends != NULL && len > 0);
    if (!have_offsets) { offset_starts = NULL; offset_ends = NULL; }

    double t0 = now_ms();
    clsv2_salience_config_t dscfg = scfg ? *scfg : clsv2_salience_config_default();
    dscfg.noise_temp = cfg->noise_temp;   /* reference: CLSV2Config.noise_temp governs neo_gate */
    dscfg.flank_inner = cfg->flank_inner; /* A17: reference passes cfg.flank_inner/outer to router */
    dscfg.flank_outer = cfg->flank_outer;
    dscfg.window_span_bytes = cfg->window_span_bytes; /* A18 window_excess span */
    dscfg.min_evict_excess_bits = cfg->min_evict_excess_bits; /* A18 window peak threshold */

    /* Stage 1 + Stage 2: Compute empirical byte-rate bpb first (O(L)),
     * plan Neocortex budget, and run fused single-pass eval+TTT if supported. */
    clsv2_salience_signals_t sig;
    memset(&sig, 0, sizeof(sig));
    float *emp_bpb = NULL;
    float *local_spike = NULL;
    uint8_t *inferred_bytes = NULL;
    uint8_t *struct_tok = NULL;
    float bytes_per_tok = 1.0f;
    size_t n_active_chunks_diag = 0;
    clsv2_candidate_span_t *spans = NULL;
    size_t n_spans = 0;
    double noise_ratio = 0.0;

    clsv2_neocortex_plan_t plan;
    st = clsv2_plan_neocortex_budget(
        backend->targets, backend->num_targets,
        clsv2_config_neocortex_budget_bytes(cfg),
        cfg->max_lora_rank, &plan);
    if (st != CLSV2_OK) goto fail;

    uint32_t chunks_total = 0, chunks_active = 0, chunks_hab = 0, tr_clamps = 0;
    float peak_fro = 0.0f;
    bool neo_is_zero = true;

    clsv2_lora_adapter_t *adapters = NULL;
    engine_hidden_acc_t hacc;
    memset(&hacc, 0, sizeof(hacc));

    if (len > 0 && tokens) {
        st = clsv2_salience_signals_alloc(&sig, len);
        if (st != CLSV2_OK) {
            if (adapters) { for (size_t i = 0; i < plan.num_targets; ++i) clsv2_lora_free(&adapters[i]); free(adapters); }
            clsv2_neocortex_plan_free(&plan);
            goto fail;
        }
        /* A3/A21/A19 source bytes: reference router.route() uses the supplied source text
         * bytes, or (no source_text) bytes(tok_list) when the max token id < 256 ("byte
         * vocab"); inferred_text is then the UTF-8 decode if >= 85% printable ASCII. */
        const uint8_t *emp_source = source_bytes;
        size_t emp_source_len = source_len;
        const char *text_bytes_ptr = (source_bytes && source_len > 0)
                                         ? (const char *)source_bytes : NULL;
        size_t text_byte_len = source_len;
        if (!source_bytes) {
            int32_t max_tok = 0;
            for (size_t i = 0; i < len; ++i) if (tokens[i] > max_tok) max_tok = tokens[i];
            if (max_tok < 256) {
                inferred_bytes = (uint8_t *)malloc(len);
                if (!inferred_bytes) {
                    if (adapters) { for (size_t i = 0; i < plan.num_targets; ++i) clsv2_lora_free(&adapters[i]); free(adapters); }
                    clsv2_neocortex_plan_free(&plan);
                    st = CLSV2_ERR_NOMEM;
                    goto fail;
                }
                for (size_t i = 0; i < len; ++i)
                    inferred_bytes[i] = (uint8_t)((uint32_t)tokens[i] & 0xFFu);
                emp_source = inferred_bytes;
                emp_source_len = len;
                size_t nscan = (len < 4096u) ? len : 4096u;
                size_t printable = 0;
                for (size_t i = 0; i < nscan; ++i) {
                    uint8_t b = inferred_bytes[i];
                    if ((b >= 32u && b <= 126u) || b == 9u || b == 10u || b == 13u) ++printable;
                }
                if (nscan > 0 && ((double)printable / (double)nscan) >= 0.85) {
                    text_bytes_ptr = (const char *)inferred_bytes;
                    text_byte_len = len;
                }
            }
        }
        if (emp_source && emp_source_len > 0) {
            double b = (double)emp_source_len / (double)len;
            bytes_per_tok = (b > 1.0) ? (float)b : 1.0f;
        }
        emp_bpb = (float *)malloc(len * sizeof(float));
        if (emp_bpb) {
            if (clsv2_compute_empirical_bpb(emp_source, emp_source_len, tokens, len,
                                            512u, emp_bpb) != CLSV2_OK) {
                free(emp_bpb); free(local_spike);
                emp_bpb = NULL;
            }
        }
        /* A15/A21: per-token local_spike (4.2 on UUID/hex literal spans; needs source bytes) */
        if (emp_source && emp_source_len > 0) {
            local_spike = (float *)calloc(len, sizeof(float));
            if (local_spike) {
                clsv2_compute_local_spike(emp_source, emp_source_len, len,
                                          offset_starts, offset_ends, local_spike);
            }
        }
        /* A19: structural sustained-noise mask (minified JS / lockfile hash floods), skipped
         * in pure-intrinsic mode like the reference `if inferred_text and use_plugins`. */
        if (text_bytes_ptr && text_byte_len > 0 &&
            cfg->salience_mode != CLSV2_SALIENCE_INTRINSIC) {
            size_t ncp = clsv2_utf8_cp_len(text_bytes_ptr, text_byte_len);
            if (ncp > 0) {
                uint8_t *cm = (uint8_t *)malloc(ncp);
                if (cm) {
                    size_t got = clsv2_structural_noise_char_mask(text_bytes_ptr, text_byte_len,
                                                                  cm, ncp);
                    if (got > 0 && got <= ncp) {
                        struct_tok = (uint8_t *)calloc(len, sizeof(uint8_t));
                        if (struct_tok) {
                            clsv2_structural_noise_token_mask(cm, got, len,
                                                              offset_starts, offset_ends,
                                                              struct_tok);
                        }
                    }
                    free(cm);
                }
            }
        }

        const bool use_fused = (backend->eval_and_ttt_chunk != NULL);
        const size_t csz = clsv2_route_chunk_size(cfg->chunk_size);
        /* The reference performs two independent passes over the token stream:
         *   router.route()        — overlapping windows, fresh KV, base model (no adapters)
         *   neocortex.prefill()   — non-overlapping chunks, adapters applied, TTT
         * The engine mirrors that exactly: Pass 1 is eval-only on base weights, Pass 2 is
         * chunked Online-TTT. The fused callback still runs both halves, one call each —
         * it is never asked to do both in one forward, because that would evaluate
         * salience on an adapted model and drift from the reference. */

        if (use_fused) {
            const size_t n_chunks = (len + csz - 1u) / csz;
            chunks_total = (uint32_t)n_chunks;

            float scale = clsv2_lora_scale(cfg->lora_alpha, plan.rank);
            float min_nov = (cfg->ttt_hab_min_novelty > 0.0f) ? cfg->ttt_hab_min_novelty : 0.08f;
            float eff_lr = cfg->ttt_lr;

            clsv2_salience_step_t *steps = (clsv2_salience_step_t *)calloc(csz, sizeof(*steps));
            if (!steps) {
                free(emp_bpb); free(local_spike); free(struct_tok); free(inferred_bytes);
                if (adapters) { for (size_t i = 0; i < plan.num_targets; ++i) clsv2_lora_free(&adapters[i]); free(adapters); }
                clsv2_neocortex_plan_free(&plan);
                st = CLSV2_ERR_NOMEM;
                goto fail;
            }

            clsv2_shingle_set_t seen;
            clsv2_shingle_set_init(&seen, 4096u);
            size_t active_chunk_idx = 0;

            /* Pass 1 — Stage-1 salience over the reference overlapping windows, on the
             * base model (adapters == NULL, do_ttt == false), exactly like router.route(). */
            clsv2_route_chunk_iter_t win;
            clsv2_route_chunk_iter_init(&win, cfg->chunk_size, cfg->chunk_overlap, len);
            while (clsv2_route_chunk_iter_next(&win)) {
                size_t cs = win.c_start;
                size_t ce = win.c_end;
                size_t clen = ce - cs;
                if (clen <= 1u) continue;
                int32_t next_tok = (ce < len) ? tokens[ce] : tokens[ce - 1u];

                bool hab_skip_unused = false;
                float loss_unused = 0.0f;
                int rc = backend->eval_and_ttt_chunk(
                    backend->user_ctx, tokens + cs, clen, next_tok,
                    &dscfg, steps, false, NULL, 0u,
                    eff_lr, 1.0f, scale,
                    cfg->ttt_weight_decay, cfg->ttt_grad_clip,
                    cfg->ttt_hab_skip_nll, cfg->ttt_hab_tok_nll,
                    &hab_skip_unused, &loss_unused,
                    NULL);   /* A4: Pass 1 is salience-only, no w_chunk gate */
                if (rc != 0) {
                    free(steps);
                    clsv2_shingle_set_free(&seen);
                    free(emp_bpb); free(local_spike); free(struct_tok); free(inferred_bytes);
                    if (adapters) { for (size_t i = 0; i < plan.num_targets; ++i) clsv2_lora_free(&adapters[i]); free(adapters); }
                    clsv2_neocortex_plan_free(&plan);
                    st = CLSV2_ERR_BACKEND;
                    goto fail;
                }

                clsv2_salience_scatter_window(&sig, len, &win, steps);
                engine_hidden_window(backend, tokens, &win, &hacc);
            }

            /* A36 + finalize BEFORE Pass 2, mirroring the reference order: router.route()
             * (eval + ambient/noise/neo_gate) completes before neocortex.prefill() runs TTT. */
            engine_first_token_fix(&sig, len);
            st = clsv2_finalize_salience_signals_ex(&sig, backend->vocab_size, &dscfg,
                                                    cfg->tau_noise_bpb, bytes_per_tok, emp_bpb,
                                                    struct_tok, local_spike);
            if (st != CLSV2_OK) {
                free(steps);
                clsv2_shingle_set_free(&seen);
                free(emp_bpb); free(local_spike); free(struct_tok); free(inferred_bytes);
                if (adapters) { for (size_t i = 0; i < plan.num_targets; ++i) clsv2_lora_free(&adapters[i]); free(adapters); }
                clsv2_neocortex_plan_free(&plan);
                goto fail;
            }
            /* A27/A32: finalize the pooled hidden summary and build the hypernet adapters. */
            engine_hidden_finalize(&hacc, &sig);
            free(hacc.sum); hacc.sum = NULL;
            st = engine_init_adapters(cfg, &plan, sig.h_summary, sig.h_summary_len, &adapters);
            if (st != CLSV2_OK) {
                free(steps);
                clsv2_shingle_set_free(&seen);
                free(emp_bpb); free(local_spike); free(struct_tok); free(inferred_bytes);
                clsv2_neocortex_plan_free(&plan);
                goto fail;
            }

            /* A4: n_active_chunks from the neo_gate slice [pos+1, c_end) (neocortex.py:730-735) */
            size_t n_active_chunks = 0;
            for (size_t c = 0; c < n_chunks; ++c) {
                size_t cs = c * csz;
                size_t ce = cs + csz;
                if (ce > len) ce = len;
                if (ce - cs <= 1u) break;
                if (sig.neo_gate) {
                    double gsum = 0.0;
                    for (size_t j = cs + 1u; j < ce; ++j) gsum += (double)sig.neo_gate[j];
                    double gmean = gsum / (double)(ce - cs - 1u);
                    if (gmean >= 0.05 && gsum >= 1e-3) ++n_active_chunks;
                } else {
                    ++n_active_chunks;
                }
            }
            n_active_chunks_diag = n_active_chunks;
            {
                float ref_chunks = (cfg->ttt_ref_chunks > 0.0f) ? cfg->ttt_ref_chunks : 4.0f;
                float lr_mult = (n_active_chunks > 0) ? (ref_chunks / (float)n_active_chunks) : 1.0f;
                if (lr_mult > 1.0f) lr_mult = 1.0f;
                eff_lr = cfg->ttt_lr * lr_mult;
            }

            /* Pass 2 — chunked Online-TTT on the non-overlapping grid
             * (neocortex.py prefill(): chunk = [pos, pos+chunk_size)). Its salience steps
             * are discarded because Pass 1 already covered every token. */
            if (adapters != NULL && cfg->ttt_steps > 0) {
                for (size_t c = 0; c < n_chunks; ++c) {
                    size_t cs = c * csz;
                    size_t ce = cs + csz;
                    if (ce > len) ce = len;
                    size_t clen = ce - cs;
                    if (clen <= 1u) break;
                    if (sig.neo_gate) {
                        double gsum = 0.0;
                        for (size_t j = cs + 1u; j < ce; ++j) gsum += (double)sig.neo_gate[j];
                        double gmean = gsum / (double)(clen - 1u);
                        if (!(gmean >= 0.05 && gsum >= 1e-3)) continue;   /* Regime-3 chunk: skip TTT */
                    }
                    float novelty_scale = 1.0f;
                    bool do_ttt = clsv2_engine_ttt_chunk_gate(tokens, cs, ce,
                                                              &seen, &active_chunk_idx,
                                                              &chunks_hab, min_nov, &novelty_scale);
                    int32_t next_tok = (ce < len) ? tokens[ce] : tokens[ce - 1u];
                    bool hab_skip = false;
                    float loss = 0.0f;
                    int rc = backend->eval_and_ttt_chunk(
                        backend->user_ctx, tokens + cs, clen, next_tok,
                        &dscfg, steps, do_ttt, adapters, plan.num_targets,
                        eff_lr, novelty_scale, scale,
                        cfg->ttt_weight_decay, cfg->ttt_grad_clip,
                        cfg->ttt_hab_skip_nll, cfg->ttt_hab_tok_nll,
                        &hab_skip, &loss,
                        /* A4: reference w_chunk = neo_gate[cs+1 : ce] */
                        sig.neo_gate ? sig.neo_gate + cs + 1u : NULL);
                    if (rc != 0) {
                        free(steps);
                        clsv2_shingle_set_free(&seen);
                        free(emp_bpb); free(local_spike); free(struct_tok); free(inferred_bytes);
                        if (adapters) { for (size_t i = 0; i < plan.num_targets; ++i) clsv2_lora_free(&adapters[i]); free(adapters); }
                        clsv2_neocortex_plan_free(&plan);
                        st = CLSV2_ERR_BACKEND;
                        goto fail;
                    }
                    if (do_ttt) {
                        if (hab_skip) {
                            ++chunks_hab;
                        } else {
                            neo_is_zero = false;
                            ++chunks_active;
                            for (size_t i = 0; i < plan.num_targets; ++i) {
                                float nf = 0.0f;
                                if (clsv2_lora_clamp_trust_region(adapters[i].A, adapters[i].B,
                                                                  plan.rank, plan.targets[i].d_in,
                                                                  plan.targets[i].d_out, scale,
                                                                  cfg->trust_region_max_norm, &nf)) {
                                    ++tr_clamps;
                                }
                                if (nf > peak_fro) peak_fro = nf;
                            }
                        }
                    }
                }
            }

            /* A22: final pre-pack trust-region clamp at 0.97*max_norm */
            if (adapters)
                engine_final_prepack_clamp(adapters, &plan, scale, cfg->trust_region_max_norm,
                                           &tr_clamps, &peak_fro);
            free(steps);
            clsv2_shingle_set_free(&seen);
        } else {
            /* Unfused fallback: windowed eval_salience (reference geometry) then ttt_step
             * on the non-overlapping grid. */
            if (backend->eval_salience) {
                clsv2_salience_step_t *steps = (clsv2_salience_step_t *)calloc(csz, sizeof(*steps));
                if (!steps) {
                    free(emp_bpb); free(local_spike); free(struct_tok); free(inferred_bytes);
                    if (adapters) { for (size_t i = 0; i < plan.num_targets; ++i) clsv2_lora_free(&adapters[i]); free(adapters); }
                    clsv2_neocortex_plan_free(&plan);
                    st = CLSV2_ERR_NOMEM;
                    goto fail;
                }
                clsv2_route_chunk_iter_t win;
                clsv2_route_chunk_iter_init(&win, cfg->chunk_size, cfg->chunk_overlap, len);
                while (clsv2_route_chunk_iter_next(&win)) {
                    size_t clen = win.c_end - win.c_start;
                    if (clen <= 1u) continue;
                    int rc = backend->eval_salience(backend->user_ctx, tokens + win.c_start,
                                                    clen, &dscfg, steps);
                    if (rc != 0) {
                        free(steps);
                        free(emp_bpb); free(local_spike); free(struct_tok); free(inferred_bytes);
                        if (adapters) { for (size_t i = 0; i < plan.num_targets; ++i) clsv2_lora_free(&adapters[i]); free(adapters); }
                        clsv2_neocortex_plan_free(&plan);
                        st = CLSV2_ERR_BACKEND;
                        goto fail;
                    }
                    clsv2_salience_scatter_window(&sig, len, &win, steps);
                    engine_hidden_window(backend, tokens, &win, &hacc);
                }
                free(steps);
                engine_first_token_fix(&sig, len);
                st = clsv2_finalize_salience_signals_ex(&sig, backend->vocab_size, &dscfg,
                                                        cfg->tau_noise_bpb, bytes_per_tok, emp_bpb,
                                                        struct_tok, local_spike);
                if (st != CLSV2_OK) {
                    free(emp_bpb); free(local_spike); free(struct_tok); free(inferred_bytes);
                    if (adapters) { for (size_t i = 0; i < plan.num_targets; ++i) clsv2_lora_free(&adapters[i]); free(adapters); }
                    clsv2_neocortex_plan_free(&plan);
                    goto fail;
                }
            }

            engine_hidden_finalize(&hacc, &sig);
            free(hacc.sum); hacc.sum = NULL;
            st = engine_init_adapters(cfg, &plan, sig.h_summary, sig.h_summary_len, &adapters);
            if (st != CLSV2_OK) {
                free(emp_bpb); free(local_spike); free(struct_tok); free(inferred_bytes);
                clsv2_neocortex_plan_free(&plan);
                goto fail;
            }

            if (adapters && backend->ttt_step && cfg->ttt_steps > 0) {
                size_t n_chunks = (len + csz - 1u) / csz;
                chunks_total = (uint32_t)n_chunks;
                size_t n_active_chunks = 0;
                for (size_t c = 0; c < n_chunks; ++c) {
                    size_t cs = c * csz;
                    size_t ce = cs + csz;
                    if (ce > len) ce = len;
                    if (ce - cs <= 1u) break;
                    if (sig.neo_gate) {
                        double gsum = 0.0;
                        for (size_t j = cs + 1u; j < ce; ++j) gsum += (double)sig.neo_gate[j];
                        double gmean = gsum / (double)(ce - cs - 1u);
                        if (gmean >= 0.05 && gsum >= 1e-3) ++n_active_chunks;
                    } else {
                        ++n_active_chunks;
                    }
                }
                n_active_chunks_diag = n_active_chunks;
                float ref_chunks = (cfg->ttt_ref_chunks > 0.0f) ? cfg->ttt_ref_chunks : 4.0f;
                float lr_mult = (n_active_chunks > 0) ? (ref_chunks / (float)n_active_chunks) : 1.0f;
                if (lr_mult > 1.0f) lr_mult = 1.0f;
                float scale = clsv2_lora_scale(cfg->lora_alpha, plan.rank);
                float min_nov = (cfg->ttt_hab_min_novelty > 0.0f) ? cfg->ttt_hab_min_novelty : 0.08f;

                clsv2_shingle_set_t seen;
                clsv2_shingle_set_init(&seen, 4096u);
                size_t active_chunk_idx = 0;

                for (size_t c = 0; c < n_chunks; ++c) {
                    size_t cs = c * csz;
                    size_t ce = cs + csz;
                    if (ce > len) ce = len;
                    if (ce - cs <= 1u) break;
                    if (sig.neo_gate) {
                        double gsum = 0.0;
                        for (size_t j = cs + 1u; j < ce; ++j) gsum += (double)sig.neo_gate[j];
                        double gmean = gsum / (double)(ce - cs - 1u);
                        if (!(gmean >= 0.05 && gsum >= 1e-3)) continue;
                    }

                    float novelty = clsv2_chunk_shingle_novelty(tokens + cs, ce - cs, &seen, 8u, 4u);
                    if (active_chunk_idx > 0 && novelty < min_nov) { ++chunks_hab; ++active_chunk_idx; continue; }
                    float floor_nov = (active_chunk_idx == 0) ? 0.15f : min_nov;
                    float novelty_scale = (novelty > floor_nov) ? novelty : floor_nov;
                    ++active_chunk_idx;

                    float eff_lr = cfg->ttt_lr * lr_mult * novelty_scale;
                    float loss = 0.0f;
                    for (uint32_t step = 0; step < cfg->ttt_steps; ++step) {
                        if (backend->ttt_step(backend->user_ctx, tokens + cs, ce - cs,
                                              adapters, plan.num_targets,
                                              eff_lr, scale, cfg->ttt_weight_decay,
                                              cfg->ttt_grad_clip, &loss,
                                              sig.neo_gate ? sig.neo_gate + cs + 1u : NULL) == 0) {
                            neo_is_zero = false;
                        }
                    }
                    ++chunks_active;

                    for (size_t i = 0; i < plan.num_targets; ++i) {
                        float nf = 0.0f;
                        if (clsv2_lora_clamp_trust_region(adapters[i].A, adapters[i].B,
                                                          plan.rank, plan.targets[i].d_in,
                                                          plan.targets[i].d_out, scale,
                                                          cfg->trust_region_max_norm, &nf)) {
                            ++tr_clamps;
                        }
                        if (nf > peak_fro) peak_fro = nf;
                    }
                }
                clsv2_shingle_set_free(&seen);
            }
            if (adapters) {
                float fscale = clsv2_lora_scale(cfg->lora_alpha, plan.rank);
                engine_final_prepack_clamp(adapters, &plan, fscale, cfg->trust_region_max_norm,
                                           &tr_clamps, &peak_fro);
            }
        }

        size_t noise_cnt = 0;
        for (size_t i = 0; i < len; ++i) if (sig.is_noise[i]) ++noise_cnt;
        noise_ratio = (double)noise_cnt / (double)len;

        /* A5/A7/A8/A9/A11: reference route() candidate assembly by salience_mode.
         *   intrinsic: intrinsic extractor only (calibrated gate A10)
         *   plugins:   _build_candidates site+window channel only
         *   hybrid:    merge_intrinsic_and_plugin_candidates(intrinsic, plugin, 128)
         *              (falls back to plugin-only when intrinsic_cands is empty) */
        {
            const bool use_plugins = (cfg->salience_mode != CLSV2_SALIENCE_INTRINSIC);
            const bool use_intrinsic = (cfg->salience_mode != CLSV2_SALIENCE_PLUGINS);
            const size_t max_total = 128u;   /* reference merge default max_total=128 */
            size_t plug_cap = 4096u + 64u + 4u;
            size_t total_cap = plug_cap + dscfg.max_candidates + 8u;
            clsv2_candidate_span_t *intr = NULL;
            clsv2_candidate_span_t *plug = NULL;
            size_t n_intr = 0, n_plug = 0;
            spans = (clsv2_candidate_span_t *)calloc(total_cap, sizeof(*spans));
            if (use_intrinsic && sig.is_calibrated) {
                intr = (clsv2_candidate_span_t *)calloc(dscfg.max_candidates, sizeof(*intr));
                if (intr) {
                    n_intr = clsv2_extract_intrinsic_spans(tokens, len, &sig, &dscfg, intr,
                                                           dscfg.max_candidates);
                }
            }
            if (use_plugins && text_bytes_ptr && text_byte_len > 0) {
                plug = (clsv2_candidate_span_t *)calloc(plug_cap, sizeof(*plug));
                if (plug) {
                    n_plug = clsv2_extract_plugin_spans(text_bytes_ptr, text_byte_len,
                                                        &sig, &dscfg,
                                                        offset_starts, offset_ends,
                                                        plug, plug_cap);
                }
            }
            if (spans) {
                if (!use_plugins) {
                    n_spans = (n_intr < total_cap) ? n_intr : total_cap;
                    if (n_spans) memcpy(spans, intr, n_spans * sizeof(*spans));
                } else if (!use_intrinsic || n_intr == 0) {
                    n_spans = (n_plug < total_cap) ? n_plug : total_cap;
                    if (n_spans) memcpy(spans, plug, n_spans * sizeof(*spans));
                } else {
                    n_spans = clsv2_merge_candidate_spans(intr, n_intr, plug, n_plug,
                                                       spans, total_cap, max_total);
                }
            }
            free(intr);
            free(plug);
        }
        free(emp_bpb); free(local_spike); free(struct_tok); free(inferred_bytes);
        emp_bpb = NULL;
    }

    /* A32: len == 0 / no Stage-1 path — initialise adapters with the no-summary prior. */
    if (adapters == NULL && plan.rank > 0 && plan.num_targets > 0) {
        st = engine_init_adapters(cfg, &plan, NULL, 0, &adapters);
        if (st != CLSV2_OK) { clsv2_neocortex_plan_free(&plan); goto fail; }
        if (len > 0) {
            float fscale = clsv2_lora_scale(cfg->lora_alpha, plan.rank);
            engine_final_prepack_clamp(adapters, &plan, fscale, cfg->trust_region_max_norm,
                                       &tr_clamps, &peak_fro);
        }
    }

    if (adapters) {
        float scale = clsv2_lora_scale(cfg->lora_alpha, plan.rank);
        st = clsv2_neocortex_pack_int8(&plan, adapters, scale, neo_is_zero, &out_reg->neocortex);
        for (size_t i = 0; i < plan.num_targets; ++i) clsv2_lora_free(&adapters[i]);
        free(adapters);
        clsv2_neocortex_plan_free(&plan);
        if (st != CLSV2_OK) goto fail;
    } else {
        st = clsv2_neocortex_pack_int8(&plan, NULL, 1.0f, true, &out_reg->neocortex);
        clsv2_neocortex_plan_free(&plan);
        if (st != CLSV2_OK) goto fail;
    }

    /* Stage 3 & 4: Bounded Hippocampus + SpillBoundary (A12 is_noise filter) */
    st = clsv2_hippocampus_pack_spans(tokens, len,
                                      (len > 0 && sig.is_noise) ? sig.is_noise : NULL,
                                      spans, n_spans,
                                      backend->vocab_size, cfg, &out_reg->hippocampus);
    if (st != CLSV2_OK) goto fail;
    clsv2_spill_set_noise_shed_ratio(&out_reg->hippocampus.spill, (float)noise_ratio);

    /* Per-repo HMAC-SHA256 isolation tag */
    const char *rid = repo_id ? repo_id : "";
    clsv2_sha256((const uint8_t *)rid, strlen(rid), out_reg->repo_id_hash);
    st = compute_isolation_tag(out_reg, cfg->isolation_hmac_key, cfg->isolation_hmac_key_len,
                               out_reg->isolation_tag);
    if (st != CLSV2_OK) goto fail;

    out_reg->meta.total_tokens = (double)len;
    out_reg->meta.noise_shed_ratio = noise_ratio;
    out_reg->meta.chunks_total = (double)chunks_total;
    out_reg->meta.chunks_active = (double)chunks_active;
    out_reg->meta.chunks_habituated = (double)chunks_hab;
    out_reg->meta.trust_region_clamps = (double)tr_clamps;
    out_reg->meta.peak_fro_norm = (double)peak_fro;
    out_reg->meta.extra_salience_flops = sig.extra_salience_flops;
    out_reg->meta.prefill_ms = now_ms() - t0;

    float *diag_gate = NULL;
    if (diag_opt && len > 0 && sig.neo_gate) {
        diag_gate = (float *)malloc(len * sizeof(float));
        if (!diag_gate) { st = CLSV2_ERR_NOMEM; goto fail; }
        memcpy(diag_gate, sig.neo_gate, len * sizeof(float));
    }
    if (diag_opt) {
        diag_opt->sig = sig;
        memset(&sig, 0, sizeof(sig));
        diag_opt->spans = spans;
        diag_opt->num_spans = n_spans;
        diag_opt->n_active_chunks = n_active_chunks_diag;
        diag_opt->neo_gate = diag_gate;
        spans = NULL;
        n_spans = 0u;
    } else {
        free(diag_gate);
    }
    free(spans);
    clsv2_salience_signals_free(&sig);
    free(hacc.sum);
    return CLSV2_OK;

fail:
    free(hacc.sum);
    free(spans);
    clsv2_salience_signals_free(&sig);
    clsv2_register_free(out_reg);
    return st;
}

clsv2_status_t clsv2_prefill(const clsv2_config_t *cfg,
                             const clsv2_salience_config_t *scfg,
                             const clsv2_backend_t *backend,
                             const int32_t *tokens, size_t len,
                             const char *repo_id,
                             clsv2_register_t *out_reg) {
    return clsv2_prefill_ex(cfg, scfg, backend, tokens, len, repo_id, NULL, NULL, out_reg);
}

clsv2_status_t clsv2_update_diff_ex(const clsv2_config_t *cfg,
                                    const clsv2_salience_config_t *scfg,
                                    const clsv2_backend_t *backend,
                                    clsv2_register_t *reg,
                                    const int32_t *diff_tokens, size_t diff_len,
                                    const clsv2_prefill_opts_t *opts) {
    if (!cfg || !backend || !reg) return CLSV2_ERR_INVALID_ARG;
    if (!diff_tokens || diff_len == 0) return CLSV2_OK;

    /* A24: fail-closed isolation precondition before any mutation (engine.py:398-401). */
    if (!clsv2_register_verify_isolation(reg, reg->repo_id ? reg->repo_id : "",
                                         cfg->isolation_hmac_key, cfg->isolation_hmac_key_len)) {
        return CLSV2_ERR_ISOLATION_FAIL;
    }

    /* Stage 1: route/salience on the diff only (reference route() is Stage-1 only, no TTT;
     * diag supplies spans + is_noise). Stage-2 TTT runs once below on the warm-started base. */
    clsv2_config_t route_cfg = *cfg;
    route_cfg.ttt_steps = 0u;
    /* Route-only pass: the diff register's neocortex is discarded (only diag
     * spans/is_noise/neo_gate and meta.noise_shed_ratio are used), so do not
     * plan/init/clamp/pack a full adapter set for it. Clearing the target
     * list makes the plan empty; salience callbacks do not need targets.
     * This mirrors the reference, where update_diff routes Stage-1 only. */
    clsv2_backend_t route_backend = *backend;
    route_backend.targets = NULL;
    route_backend.num_targets = 0;
    clsv2_register_t diff_reg;
    clsv2_prefill_diag_t diag;
    memset(&diag, 0, sizeof(diag));
    clsv2_status_t st = clsv2_prefill_ex(&route_cfg, scfg, &route_backend, diff_tokens, diff_len,
                                         reg->repo_id, opts, &diag, &diff_reg);
    if (st != CLSV2_OK) return st;

    /* Stage 3+4 (A23): merge_diff_pack — critical-only diff candidates when base is
     * populated, base anchor preservation, diff_overflow@<n>, conservative spill merge. */
    clsv2_packed_hippocampus_t new_hip;
    const uint8_t *diff_noise = (diag.sig.len > 0 && diag.sig.is_noise) ? diag.sig.is_noise : NULL;
    st = clsv2_hippocampus_merge_diff_pack(&reg->hippocampus, diff_tokens, diff_len,
                                           diff_noise, diag.spans, diag.num_spans,
                                           backend->vocab_size, cfg, &new_hip);
    if (st != CLSV2_OK) {
        clsv2_prefill_diag_free(&diag);
        clsv2_register_free(&diff_reg);
        return st;
    }
    clsv2_packed_hippocampus_free(&reg->hippocampus);
    reg->hippocampus = new_hip;

    /* Stage 2 (A25): warm-start Neocortex Delta W from the packed base — de-scale B,
     * apply retention_decay to B, re-apply scale at pack (reference neocortex.py:689-703). */
    /* A zero neocortex stays zero under decay, and with no engine TTT step
     * there is nothing to warm-start: skip the unpack/clamp/repack of the
     * full adapter set (the common case until an external TTT stores one). */
    if (reg->neocortex.plan.rank > 0 && reg->neocortex.plan.num_targets > 0 &&
        !(reg->neocortex.is_zero && !(backend->ttt_step && cfg->ttt_steps > 0))) {
        size_t nt = reg->neocortex.plan.num_targets;
        uint32_t r = reg->neocortex.plan.rank;
        float scale = clsv2_lora_scale(cfg->lora_alpha, r);
        clsv2_lora_adapter_t *adapters =
            (clsv2_lora_adapter_t *)calloc(nt, sizeof(clsv2_lora_adapter_t));
        if (adapters) {
            clsv2_status_t ust = clsv2_neocortex_unpack_f32(&reg->neocortex, adapters,
                                                            cfg->retention_decay, scale);
            if (ust == CLSV2_OK) {
                if (backend->ttt_step && cfg->ttt_steps > 0) {
                    size_t csz = clsv2_route_chunk_size(cfg->chunk_size);
                    size_t n_chunks = (diff_len + csz - 1u) / csz;
                    float lr_mult = (n_chunks > 4u) ? (4.0f / (float)n_chunks) : 1.0f;
                    float eff_lr = cfg->ttt_lr * lr_mult;
                    float loss = 0.0f;
                    for (size_t c = 0; c < n_chunks; ++c) {
                        size_t cs = c * csz;
                        size_t ce = cs + csz;
                        if (ce > diff_len) ce = diff_len;
                        for (uint32_t step = 0; step < cfg->ttt_steps; ++step) {
                            if (backend->ttt_step(backend->user_ctx, diff_tokens + cs, ce - cs,
                                                  adapters, nt, eff_lr, scale,
                                                  cfg->ttt_weight_decay, cfg->ttt_grad_clip,
                                                  &loss,
                                                  /* A4: reference w_chunk = diag.neo_gate[cs+1 : ce] */
                                                  diag.neo_gate ? diag.neo_gate + cs + 1u : NULL) == 0) {
                                /* step applied */
                            }
                        }
                        for (size_t i = 0; i < nt; ++i) {
                            float nf = 0.0f;
                            if (clsv2_lora_clamp_trust_region(adapters[i].A, adapters[i].B,
                                                              r, reg->neocortex.plan.targets[i].d_in,
                                                              reg->neocortex.plan.targets[i].d_out,
                                                              scale, cfg->trust_region_max_norm, &nf)) {
                                reg->meta.trust_region_clamps += 1.0;
                            }
                            if ((double)nf > reg->meta.peak_fro_norm) {
                                reg->meta.peak_fro_norm = (double)nf;
                            }
                        }
                    }
                }
                /* A22: final pre-pack clamp at 0.97*max_norm + re-pack with scale */
                uint32_t final_clamps = 0;
                float final_peak = 0.0f;
                engine_final_prepack_clamp(adapters, &reg->neocortex.plan, scale,
                                           cfg->trust_region_max_norm, &final_clamps, &final_peak);
                reg->meta.trust_region_clamps += (double)final_clamps;
                reg->meta.peak_fro_norm = (double)final_peak;
                clsv2_packed_neocortex_t new_neo;
                if (clsv2_neocortex_pack_int8(&reg->neocortex.plan, adapters, scale,
                                              false, &new_neo) == CLSV2_OK) {
                    clsv2_packed_neocortex_free(&reg->neocortex);
                    reg->neocortex = new_neo;
                }
            }
            for (size_t i = 0; i < nt; ++i) clsv2_lora_free(&adapters[i]);
            free(adapters);
        }
    }

    reg->meta.total_tokens += (double)diff_len;
    reg->meta.noise_shed_ratio = diff_reg.meta.noise_shed_ratio;
    clsv2_prefill_diag_free(&diag);
    clsv2_register_free(&diff_reg);
    return compute_isolation_tag(reg, cfg->isolation_hmac_key, cfg->isolation_hmac_key_len,
                                 reg->isolation_tag);
}

clsv2_status_t clsv2_update_diff(const clsv2_config_t *cfg,
                                 const clsv2_salience_config_t *scfg,
                                 const clsv2_backend_t *backend,
                                 clsv2_register_t *reg,
                                 const int32_t *diff_tokens, size_t diff_len) {
    return clsv2_update_diff_ex(cfg, scfg, backend, reg, diff_tokens, diff_len, NULL);
}

clsv2_status_t clsv2_materialize_session(const clsv2_backend_t *backend,
                                         clsv2_register_t *reg,
                                         clsv2_session_t *out_session) {
    if (!backend || !reg || !out_session) return CLSV2_ERR_INVALID_ARG;
    memset(out_session, 0, sizeof(*out_session));
    out_session->reg = reg;
    if (backend->materialize_kv) {
        int rc = backend->materialize_kv(backend->user_ctx,
                                         reg->hippocampus.token_ids,
                                         reg->hippocampus.num_tokens,
                                         &reg->neocortex,
                                         reg->config.kv_quant_bits,
                                         &out_session->kv);
        if (rc != 0) return CLSV2_ERR_BACKEND;
    }
    /* A35: non-list / recurrent state -> raw fallback cache snapshot (reference
     * quantize_kv_cache non-list branch + materialize_session_kv valid_len gate). */
    bool have_layers = (out_session->kv.k_layers != NULL || out_session->kv.v_layers != NULL ||
                        out_session->kv.num_layers > 0u);
    if (!have_layers && backend->materialize_raw_fallback && backend->free_raw_fallback &&
        reg->hippocampus.num_tokens > 0u && reg->config.session_cache_kv) {
        void *cache = NULL;
        size_t bytes = 0;
        int rc = backend->materialize_raw_fallback(backend->user_ctx, &reg->neocortex,
                                                   reg->config.kv_quant_bits, &cache, &bytes);
        if (rc != 0) return CLSV2_ERR_BACKEND;
        out_session->kv.raw_fallback_cache = cache;
        out_session->kv.raw_fallback_bytes = bytes;
        out_session->kv.raw_fallback_free_fn = backend->free_raw_fallback;
        out_session->kv.raw_fallback_free_ctx = backend->user_ctx;
    }
    out_session->kv.prefill_calls =
        (reg->hippocampus.num_tokens > 0u && reg->config.session_cache_kv) ? 1u : 0u;   /* A26 */
    return CLSV2_OK;
}

clsv2_status_t clsv2_query(const clsv2_backend_t *backend,
                           clsv2_session_t *session,
                           const int32_t *query_tokens, size_t num_query,
                           const char *const *query_symbols, size_t num_symbols,
                           clsv2_query_result_t *out_result) {
    if (!backend || !session || !session->reg || !out_result) return CLSV2_ERR_INVALID_ARG;
    memset(out_result, 0, sizeof(*out_result));
    double t0 = now_ms();

    out_result->spill = clsv2_spill_evaluate(&session->reg->hippocampus.spill,
                                             query_symbols, num_symbols);
    out_result->used_cached_kv = (session->kv.prefill_calls > 0u);

    if (backend->query_step && query_tokens && num_query > 0 && backend->vocab_size > 0) {
        out_result->logits = (float *)calloc(backend->vocab_size, sizeof(float));
        if (!out_result->logits) return CLSV2_ERR_NOMEM;
        out_result->vocab_size = backend->vocab_size;
        int rc = backend->query_step(backend->user_ctx, query_tokens, num_query,
                                     &session->reg->neocortex, &session->kv,
                                     out_result->logits);
        if (rc != 0) {
            clsv2_query_result_free(out_result);
            return CLSV2_ERR_BACKEND;
        }
    }
    session->query_count += 1u;
    out_result->latency_ms = now_ms() - t0;
    return CLSV2_OK;
}

uint64_t clsv2_register_exact_bytes(const clsv2_register_t *reg) {
    if (!reg) return 0u;
    return clsv2_packed_neocortex_exact_bytes(&reg->neocortex) +
           clsv2_packed_hippocampus_exact_bytes(&reg->hippocampus);
}

clsv2_status_t clsv2_register_refresh_isolation(clsv2_register_t *reg,
                                                const uint8_t *hmac_key, size_t key_len) {
    if (!reg) return CLSV2_ERR_INVALID_ARG;
    const uint8_t *k = (hmac_key && key_len) ? hmac_key : reg->config.isolation_hmac_key;
    size_t kl = (hmac_key && key_len) ? key_len : reg->config.isolation_hmac_key_len;
    return compute_isolation_tag(reg, k, kl, reg->isolation_tag);
}

bool clsv2_register_verify_isolation(const clsv2_register_t *reg,
                                     const char *expected_repo_id,
                                     const uint8_t *hmac_key, size_t key_len) {
    if (!reg) return false;
    const char *rid = expected_repo_id ? expected_repo_id : "";
    uint8_t exp_hash[32];
    clsv2_sha256((const uint8_t *)rid, strlen(rid), exp_hash);
    if (!ct_eq32(reg->repo_id_hash, exp_hash)) return false;

    const uint8_t *k = hmac_key ? hmac_key : reg->config.isolation_hmac_key;
    size_t kl = hmac_key ? key_len : (size_t)reg->config.isolation_hmac_key_len;
    uint8_t exp_tag[32];
    if (compute_isolation_tag(reg, k, kl, exp_tag) != CLSV2_OK) return false;
    return ct_eq32(reg->isolation_tag, exp_tag);
}

clsv2_status_t clsv2_register_serialize(const clsv2_register_t *reg,
                                        uint8_t *out, size_t cap, size_t *out_len) {
    if (!reg || !out_len) return CLSV2_ERR_INVALID_ARG;
    size_t neo_len = 0, hip_len = 0;
    clsv2_neocortex_serialize(&reg->neocortex, NULL, 0, &neo_len);
    clsv2_hippocampus_serialize(&reg->hippocampus, NULL, 0, &hip_len);
    size_t rlen = reg->repo_id ? strlen(reg->repo_id) : 0u;
    size_t need = 8u + 4u + 4u + sizeof(clsv2_config_t) + 64u +
                  sizeof(clsv2_register_meta_t) + 8u + rlen + neo_len + hip_len;
    *out_len = need;
    if (!out || cap < need) return CLSV2_ERR_BUFFER_TOO_SMALL;

    uint8_t *p = out;
    memcpy(p, REG_MAGIC, 8); p += 8;
    memcpy(p, &REG_VERSION, 4); p += 4;
    uint32_t rlen32 = (uint32_t)rlen;
    memcpy(p, &rlen32, 4); p += 4;
    memcpy(p, &reg->config, sizeof(clsv2_config_t)); p += sizeof(clsv2_config_t);
    memcpy(p, reg->repo_id_hash, 32); p += 32;
    memcpy(p, reg->isolation_tag, 32); p += 32;
    memcpy(p, &reg->meta, sizeof(clsv2_register_meta_t)); p += sizeof(clsv2_register_meta_t);
    uint32_t nl = (uint32_t)neo_len, hl = (uint32_t)hip_len;
    memcpy(p, &nl, 4); p += 4;
    memcpy(p, &hl, 4); p += 4;
    if (rlen > 0) { memcpy(p, reg->repo_id, rlen); p += rlen; }

    size_t w = 0;
    clsv2_status_t st = clsv2_neocortex_serialize(&reg->neocortex, p, neo_len, &w);
    if (st != CLSV2_OK) return st;
    p += neo_len;
    return clsv2_hippocampus_serialize(&reg->hippocampus, p, hip_len, &w);
}

clsv2_status_t clsv2_register_deserialize(const uint8_t *data, size_t len,
                                          clsv2_register_t *out_reg) {
    if (!data || !out_reg) return CLSV2_ERR_INVALID_ARG;
    size_t hdr = 16u + sizeof(clsv2_config_t) + 64u + sizeof(clsv2_register_meta_t) + 8u;
    if (len < hdr || memcmp(data, REG_MAGIC, 8) != 0) return CLSV2_ERR_BAD_FORMAT;
    memset(out_reg, 0, sizeof(*out_reg));

    const uint8_t *p = data + 8;
    uint32_t ver = 0, rlen32 = 0, nl = 0, hl = 0;
    memcpy(&ver, p, 4); p += 4;
    if (ver != REG_VERSION) return CLSV2_ERR_BAD_FORMAT;
    memcpy(&rlen32, p, 4); p += 4;
    memcpy(&out_reg->config, p, sizeof(clsv2_config_t)); p += sizeof(clsv2_config_t);
    memcpy(out_reg->repo_id_hash, p, 32); p += 32;
    memcpy(out_reg->isolation_tag, p, 32); p += 32;
    memcpy(&out_reg->meta, p, sizeof(clsv2_register_meta_t)); p += sizeof(clsv2_register_meta_t);
    memcpy(&nl, p, 4); p += 4;
    memcpy(&hl, p, 4); p += 4;

    if (len < hdr + (size_t)rlen32 + (size_t)nl + (size_t)hl) return CLSV2_ERR_BAD_FORMAT;
    out_reg->repo_id = (char *)malloc((size_t)rlen32 + 1u);
    if (!out_reg->repo_id) return CLSV2_ERR_NOMEM;
    if (rlen32 > 0) memcpy(out_reg->repo_id, p, rlen32);
    out_reg->repo_id[rlen32] = '\0';
    p += rlen32;

    clsv2_status_t st = clsv2_neocortex_deserialize(p, nl, &out_reg->neocortex);
    if (st != CLSV2_OK) { clsv2_register_free(out_reg); return st; }
    p += nl;
    st = clsv2_hippocampus_deserialize(p, hl, &out_reg->hippocampus);
    if (st != CLSV2_OK) { clsv2_register_free(out_reg); return st; }
    return CLSV2_OK;
}

void clsv2_register_free(clsv2_register_t *reg) {
    if (!reg) return;
    clsv2_packed_neocortex_free(&reg->neocortex);
    clsv2_packed_hippocampus_free(&reg->hippocampus);
    free(reg->repo_id);
    memset(reg, 0, sizeof(*reg));
}

void clsv2_session_free(clsv2_session_t *session) {
    if (!session) return;
    clsv2_session_kv_free(&session->kv);
    memset(session, 0, sizeof(*session));
}

void clsv2_query_result_free(clsv2_query_result_t *res) {
    if (!res) return;
    free(res->logits);
    memset(res, 0, sizeof(*res));
}
