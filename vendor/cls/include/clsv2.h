/* SPDX-License-Identifier: LicenseRef-MITNC-1.0
 *
 * C11/AArch64-NEON port and Android work for Jerry-3 (Dahl404,
 * github.com/Dahl404), derived from the Hybrid CLS-v2 reference design
 * (github.com/Symbolia-Assurance/hybrid-cls-v2). MITNC-1.0 applies.
 *
 * Hybrid CLS-v2 — Bare-Metal C11 + ARM NEON Core Library (`libclsv2`)
 * Zero PyTorch, zero external runtime dependencies.
 *
 * Implements all 4 stages of Hybrid Complementary Learning Systems v2:
 *   Stage 1: Ambient Surprisal Router & Pure-Neural Intrinsic Salience (O(L))
 *   Stage 2: Neocortex Fast Weights (>= 90% B, LoRA + AdamW + Trust-Region + INT8)
 *   Stage 3: Hippocampus Episodic Store (<= 10% B) + INT4/INT8 Session KV Cache
 *   Stage 4: Calibrated O(1) Whole-Symbol Bloom Spill Boundary (BLAKE2b)
 *
 * Designed for direct embedding in llama.cpp / ggml or any C/C++/Rust engine
 * via the `clsv2_backend_t` callback table.
 */

#ifndef CLSV2_H
#define CLSV2_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CLSV2_VERSION_MAJOR 1
#define CLSV2_VERSION_MINOR 0
#define CLSV2_VERSION_PATCH 0

#define CLSV2_DEFAULT_BUDGET_BYTES (32u * 1024u * 1024u)
#define CLSV2_DEFAULT_HMAC_KEY "hybrid-cls-v2-isolation-default-v1"
#define CLSV2_MAX_TOPK 16

/* =========================================================================
 * Status codes & Configuration
 * ========================================================================= */

typedef enum clsv2_status {
    CLSV2_OK = 0,
    CLSV2_ERR_INVALID_ARG = -1,
    CLSV2_ERR_NOMEM = -2,
    CLSV2_ERR_BAD_FORMAT = -3,
    CLSV2_ERR_BUFFER_TOO_SMALL = -4,
    CLSV2_ERR_NOT_SUPPORTED = -5,
    CLSV2_ERR_ISOLATION_FAIL = -6,
    CLSV2_ERR_BACKEND = -7
} clsv2_status_t;

typedef enum clsv2_salience_mode {
    CLSV2_SALIENCE_INTRINSIC = 0,
    CLSV2_SALIENCE_HYBRID = 1,
    CLSV2_SALIENCE_PLUGINS = 2
} clsv2_salience_mode_t;

typedef enum clsv2_spill_status {
    CLSV2_SPILL_WITHIN_CAPACITY = 0,
    CLSV2_SPILL_NOISE_SHED = 1,
    CLSV2_SPILL_CAPACITY_EXCEEDED = 2
} clsv2_spill_status_t;

typedef struct clsv2_config {
    uint64_t budget_bytes;
    float    hippocampus_max_fraction; /* in (0, 0.10] */
    float    tau_noise_bpb;
    uint32_t bloom_bytes;              /* >= 64, default 128 */
    float    bloom_saturation_threshold;
    uint32_t bloom_num_hashes;         /* in [2, 8], default 4 */
    uint32_t ttt_steps;
    uint32_t window_span_bytes;        /* default 24 */
    bool     session_cache_kv;
    uint32_t kv_quant_bits;            /* 4 or 8 */
    clsv2_salience_mode_t salience_mode;

    /* Streaming & routing */
    uint32_t chunk_size;
    uint32_t chunk_overlap;
    float    beta_entropy;
    float    noise_temp;
    uint32_t flank_inner;
    uint32_t flank_outer;

    /* Neocortex adaptation */
    float    ttt_lr;
    float    ttt_weight_decay;
    float    ttt_grad_clip;
    float    lora_alpha;
    uint32_t max_lora_rank;
    float    trust_region_max_norm;    /* default 0.15f */
    float    ttt_ref_chunks;           /* default 4.0f */
    float    ttt_hab_skip_nll;         /* default 0.35f */
    float    ttt_hab_tok_nll;          /* default 0.55f */
    float    ttt_hab_min_novelty;      /* default 0.08f */
    bool     use_hypernet_init;
    float    retention_decay;          /* default 0.96f */

    /* Hippocampus & spill thresholds */
    float    tail_fraction;
    uint32_t max_hippocampus_tokens;
    uint32_t max_episodic_spans;
    float    min_evict_excess_bits;
    float    excess_bits_spill_threshold;
    float    noise_dominant_threshold;

    /* Per-repo HMAC-SHA256 isolation key */
    uint8_t  isolation_hmac_key[64];
    uint32_t isolation_hmac_key_len;
    uint64_t seed;
} clsv2_config_t;

typedef struct clsv2_salience_config {
    uint32_t topk;                       /* default 4 */
    float    bimodal_power;              /* default 2.0 */
    float    oligomodal_power;           /* default 3.0 */
    float    fork_threshold;             /* default 0.42 */
    float    fork_excess_margin;         /* default 0.18 */
    float    fork_max_entropy_bits;      /* default 3.8 */
    float    fork_min_p2;                /* default 0.10 */
    bool     enable_fork_axis;

    float    violation_min_surprisal;    /* default 4.0 */
    float    violation_entropy_floor;    /* default 0.25 */
    float    violation_ratio_threshold;  /* default 8.0 */
    bool     enable_violation_axis;

    uint32_t macro_window;               /* default 24 */
    uint32_t micro_window;               /* default 6 */
    float    macro_min_bits;             /* default 18.0 */
    float    micro_min_bits;             /* default 10.0 */
    bool     use_cold_start_safe_ambient;
    float    cold_start_median_scale;    /* default 1.5 */
    float    cold_start_floor_bits;      /* default 2.0 */

    float    expand_spike_bits;          /* default 1.50 */
    float    expand_fork_floor;          /* default 0.38 */
    float    expand_violation_floor;     /* default 6.0 */
    uint32_t expand_gap_bridge;          /* default 4 */
    uint32_t context_pad_tokens;         /* default 3 */
    uint32_t max_span_tokens;            /* default 40 */
    uint32_t max_merge_tokens;           /* default 64 */
    uint32_t min_span_tokens;            /* default 3 */
    uint32_t merge_adjacent_gap;         /* default 3 */
    float    dedup_overlap_ratio;        /* default 0.45 */

    uint32_t max_macro_peaks;            /* default 24 */
    uint32_t max_micro_peaks;            /* default 20 */
    uint32_t max_fork_peaks;             /* default 20 */
    uint32_t max_violation_peaks;        /* default 16 */
    uint32_t max_candidates;             /* default 64 */
    float    calibration_entropy_ratio;  /* default 0.72 */
    float    noise_temp;                 /* default 0.35 (reference CLSV2Config.noise_temp) */
    uint32_t flank_inner;                /* default 16; must be > 0 (A17) */
    uint32_t flank_outer;                /* default 64; must be > 0 (A17) */
    uint32_t window_span_bytes;          /* default 24; >= 4 (A18 window_excess) */
    float    min_evict_excess_bits;      /* default 18.0 (A18 window peak threshold 0.75x) */
} clsv2_salience_config_t;

clsv2_config_t clsv2_config_default(void);
const char *clsv2_simd_backend_name(void);
clsv2_salience_config_t clsv2_salience_config_default(void);
uint64_t clsv2_config_hippocampus_budget_bytes(const clsv2_config_t *cfg);
uint64_t clsv2_config_neocortex_budget_bytes(const clsv2_config_t *cfg);
uint64_t clsv2_config_spill_boundary_bytes(const clsv2_config_t *cfg);
clsv2_status_t clsv2_config_validate(const clsv2_config_t *cfg);

/* =========================================================================
 * Crypto primitives (zero external deps)
 * ========================================================================= */

void clsv2_sha256(const uint8_t *data, size_t len, uint8_t out_digest[32]);
void clsv2_hmac_sha256(const uint8_t *key, size_t key_len,
                       const uint8_t *data, size_t data_len,
                       uint8_t out_mac[32]);
/* RFC 7693 BLAKE2b arbitrary digest length (1..64 bytes) — parity with hashlib.blake2b(digest_size=n). */
void clsv2_blake2b(const uint8_t *data, size_t len, uint8_t *out_digest, size_t digest_len);
/* Fixed 16-byte / 128-bit digest helper (digest_size=16). */
void clsv2_blake2b_128(const uint8_t *data, size_t len, uint8_t out_digest[16]);
uint64_t clsv2_fnv1a_64(const uint8_t *data, size_t len, uint64_t seed);

/* =========================================================================
 * Stage 4: Calibrated O(1) Whole-Symbol Spill Boundary
 * ========================================================================= */

typedef struct clsv2_spill_decision {
    clsv2_spill_status_t status;
    bool     should_escalate_to_ol;
    bool     evicted_symbol_hit;
    bool     bloom_saturated;
    float    bloom_fill_ratio;
    float    excess_dropped_bits;
    float    noise_shed_ratio;
    uint32_t evicted_symbol_count;
    uint32_t matched_symbol_count;
} clsv2_spill_decision_t;

typedef struct clsv2_spill_boundary {
    uint8_t *bloom;                  /* [bloom_bytes] */
    uint32_t bloom_bytes;
    uint32_t num_bits;
    uint32_t num_hashes;
    float    saturation_threshold;
    float    excess_bits_threshold;
    float    noise_dominant_threshold;
    /* stats[0]=evicted_symbol_count, [1]=excess_dropped_bits,
       [2]=noise_shed_ratio, [3]=bloom_saturated_fuse */
    float    stats[4];
} clsv2_spill_boundary_t;

clsv2_status_t clsv2_spill_init(clsv2_spill_boundary_t *sb,
                                uint32_t bloom_bytes,
                                float saturation_threshold,
                                uint32_t num_hashes,
                                float excess_bits_threshold,
                                float noise_dominant_threshold);
void clsv2_spill_free(clsv2_spill_boundary_t *sb);
void clsv2_spill_reset(clsv2_spill_boundary_t *sb);
/* Returns true if newly inserted. */
bool clsv2_spill_add_symbol(clsv2_spill_boundary_t *sb, const char *symbol, float excess_bits);
bool clsv2_spill_contains_symbol(const clsv2_spill_boundary_t *sb, const char *symbol);
void clsv2_spill_set_noise_shed_ratio(clsv2_spill_boundary_t *sb, float ratio);
clsv2_status_t clsv2_spill_merge(clsv2_spill_boundary_t *dst, const clsv2_spill_boundary_t *src);
uint32_t clsv2_spill_popcount(const clsv2_spill_boundary_t *sb);
float clsv2_spill_fill_ratio(const clsv2_spill_boundary_t *sb);
bool clsv2_spill_is_saturated(const clsv2_spill_boundary_t *sb);
uint64_t clsv2_spill_exact_bytes(const clsv2_spill_boundary_t *sb);
clsv2_spill_decision_t clsv2_spill_evaluate(const clsv2_spill_boundary_t *sb,
                                            const char *const *query_symbols,
                                            size_t num_query_symbols);
clsv2_status_t clsv2_spill_serialize(const clsv2_spill_boundary_t *sb,
                                     uint8_t *out, size_t cap, size_t *out_len);
clsv2_status_t clsv2_spill_deserialize(clsv2_spill_boundary_t *sb,
                                       const uint8_t *data, size_t len);
const char *clsv2_spill_status_name(clsv2_spill_status_t status);

/* =========================================================================
 * Stage 1: Ambient Surprisal Router & Pure-Neural Intrinsic Salience
 * ========================================================================= */

typedef struct clsv2_salience_step {
    float surprisal_bits;
    float entropy_bits;
    float top2_mass;
    float topk_mass;
    float bimodal_fork;
    float oligomodal_fork;
    float raw_fork_score;
    float raw_violation_ratio;
} clsv2_salience_step_t;

typedef struct clsv2_salience_signals {
    size_t   len;
    float   *surprisal_bits;
    float   *entropy_bits;
    float   *top2_mass;
    float   *topk_mass;
    float   *bimodal_fork;
    float   *oligomodal_fork;
    float   *fork_score;
    float   *violation_ratio;
    float   *excess_spike_bits;
    float   *macro_excess_bits;
    float   *micro_excess_bits;
    uint8_t *is_noise;
    float   *ambient_bpb;
    float   *neo_gate;     /* A4/reference router.py:1243-1244: sigmoid((tau-ambient)/max(noise_temp,1e-3)),
                            * zeroed where is_noise */
    float   *spike_bits;         /* A15: route raw_spike = clamp(eff_bpb - ambient, 0), zero on
                                  * is_noise; eff_bpb = model_bpb (calibrated) else
                                  * emp_bpb + local_spike (bits/byte) */
    float   *window_excess_bits; /* A18: centred sliding-window integral of spike_bits over
                                  * max(4, min(cfg->window_span_bytes, L)) tokens */
    bool     is_calibrated;
    double   extra_salience_flops;
    float   *h_summary;      /* A27: weighted mean hidden state [h_summary_len] or NULL */
    size_t   h_summary_len;
} clsv2_salience_signals_t;

typedef enum clsv2_span_kind {
    CLSV2_SPAN_MACRO = 0,
    CLSV2_SPAN_MICRO = 1,
    CLSV2_SPAN_FORK = 2,
    CLSV2_SPAN_VIOLATION = 3,
    CLSV2_SPAN_TAIL = 4,
    CLSV2_SPAN_ANCHOR = 5,
    CLSV2_SPAN_PLUGIN = 6,          /* SiteTable/document record (kind_str holds the reference kind) */
    CLSV2_SPAN_SURPRISAL_PEAK = 7   /* window_excess peak channel ("surprisal_span") */
} clsv2_span_kind_t;

typedef struct clsv2_candidate_span {
    size_t start;          /* inclusive token index */
    size_t end;            /* exclusive token index */
    float  priority;       /* reference `score` */
    float  excess_bits;
    clsv2_span_kind_t kind;
    bool   is_critical;    /* A9 field; plugin spans set it from SiteRecord/is_critical rules */
    char   kind_str[32];   /* reference kind string, e.g. "secret_assignment", "surprisal_span" */
    char   symbol_key[128];/* symbol (was 64; plugin symbols can exceed 64 chars) */
} clsv2_candidate_span_t;

/* Streaming per-token scorer directly from raw logits (no [L, V] allocation!). */
clsv2_status_t clsv2_salience_from_logits_row(const float *logits,
                                              size_t vocab_size,
                                              int32_t target_id,
                                              const clsv2_salience_config_t *cfg,
                                              clsv2_salience_step_t *out_step);

/* Per-token scorer from an already-normalized probability vector. */
clsv2_status_t clsv2_salience_from_probs_row(const float *probs,
                                             size_t vocab_size,
                                             int32_t target_id,
                                             const clsv2_salience_config_t *cfg,
                                             clsv2_salience_step_t *out_step);

clsv2_status_t clsv2_salience_signals_alloc(clsv2_salience_signals_t *sig, size_t len);
void clsv2_salience_signals_free(clsv2_salience_signals_t *sig);

/* Batch salience from [n, vocab_size] row-major probabilities. */
clsv2_status_t clsv2_compute_salience_from_probs(const float *probs,
                                                 const int32_t *targets,
                                                 size_t n,
                                                 size_t vocab_size,
                                                 const clsv2_salience_config_t *cfg,
                                                 float tau_noise_bpb,
                                                 clsv2_salience_signals_t *out_sig);

/* Exact 0th-order Shannon entropy (bits/byte) over raw byte buffer. */
float clsv2_shannon_h0_bytes(const uint8_t *data, size_t len);

/* Empirical bits-per-byte estimator — parity with router.py `_compute_empirical_bpb`.
 *
 * with source_bytes (raw_len > 0):
 *   blocks of 512 B; rate = clamp(min(8*max(1, |zlib_level1(block)| - 11)/len, H0(block)),
 *   0.2, 8.0); a trailing partial block is re-evaluated over the last full 512-byte window;
 *   a block shorter than 16 B gets 3.0; blocks map to tokens by
 *   scale = raw_len / num_tokens, t0 = round(bi*512/scale), t1 = min(L, round((bi+1)*512/scale)).
 * without source_bytes (token-ID fallback):
 *   max token < 256 (byte vocab) -> same zlib/H0 rate over bytes(tok_list) per 512-token block;
 *   otherwise (BPE vocab)        -> bpb = 1.5 + 6.5 * uniq_ratio^2 per block
 *                                   (uniq_ratio = distinct tokens / block length).
 * block_size <= 0 selects 512. NOTE: `local_spike` (4.2 on UUID/hex literals) is not
 * produced here — it belongs to the A15 raw_spike path. */
clsv2_status_t clsv2_compute_empirical_bpb(const uint8_t *source_bytes,
                                           size_t raw_len,
                                           const int32_t *tokens,
                                           size_t num_tokens,
                                           uint32_t block_size,
                                           float *out_emp_bpb);

/* Populate derived O(L) arrays (ambient, noise mask, macro/micro integrals, gated fork/violation)
 * once raw per-token step fields are filled (e.g., from streaming llama.cpp eval).
 * Equivalent to clsv2_finalize_salience_signals_ex(sig, vocab, cfg, tau, 1.0f, NULL). */
clsv2_status_t clsv2_finalize_salience_signals(clsv2_salience_signals_t *sig,
                                               size_t vocab_size,
                                               const clsv2_salience_config_t *cfg,
                                               float tau_noise_bpb);

/* Full reference noise/ambient chain (router.py:1158-1166, 1208-1242 + semantic_salience
 * build_signals_from_per_token), in this exact order:
 *   1. model_bpb      = surprisal_bits / max(1.0, bytes_per_tok)
 *   2. ambient_rate   = min(model_bpb, emp_bpb)          (emp_bpb_opt == NULL -> model_bpb)
 *   3. ambient_bpb[i] = flanking ambient of ambient_rate  (cfg->flank_inner / cfg->flank_outer;
 *                        both must be > 0; L < 2*flank_inner -> global lower-median)
 *   4. A19: ambient_bpb[i] = max(ambient, tau + 2) where struct_noise_tok_opt[i] (router.py:1237-1238);
 *      is_noise[i]       = ambient_bpb[i] > tau_noise_bpb    (STRICT >)
 *   A15 (router.py:1171, 1247-1262): eff_bpb = model_bpb if is_calibrated else
 *     emp_bpb + local_spike; raw_spike = max(eff_bpb - ambient, 0), and when uncalibrated
 *     raw_spike = max(raw_spike, local_spike); spike_bits = is_noise ? 0 : raw_spike;
 *     window_excess_bits = centred window integral of spike_bits (cfg->window_span_bytes).
 *   5. surp_baseline  = min(ambient_bpb * bytes_per_tok, baseline_cap) with
 *                       baseline_cap = max(cold_start_floor_bits,
 *                                          cold_start_median_scale * median(non-noise surprisal) + 0.5)
 *   6. excess_spike   = max(surprisal_bits - surp_baseline, 0), zero where is_noise
 *   7. macro/micro window sums of excess_spike; fork/violation zeroed where is_noise.
 * Median semantics follow torch.Tensor.median (lower middle for even counts).
 * A16 calibration: is_calibrated = (max_ent > 0) && (mean(model_bpb) <
 *   cfg->calibration_entropy_ratio * log2(max(vocab_size, 2))). */
clsv2_status_t clsv2_finalize_salience_signals_ex(clsv2_salience_signals_t *sig,
                                                  size_t vocab_size,
                                                  const clsv2_salience_config_t *cfg,
                                                  float tau_noise_bpb,
                                                  float bytes_per_tok,
                                                  const float *emp_bpb_opt,
                                                  const uint8_t *struct_noise_tok_opt,
                                                  const float *local_spike_opt);

/* =========================================================================
 * Reference chunk geometry (parity with router.py route())
 *
 *   chunk_size = max(16, chunk_size)
 *   overlap    = min(chunk_overlap, chunk_size / 2)
 *   stride     = max(1, chunk_size - overlap)
 *
 *   pos = 0
 *   while pos < L:
 *       c_start     = max(0, pos - overlap) if pos > 0 else 0
 *       c_end       = min(L, pos + stride) if pos > 0 else min(L, chunk_size)
 *       write_start = max(pos, c_start + 1)   -- tokens [write_start, c_end) are written
 *       if c_end >= L: break
 *       pos = c_end
 *
 * Every window is an independent forward (fresh KV). Only the non-overlapping
 * region [write_start, c_end) is written back to the per-token signals.
 * ========================================================================= */
typedef struct clsv2_route_chunk_iter {
    size_t pos;          /* reference loop position of the current window */
    size_t c_start;
    size_t c_end;
    size_t write_start;
    size_t len;
    size_t chunk_size;
    size_t overlap;
    size_t stride;
    size_t next_pos;     /* internal: pos of the next window */
    bool   done;
} clsv2_route_chunk_iter_t;

/* Effective chunk size (max(16, chunk_size)) and overlap (<= chunk_size / 2). */
size_t clsv2_route_chunk_size(uint32_t chunk_size);
size_t clsv2_route_chunk_overlap(uint32_t chunk_size, uint32_t chunk_overlap);

void clsv2_route_chunk_iter_init(clsv2_route_chunk_iter_t *it,
                                 uint32_t chunk_size, uint32_t chunk_overlap, size_t len);
bool clsv2_route_chunk_iter_next(clsv2_route_chunk_iter_t *it);

/* Scatter one evaluated window into the per-token signal arrays.
 * Backend convention (matches router.py's per-window st[] arrays and both
 * llama-clsv2.cpp bridges): steps[j] is the salience of token
 * (window->c_start + j + 1) — row j predicts the token AFTER the window's j-th
 * token. The final row (j = c_end - c_start - 1) scores the out-of-window next
 * token and is never written. Token g in [window->write_start, window->c_end)
 * is written from steps[g - window->c_start - 1]; only the non-overlapping
 * region [write_start, c_end) used by router.py route() is touched. */
void clsv2_salience_scatter_window(clsv2_salience_signals_t *sig, size_t sig_len,
                                   const clsv2_route_chunk_iter_t *window,
                                   const clsv2_salience_step_t *steps);

/* =========================================================================
 * A5 / A6 / A19 — SiteTable extractors, char<->token mapping, structural mask
 * ========================================================================= */

typedef struct clsv2_site_record {
    char     symbol[128];
    char     kind[32];
    size_t   char_start;   /* UTF-8 codepoint offsets (Python str indices) */
    size_t   char_end;
    uint32_t line_no;
    float    priority;
    bool     is_critical;
} clsv2_site_record_t;

/* SiteTableExtractor.extract(text, language="auto"): lexical + document extractors
 * (Python-AST first pass not ported — see docs/FEEDBACK.md). Returns the number of
 * records written to out_records (capped at cap); reference caps at 4096. */
size_t clsv2_site_extract(const char *utf8_text, size_t text_len,
                          clsv2_site_record_t *out_records, size_t cap);

/* _char_to_tok_span (router.py). offset_starts/offset_ends are optional [L] arrays
 * (offset_index); pass NULL for the proportional / direct fallbacks. */
void clsv2_char_to_tok_span(size_t char_start, size_t char_end, size_t L, size_t txt_len,
                            const int32_t *offset_starts, const int32_t *offset_ends,
                            uint32_t pad_tokens, size_t *out_t0, size_t *out_t1);

/* _detect_structural_noise_char_mask (router.py). out_mask is indexed by codepoint;
 * returns the codepoint count (mask is written only when ncp <= cap). */
size_t clsv2_structural_noise_char_mask(const char *utf8_text, size_t text_len,
                                        uint8_t *out_mask, size_t cap);

/* route()'s struct_noise_tok projection (offset index or proportional fallback). */
void clsv2_structural_noise_token_mask(const uint8_t *char_mask, size_t txt_len, size_t L,
                                       const int32_t *offset_starts, const int32_t *offset_ends,
                                       uint8_t *out_tok_mask);

/* Per-token local_spike (4.2 on UUID/hex literal spans; source bytes required). */
void clsv2_compute_local_spike(const uint8_t *src_bytes, size_t raw_len, size_t L,
                               const int32_t *offset_starts, const int32_t *offset_ends,
                               float *out_local_spike);

size_t clsv2_utf8_cp_len(const char *utf8_text, size_t text_len);
int clsv2_peak_symbol(const char *utf8_text, size_t text_len, size_t c0, size_t c1,
                      char *out, size_t cap);
void clsv2_compute_window_excess(const float *spike_bits, size_t len, uint32_t w_span, float *out);

/* merge_intrinsic_and_plugin_candidates: plugin spans kept verbatim (order preserved),
 * overlapping intrinsic spans merged with score max+12 / critical OR, rest appended,
 * then sorted by (-score, start_tok), capped at max_total. */
size_t clsv2_merge_candidate_spans(const clsv2_candidate_span_t *intrinsic, size_t n_intr,
                                   const clsv2_candidate_span_t *plugin, size_t n_plugin,
                                   clsv2_candidate_span_t *out, size_t out_cap, size_t max_total);

/* Strictly O(L) flanking ambient information rate via prefix sum. */
clsv2_status_t clsv2_compute_flanking_ambient(const float *rate,
                                              size_t len,
                                              uint32_t flank_inner,
                                              uint32_t flank_outer,
                                              float *out_ambient);

/* Strictly O(L) centered sliding window sum via prefix sum. */
clsv2_status_t clsv2_sliding_window_sum(const float *vals,
                                        size_t len,
                                        uint32_t window,
                                        float *out_sums);

/* Canonical whole-span symbol (semantic_salience.py:326-336): blake2b(digest_size=6)
 * over little-endian uint32 token ids in [start,end), formatted `<chan>:<12hex>`
 * (or `<chan>@start:end` when tokens == NULL or end <= start). */
void clsv2_canonical_span_symbol(const int32_t *tokens, size_t start, size_t end,
                                 const char *channel, char *out, size_t cap);

/* Extract top candidate spans (macro + micro + fork + violation), expand, merge, dedup. */
size_t clsv2_extract_intrinsic_spans(const int32_t *tokens,
                                     size_t len,
                                     const clsv2_salience_signals_t *sig,
                                     const clsv2_salience_config_t *cfg,
                                     clsv2_candidate_span_t *out_spans,
                                     size_t max_spans);

/* A18: window-excess channel of _build_candidates (router.py:1427-1487).
 * Greedy top peaks of sig->window_excess_bits (noise zeroed) with min_peak =
 * max(12, 0.75 * cfg->min_evict_excess_bits), span [bp-half_w, bp+half_w+(w_span%2)]
 * trimmed of noise edges (dropped if < 4 tokens), coverage suppression by half_w,
 * score = min(155, 75 + 1.2*val), kind = CLSV2_SPAN_SURPRISAL_PEAK ("surprisal_span"),
 * is_critical = val >= 52. Symbol = regex identifier from clsv2_peak_symbol over the
 * mapped text window (offset_mapping if given, else proportional), else "span@t0:t1".
 * Returns spans sorted by (-priority, start). */
size_t clsv2_extract_window_excess_spans(const char *utf8_text, size_t text_len,
                                         const clsv2_salience_signals_t *sig,
                                         const clsv2_salience_config_t *cfg,
                                         const int32_t *offset_starts,
                                         const int32_t *offset_ends,
                                         clsv2_candidate_span_t *out_spans,
                                         size_t max_spans);

/* A5: full _build_candidates plugin channels = SiteTable structural spans (§1) +
 * window-integral excess peaks (§2, suppressing regions covered by secret_assignment /
 * document_id sites), sorted by (-priority, start). */
size_t clsv2_extract_plugin_spans(const char *utf8_text, size_t text_len,
                                  const clsv2_salience_signals_t *sig,
                                  const clsv2_salience_config_t *cfg,
                                  const int32_t *offset_starts,
                                  const int32_t *offset_ends,
                                  clsv2_candidate_span_t *out_spans,
                                  size_t max_spans);

/* =========================================================================
 * Stage 2: Neocortex Fast Weights (>= 90% B, LoRA + AdamW + Trust-Region)
 * ========================================================================= */

typedef struct clsv2_target_spec {
    char     name[64];
    uint32_t d_in;
    uint32_t d_out;
} clsv2_target_spec_t;

typedef struct clsv2_neocortex_plan {
    clsv2_target_spec_t *targets;
    size_t   num_targets;
    uint32_t rank;
    uint64_t budget_bytes;
    uint64_t total_lora_params;
    uint64_t estimated_packed_bytes;
} clsv2_neocortex_plan_t;

clsv2_status_t clsv2_plan_neocortex_budget(const clsv2_target_spec_t *targets,
                                           size_t num_targets,
                                           uint64_t budget_bytes,
                                           uint32_t max_rank,
                                           clsv2_neocortex_plan_t *out_plan);
void clsv2_neocortex_plan_free(clsv2_neocortex_plan_t *plan);

typedef struct clsv2_lora_adapter {
    uint32_t d_in;
    uint32_t d_out;
    uint32_t rank;
    float   *A;   /* [rank, d_in] */
    float   *B;   /* [d_out, rank] */
    float   *mA;  /* AdamW 1st moment for A */
    float   *vA;  /* AdamW 2nd moment for A */
    float   *mB;  /* AdamW 1st moment for B */
    float   *vB;  /* AdamW 2nd moment for B */
    uint64_t step;
} clsv2_lora_adapter_t;

clsv2_status_t clsv2_lora_init(clsv2_lora_adapter_t *ad,
                               uint32_t d_in, uint32_t d_out, uint32_t rank,
                               float init_scale, uint64_t seed);
/* A32: hypernet Delta W_0 init: Gaussian A / sqrt(d_in) and B = normalize(h)*init_scale
 * when h_norm_opt has length d_out (else B = 0). */
clsv2_status_t clsv2_lora_init_hypernet(clsv2_lora_adapter_t *ad,
                                        uint32_t d_in, uint32_t d_out, uint32_t rank,
                                        float init_scale,
                                        const float *h_norm_opt, size_t h_len,
                                        uint64_t seed);
void clsv2_lora_free(clsv2_lora_adapter_t *ad);

/* Reference LoRA output scale: alpha / sqrt(max(rank, 1)).
 * Single source of truth for the scale handed to ttt_step / eval_and_ttt_chunk,
 * to clsv2_lora_clamp_trust_region(), and to clsv2_neocortex_pack_int8().
 * Mirrors neocortex.py: scale = float(lora_alpha) / math.sqrt(max(plan.rank, 1)). */
float clsv2_lora_scale(float lora_alpha, uint32_t rank);

/* y[seq, d_out] += scale * (x[seq, d_in] @ A^T) @ B^T */
clsv2_status_t clsv2_lora_forward_f32(const clsv2_lora_adapter_t *ad,
                                      const float *x, size_t seq_len,
                                      float scale, float *y_inout);

/* Given dy[seq, d_out], accumulate dA[r, d_in], dB[d_out, r], and optional dx[seq, d_in]. */
clsv2_status_t clsv2_lora_backward_f32(const clsv2_lora_adapter_t *ad,
                                       const float *x, const float *dy,
                                       size_t seq_len, float scale,
                                       float *dA_out, float *dB_out,
                                       float *dx_out_opt);

/* Decoupled AdamW step with optional gradient clipping (L2 norm). */
clsv2_status_t clsv2_adamw_step_f32(clsv2_lora_adapter_t *ad,
                                    const float *dA, const float *dB,
                                    float lr, float weight_decay,
                                    float beta1, float beta2, float eps,
                                    float grad_clip);

/* Exact Frobenius norm ||scale * (B @ A)||_F in O(r^2 * (d_in + d_out)) via Gram trace. */
float clsv2_lora_fro_norm(const float *A, const float *B,
                          uint32_t rank, uint32_t d_in, uint32_t d_out,
                          float scale);

/* Symmetrically clamp A and B by sqrt(max_norm / fn) if ||scale * B @ A||_F > max_norm.
 * Returns true if clamped. */
bool clsv2_lora_clamp_trust_region(float *A, float *B,
                                   uint32_t rank, uint32_t d_in, uint32_t d_out,
                                   float scale, float max_norm,
                                   float *out_norm_after);

/* Closed-form Whitened-Coordinate Woodbury LoRA solver (zero backprop):
 * Given N salient token rows Z_in[N, d_in] and target output deltas dY[N, d_out],
 * optional diagonal preconditioner precond_sqrt_opt[d_in], ridge_frac, eta, and
 * trust_region_max_norm:
 * Solves (Z_hat Z_hat^T + alpha I_N) U^T = dY^T via double-precision Cholesky,
 * outputs A_out[N, d_in] = Z_hat * diag(P^{1/2}) and B_out[d_out, N] = eta * U,
 * and applies clsv2_lora_clamp_trust_region(). */
clsv2_status_t clsv2_woodbury_lora_solve(const float *Z_in,
                                         const float *dY,
                                         const float *precond_sqrt_opt,
                                         uint32_t N,
                                         uint32_t d_in,
                                         uint32_t d_out,
                                         float ridge_frac,
                                         float eta,
                                         float trust_region_max_norm,
                                         float *A_out,
                                         float *B_out,
                                         float *out_fro_norm);

/* Unit-mean whitened-coordinate diagonal preconditioner P^{1/2} from anchor activations
 * Z_anchor[N_anc, d_in]:
 *   p0[j] = 1 / (gamma * E[z_j^2] + lambda), p[j] = p0[j] / mean(p0), out[j] = sqrt(p[j]). */
clsv2_status_t clsv2_woodbury_precond_from_activations(const float *Z_anchor,
                                                       uint32_t N_anc,
                                                       uint32_t d_in,
                                                       float gamma,
                                                       float lambda,
                                                       float *out_precond_sqrt);

/* Per-token KV surprisal-gain weights:
 *   s_k = max(0, nll_nokv[k] - nll_kv[k]);
 *   if s_k > min_gain: w_k = sqrt(clip(s_k / 2.0, 0.2, 1.0)), else 0.
 * Returns number of active (non-zero) tokens. */
size_t clsv2_woodbury_gain_weights(const float *nll_nokv,
                                   const float *nll_kv,
                                   size_t len,
                                   float min_gain,
                                   float *out_weights);

/* Exact token-level synaptic-habituation weights (parity with neocortex.py:781-843).
 * w_chunk_opt (optional, length n, NULL = disabled): per-token float reference
 * neo_gate weights aligned to the predicted tokens chunk[1..]. When non-NULL the
 * reference multiplicative path is used: chunk skip when mean(w) < 0.05 or
 * sum(w) < 1e-3; chunk_nll = sum(ce*w) / max(1, sum w); eff_w = w * hab_tok
 * with hab_tok = sigmoid((ce - hab_tok_nll) / 0.25); out_weights = eff_w /
 * max(1, sum eff_w); loss_gate = clip((chunk_nll - hab_skip_nll) / 1.15, 0.05, 1).
 * When w_chunk_opt is NULL the is_noise_opt mask path is used (uniform gate).
 * Returns false if the chunk is skipped (noise gate or chunk_nll < hab_skip_nll);
 * otherwise fills out_weights[0..n), *out_chunk_nll and *out_loss_gate. */
bool clsv2_ttt_chunk_weights_ex(const float *ce_per_tok,
                                const uint8_t *is_noise_opt,
                                const float *w_chunk_opt,
                                size_t n,
                                float hab_skip_nll,
                                float hab_tok_nll,
                                float *out_weights,
                                float *out_chunk_nll,
                                float *out_loss_gate);

/* Wrapper for clsv2_ttt_chunk_weights_ex with w_chunk_opt == NULL. */
bool clsv2_ttt_chunk_weights(const float *ce_per_tok,
                             const uint8_t *is_noise_opt,
                             size_t n,
                             float hab_skip_nll,
                             float hab_tok_nll,
                             float *out_weights,
                             float *out_chunk_nll,
                             float *out_loss_gate);

/* O(C) synaptic-habituation shingle novelty tracker. */
typedef struct clsv2_shingle_set {
    uint64_t *slots;
    uint8_t  *used;
    size_t    capacity; /* power of 2 */
    size_t    count;
} clsv2_shingle_set_t;

clsv2_status_t clsv2_shingle_set_init(clsv2_shingle_set_t *ss, size_t capacity);
void clsv2_shingle_set_free(clsv2_shingle_set_t *ss);
void clsv2_shingle_set_reset(clsv2_shingle_set_t *ss);
float clsv2_chunk_shingle_novelty(const int32_t *tokens, size_t len,
                                  clsv2_shingle_set_t *seen,
                                  uint32_t shingle_len, uint32_t stride);

/* Symmetric INT8 packed Neocortex fast-weight container. */
typedef struct clsv2_packed_neocortex {
    clsv2_neocortex_plan_t plan;
    int8_t  *q_weights; /* concatenated [qA_0, qB_0, qA_1, qB_1, ...] */
    size_t   q_len;
    float   *scales;    /* 2 * num_targets: [sA_i, sB_i * lora_scale] */
    size_t   num_scales;
    bool     is_zero;
} clsv2_packed_neocortex_t;

void clsv2_packed_neocortex_free(clsv2_packed_neocortex_t *pn);
uint64_t clsv2_packed_neocortex_exact_bytes(const clsv2_packed_neocortex_t *pn);
clsv2_status_t clsv2_neocortex_pack_int8(const clsv2_neocortex_plan_t *plan,
                                         const clsv2_lora_adapter_t *adapters,
                                         float lora_scale,
                                         bool is_zero,
                                         clsv2_packed_neocortex_t *out_pn);
/* A25: warm-start unpack: A = qA*scales[2i]; B = qB*scales[2i+1]*inv(lora_scale)*decay. */
clsv2_status_t clsv2_neocortex_unpack_f32(const clsv2_packed_neocortex_t *pn,
                                          clsv2_lora_adapter_t *out_adapters,
                                          float retention_decay,
                                          float lora_scale);
clsv2_status_t clsv2_neocortex_serialize(const clsv2_packed_neocortex_t *pn,
                                         uint8_t *out, size_t cap, size_t *out_len);
clsv2_status_t clsv2_neocortex_deserialize(const uint8_t *data, size_t len,
                                           clsv2_packed_neocortex_t *out_pn);

/* =========================================================================
 * Stage 3: Hippocampus Episodic Store (<= 10% B) + INT4/INT8 KV Cache
 * ========================================================================= */

typedef struct clsv2_qkv_tensor {
    uint8_t *packed;      /* INT4: ceil(rows*cols/2) bytes; INT8: rows*cols bytes */
    size_t   packed_bytes;
    float   *scales;      /* [rows] per-row symmetric scale */
    size_t   rows;
    size_t   cols;
    uint32_t bits;        /* 4 or 8 */
} clsv2_qkv_tensor_t;

clsv2_status_t clsv2_kv_quantize_int4(const float *src, size_t rows, size_t cols,
                                      clsv2_qkv_tensor_t *out);
clsv2_status_t clsv2_kv_dequantize_int4(const clsv2_qkv_tensor_t *qt, float *dst);
clsv2_status_t clsv2_kv_quantize_int8(const float *src, size_t rows, size_t cols,
                                      clsv2_qkv_tensor_t *out);
clsv2_status_t clsv2_kv_dequantize_int8(const clsv2_qkv_tensor_t *qt, float *dst);
void clsv2_qkv_tensor_free(clsv2_qkv_tensor_t *qt);
uint64_t clsv2_qkv_tensor_exact_bytes(const clsv2_qkv_tensor_t *qt);

typedef struct clsv2_packed_hippocampus {
    int32_t *token_ids;
    size_t   num_tokens;
    size_t   token_capacity;
    uint32_t token_byte_width; /* 1 (vocab <= 256) or 4 (A30) */
    clsv2_spill_boundary_t spill;
    float    retained_span_count;   /* reference retained_spans */
    float    evicted_span_count;    /* reference evicted_candidates */
    float    evicted_symbol_count;  /* reference evicted_symbols_tracked */
} clsv2_packed_hippocampus_t;

void clsv2_packed_hippocampus_free(clsv2_packed_hippocampus_t *ph);
/* A28 exact physical bytes: flat token_capacity * width + 4 (valid_len) + spill. */
uint64_t clsv2_packed_hippocampus_exact_bytes(const clsv2_packed_hippocampus_t *ph);
/* Port of HippocampusEpisodicStore.select_and_pack (hippocampus.py:322-460):
 *   is_noise_opt [total_len] Regime-3 mask (A12); fast path non_noise <= token_cap (A40);
 *   early return non_noise == 0 (A38); tail max(16,min(cap//3,round(cap*tail_fraction)))
 *   (A39); max_spans = max(1,max_episodic_spans); coverage skip 0.99 critical / 0.70 normal;
 *   min_len 1 critical / 3 normal; sep_cost; separator 10 if vocab<=256 else 0; tail clamp
 *   assembled[-cap:]; A13 Bloom irreducibility filter (kinds + critical + excess>=max(min_evict,48));
 *   A31 10%-budget hard check. */
clsv2_status_t clsv2_hippocampus_pack_spans(const int32_t *tokens, size_t total_len,
                                            const uint8_t *is_noise_opt,
                                            const clsv2_candidate_span_t *spans,
                                            size_t num_spans,
                                            uint32_t vocab_size,
                                            const clsv2_config_t *cfg,
                                            clsv2_packed_hippocampus_t *out_ph);
/* A23: port of merge_diff_pack (hippocampus.py:484-600). */
clsv2_status_t clsv2_hippocampus_merge_diff_pack(const clsv2_packed_hippocampus_t *base,
                                                 const int32_t *diff_tokens, size_t diff_len,
                                                 const uint8_t *diff_is_noise_opt,
                                                 const clsv2_candidate_span_t *diff_spans,
                                                 size_t num_diff_spans,
                                                 uint32_t vocab_size,
                                                 const clsv2_config_t *cfg,
                                                 clsv2_packed_hippocampus_t *out_ph);
clsv2_status_t clsv2_hippocampus_serialize(const clsv2_packed_hippocampus_t *ph,
                                           uint8_t *out, size_t cap, size_t *out_len);
clsv2_status_t clsv2_hippocampus_deserialize(const uint8_t *data, size_t len,
                                             clsv2_packed_hippocampus_t *out_ph);

typedef struct clsv2_session_kv {
    clsv2_qkv_tensor_t *k_layers;
    clsv2_qkv_tensor_t *v_layers;
    size_t   num_layers;
    size_t   num_tokens;
    uint32_t bits;
    uint64_t prefill_calls; /* == 1 per materialized session */
    /* A35: opaque raw fallback cache snapshot for non-list / recurrent KV state. */
    void    *raw_fallback_cache;
    size_t   raw_fallback_bytes;
    void   (*raw_fallback_free_fn)(void *ctx, void *cache);
    void    *raw_fallback_free_ctx;
} clsv2_session_kv_t;

void clsv2_session_kv_free(clsv2_session_kv_t *skv);
uint64_t clsv2_session_kv_exact_bytes(const clsv2_session_kv_t *skv);

/* =========================================================================
 * Unified Engine & Pluggable Backend ABI (for llama.cpp / ggml integration)
 * ========================================================================= */

typedef struct clsv2_register_meta {
    double total_tokens;
    double noise_shed_ratio;
    double chunks_total;
    double chunks_active;
    double chunks_habituated;
    double trust_region_clamps;
    double peak_fro_norm;
    double prefill_ms;
    double extra_salience_flops;
} clsv2_register_meta_t;

typedef struct clsv2_register {
    clsv2_config_t           config;
    clsv2_packed_neocortex_t neocortex;
    clsv2_packed_hippocampus_t hippocampus;
    char                    *repo_id;
    uint8_t                  repo_id_hash[32];
    uint8_t                  isolation_tag[32];
    clsv2_register_meta_t    meta;
} clsv2_register_t;

typedef struct clsv2_session {
    clsv2_register_t  *reg;     /* borrowed or owned per caller */
    clsv2_session_kv_t kv;
    uint64_t           query_count;
} clsv2_session_t;

typedef struct clsv2_query_result {
    clsv2_spill_decision_t spill;
    float   *logits;         /* optional [vocab_size] if backend provides */
    size_t   vocab_size;
    double   latency_ms;
    bool     used_cached_kv;
} clsv2_query_result_t;

/* Callback interface allowing any LM runtime (llama.cpp, custom C engine, test stub)
 * to plug into libclsv2 without linking PyTorch or exposing internal tensors. */
typedef struct clsv2_backend {
    void *user_ctx;
    uint32_t vocab_size;
    uint32_t num_layers;

    /* Optional: target specs for Neocortex LoRA budget planning. */
    const clsv2_target_spec_t *targets;
    size_t num_targets;

    /* Compute per-token salience steps for tokens[0..len-1].
     * out_steps[i] is the salience of predicting the token that FOLLOWS tokens[i]
     * (tokens[i+1]; for the last row, the token after the slice). This is the same
     * layout router.py produces per window (st[t] scores chunk[t+1]).
     * Implementations should call clsv2_salience_from_logits_row() per token
     * to stay O(1) in logits memory. */
    int (*eval_salience)(void *ctx,
                         const int32_t *tokens, size_t len,
                         const clsv2_salience_config_t *scfg,
                         clsv2_salience_step_t *out_steps);

    /* Optional: run 1 TTT forward+backward step on a single chunk [start..start+len),
     * updating `adapters[0..num_targets-1]` in place with `eff_lr`.
     * w_chunk_opt (optional, length chunk_len-1, may be NULL): per-token float
     * reference neo_gate weights aligned to the predicted tokens chunk[1..]; when
     * non-NULL implementations weight per-token gradients by the normalized gate
     * sum_tok / max(1, sum w); NULL keeps uniform 1/(chunk_len-1) weights. */
    int (*ttt_step)(void *ctx,
                    const int32_t *chunk_tokens, size_t chunk_len,
                    clsv2_lora_adapter_t *adapters, size_t num_targets,
                    float eff_lr, float lora_scale, float weight_decay,
                    float grad_clip, float *out_loss,
                    const float *w_chunk_opt);

    /* Optional fused Stage-1 + Stage-2 single-pass chunk callback.
     * Runs ONE forward pass over chunk_tokens[0..chunk_len) and fills
     * out_steps[0..chunk_len): out_steps[i] is the salience of chunk_tokens[i+1]
     * for i < chunk_len-1; out_steps[chunk_len-1] scores next_token_after_chunk
     * and is never written by the engine. If do_ttt is true (non-noise & novel),
     * it runs habituation-gated TTT on adapters using the exact same logits &
     * hidden states. Sets *out_habituated = true if skipped by chunk_nll < hab_skip_nll.
     * The engine calls this twice per chunk region: once for Stage-1 salience
     * (do_ttt=false, adapters=NULL) and once for TTT (do_ttt=true) — never both
     * in one forward. w_chunk_opt (optional, length chunk_len-1, may be NULL):
     * per-token float reference neo_gate weights aligned to chunk_tokens[1..];
     * NULL on Pass 1, the gate slice on Pass 2. */
    int (*eval_and_ttt_chunk)(void *ctx,
                              const int32_t *chunk_tokens, size_t chunk_len,
                              int32_t next_token_after_chunk,
                              const clsv2_salience_config_t *scfg,
                              clsv2_salience_step_t *out_steps,
                              bool do_ttt,
                              clsv2_lora_adapter_t *adapters, size_t num_targets,
                              float eff_lr, float novelty_scale, float lora_scale,
                              float weight_decay, float grad_clip,
                              float hab_skip_nll, float hab_tok_nll,
                              bool *out_habituated, float *out_loss,
                              const float *w_chunk_opt);

    /* Optional: materialize K/V projections for the bounded Hippocampus tokens
     * into caller-allocated buffers for INT4/INT8 quantization. */
    int (*materialize_kv)(void *ctx,
                          const int32_t *hip_tokens, size_t num_tokens,
                          const clsv2_packed_neocortex_t *neocortex,
                          uint32_t bits,
                          clsv2_session_kv_t *out_kv);

    /* Optional: run one query forward step reusing `session_kv` + `neocortex`. */
    int (*query_step)(void *ctx,
                      const int32_t *query_tokens, size_t num_query,
                      const clsv2_packed_neocortex_t *neocortex,
                      const clsv2_session_kv_t *session_kv,
                      float *out_logits);

    /* A27: optional pooled hidden-state mean for A32 hypernet Delta W_0 init.
     * Called once per Stage-1 route window: writes out_hidden_mean[d_model] =
     * mean(hidden_state[t, :] for t in [local_start, len)) where local_start =
     * pos - c_start (router.py:1110-1118). d_model == 0 or NULL callback disables. */
    int (*eval_hidden_mean)(void *ctx,
                            const int32_t *tokens, size_t len, size_t local_start,
                            float *out_hidden_mean, size_t d_model);
    uint32_t d_model;

    /* A35: raw fallback cache hooks for non-list / recurrent KV models (reference
     * SessionKVCache.raw_fallback_cache). Called by materialize_session when no plain
     * per-layer KV was produced and hippocampus tokens > 0 && session_cache_kv.
     * materialize_raw_fallback returns a query-isolated opaque snapshot (cloned state). */
    int (*materialize_raw_fallback)(void *ctx,
                                    const clsv2_packed_neocortex_t *neocortex,
                                    uint32_t bits,
                                    void **out_cache, size_t *out_bytes);
    void (*free_raw_fallback)(void *ctx, void *cache);
} clsv2_backend_t;

/* Optional diagnostics for parity harnesses (audit §7). Filled by clsv2_prefill_ex
 * when non-NULL: the finalized per-token signals and the extracted candidate spans are
 * MOVED out of the engine (the engine no longer frees them). Release with
 * clsv2_prefill_diag_free(). */
/* Optional prefill inputs (all NULL/0 = token-IDs only):
 *   source_bytes/source_len — raw UTF-8 bytes of the original text (engine.prefill source_text).
 *   offset_starts/offset_ends — optional [len] char offsets of each token (offset_mapping). */
typedef struct clsv2_prefill_opts {
    const uint8_t *source_bytes;
    size_t         source_len;
    const int32_t *offset_starts;
    const int32_t *offset_ends;
} clsv2_prefill_opts_t;

typedef struct clsv2_prefill_diag {
    clsv2_salience_signals_t  sig;        /* moved; free with clsv2_salience_signals_free */
    clsv2_candidate_span_t   *spans;      /* moved; free() */
    size_t                    num_spans;
    size_t                    n_active_chunks;
    float                    *neo_gate;   /* [sig.len] or NULL (filled by A4) */
} clsv2_prefill_diag_t;

void clsv2_prefill_diag_free(clsv2_prefill_diag_t *diag);

clsv2_status_t clsv2_prefill(const clsv2_config_t *cfg,
                             const clsv2_salience_config_t *scfg,
                             const clsv2_backend_t *backend,
                             const int32_t *tokens, size_t len,
                             const char *repo_id,
                             clsv2_register_t *out_reg);

/* Extended prefill (parity with engine.prefill(source_text=...)):
 *   source_bytes/source_len — optional raw UTF-8 bytes that produced `tokens`.
 *     When given: bytes_per_tok = max(1, source_len/len) and emp_bpb is computed over those
 *     bytes (reference `_compute_empirical_bpb` bytes branch).
 *     When NULL/0: bytes_per_tok = 1.0 and emp_bpb uses the reference token-ID fallback
 *     (byte vocab -> zlib/H0 over tokens; BPE vocab -> 1.5 + 6.5*uniq^2).
 *   diag_opt — optional diagnostics output (moved signals/spans), may be NULL. */
clsv2_status_t clsv2_prefill_ex(const clsv2_config_t *cfg,
                                const clsv2_salience_config_t *scfg,
                                const clsv2_backend_t *backend,
                                const int32_t *tokens, size_t len,
                                const char *repo_id,
                                const clsv2_prefill_opts_t *opts,
                                clsv2_prefill_diag_t *diag_opt,
                                clsv2_register_t *out_reg);

clsv2_status_t clsv2_update_diff(const clsv2_config_t *cfg,
                                 const clsv2_salience_config_t *scfg,
                                 const clsv2_backend_t *backend,
                                 clsv2_register_t *reg,
                                 const int32_t *diff_tokens, size_t diff_len);

/* Extended update_diff taking optional source bytes for the diff text (reference passes
 * source_text=diff_text into router.route()). clsv2_update_diff is the NULL-bytes wrapper. */
clsv2_status_t clsv2_update_diff_ex(const clsv2_config_t *cfg,
                                    const clsv2_salience_config_t *scfg,
                                    const clsv2_backend_t *backend,
                                    clsv2_register_t *reg,
                                    const int32_t *diff_tokens, size_t diff_len,
                                    const clsv2_prefill_opts_t *opts);

clsv2_status_t clsv2_materialize_session(const clsv2_backend_t *backend,
                                         clsv2_register_t *reg,
                                         clsv2_session_t *out_session);

clsv2_status_t clsv2_query(const clsv2_backend_t *backend,
                           clsv2_session_t *session,
                           const int32_t *query_tokens, size_t num_query,
                           const char *const *query_symbols, size_t num_symbols,
                           clsv2_query_result_t *out_result);

uint64_t clsv2_register_exact_bytes(const clsv2_register_t *reg);
/* Recompute reg->isolation_tag over the current register contents (after the
 * host replaced reg.neocortex, e.g. per-layer TTT adapters stored by the
 * llama-clsv2 GPU-TTT path). Same key convention as verify_isolation. */
clsv2_status_t clsv2_register_refresh_isolation(clsv2_register_t *reg,
                                                const uint8_t *hmac_key, size_t key_len);

bool clsv2_register_verify_isolation(const clsv2_register_t *reg,
                                     const char *expected_repo_id,
                                     const uint8_t *hmac_key, size_t key_len);
clsv2_status_t clsv2_register_serialize(const clsv2_register_t *reg,
                                        uint8_t *out, size_t cap, size_t *out_len);
clsv2_status_t clsv2_register_deserialize(const uint8_t *data, size_t len,
                                          clsv2_register_t *out_reg);
void clsv2_register_free(clsv2_register_t *reg);
void clsv2_session_free(clsv2_session_t *session);
void clsv2_query_result_free(clsv2_query_result_t *res);

#ifdef __cplusplus
}
#endif

#endif /* CLSV2_H */
