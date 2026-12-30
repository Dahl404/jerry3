/* SPDX-License-Identifier: LicenseRef-MITNC-1.0
 *
 * C11/AArch64-NEON port and Android work for Jerry-3 (Dahl404,
 * github.com/Dahl404), derived from the Hybrid CLS-v2 reference design
 * (github.com/Symbolia-Assurance/hybrid-cls-v2). MITNC-1.0 applies.
 *
 * Stage 1: Ambient Surprisal Router & Pure-Neural Intrinsic Salience (O(L)).
 * Zero regexes, zero AST, zero language lock-in.
 * Uses ARM NEON when compiling on aarch64 for fast logits -> surprisal/entropy/top-K.
 */

#include "clsv2.h"
#include "clsv2_simd.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef CLSV2_HAVE_ZLIB
#include <zlib.h>
#endif

static const float CLSV2_INV_LN2 = 1.44269504088896340736f;

clsv2_salience_config_t clsv2_salience_config_default(void) {
    clsv2_salience_config_t c;
    memset(&c, 0, sizeof(c));
    c.topk = 4u;
    c.bimodal_power = 2.0f;
    c.oligomodal_power = 3.0f;
    c.fork_threshold = 0.42f;
    c.fork_excess_margin = 0.18f;
    c.fork_max_entropy_bits = 3.8f;
    c.fork_min_p2 = 0.10f;
    c.enable_fork_axis = true;

    c.violation_min_surprisal = 4.0f;
    c.violation_entropy_floor = 0.25f;
    c.violation_ratio_threshold = 8.0f;
    c.enable_violation_axis = true;

    c.macro_window = 24u;
    c.micro_window = 6u;
    c.macro_min_bits = 18.0f;
    c.micro_min_bits = 10.0f;
    c.use_cold_start_safe_ambient = true;
    c.cold_start_median_scale = 1.5f;
    c.cold_start_floor_bits = 2.0f;

    c.expand_spike_bits = 1.50f;
    c.expand_fork_floor = 0.38f;
    c.expand_violation_floor = 6.0f;
    c.expand_gap_bridge = 4u;
    c.context_pad_tokens = 3u;
    c.max_span_tokens = 40u;
    c.max_merge_tokens = 64u;
    c.min_span_tokens = 3u;
    c.merge_adjacent_gap = 3u;
    c.dedup_overlap_ratio = 0.45f;

    c.max_macro_peaks = 24u;
    c.max_micro_peaks = 20u;
    c.max_fork_peaks = 20u;
    c.max_violation_peaks = 16u;
    c.max_candidates = 64u;
    c.calibration_entropy_ratio = 0.72f;
    c.noise_temp = 0.35f;
    c.flank_inner = 16u;
    c.flank_outer = 64u;
    c.window_span_bytes = 24u;
    c.min_evict_excess_bits = 18.0f;
    return c;
}

static inline void topk_insert(float topv[CLSV2_MAX_TOPK], uint32_t k, float val) {
    if (val <= topv[k - 1u]) return;
    uint32_t j = k - 1u;
    while (j > 0u && val > topv[j - 1u]) {
        topv[j] = topv[j - 1u];
        --j;
    }
    topv[j] = val;
}

static void finalize_step_from_stats(const float topv[CLSV2_MAX_TOPK],
                                     uint32_t k,
                                     float ent_bits,
                                     float surp_bits,
                                     const clsv2_salience_config_t *cfg,
                                     clsv2_salience_step_t *out) {
    float p1 = topv[0];
    float p2 = (k >= 2u) ? topv[1] : 0.0f;
    float m2 = p1 + p2;
    if (m2 < 0.0f) m2 = 0.0f;
    if (m2 > 1.0f) m2 = 1.0f;

    float mk = 0.0f;
    for (uint32_t i = 0; i < k; ++i) mk += topv[i];
    if (mk < 0.0f) mk = 0.0f;
    if (mk > 1.0f) mk = 1.0f;

    float f_bi = 0.0f;
    if (p2 > 1e-6f) {
        float denom = (m2 > 1e-9f) ? m2 : 1e-9f;
        float q2 = p2 / denom;
        if (q2 < 1e-7f) q2 = 1e-7f;
        if (q2 > 1.0f - 1e-7f) q2 = 1.0f - 1e-7f;
        float h2 = -(q2 * log2f(q2) + (1.0f - q2) * log2f(1.0f - q2));
        f_bi = powf(m2, cfg->bimodal_power) * h2;
    }

    float f_oligo = f_bi;
    if (k > 2u) {
        float denom = (mk > 1e-9f) ? mk : 1e-9f;
        float hk = 0.0f;
        for (uint32_t i = 0; i < k; ++i) {
            float q = topv[i] / denom;
            if (q < 1e-9f) q = 1e-9f;
            hk -= q * log2f(q);
        }
        if (hk < 0.0f) hk = 0.0f;
        float hk_norm = hk / log2f((float)k);
        f_oligo = powf(mk, cfg->oligomodal_power) * hk_norm;
    }

    float raw_fork = (f_bi > f_oligo) ? f_bi : f_oligo;
    if (!(ent_bits <= cfg->fork_max_entropy_bits && p2 >= cfg->fork_min_p2)) {
        raw_fork = 0.0f;
    }

    float excess_s = surp_bits - cfg->violation_min_surprisal;
    if (excess_s < 0.0f) excess_s = 0.0f;
    float ent_floor = (ent_bits > cfg->violation_entropy_floor)
                          ? ent_bits
                          : cfg->violation_entropy_floor;
    float raw_viol = excess_s / ent_floor;

    out->surprisal_bits = surp_bits;
    out->entropy_bits = ent_bits;
    out->top2_mass = m2;
    out->topk_mass = mk;
    out->bimodal_fork = f_bi;
    out->oligomodal_fork = f_oligo;
    out->raw_fork_score = raw_fork;
    out->raw_violation_ratio = raw_viol;
}

clsv2_status_t clsv2_salience_from_logits_row(const float *logits,
                                              size_t vocab_size,
                                              int32_t target_id,
                                              const clsv2_salience_config_t *cfg,
                                              clsv2_salience_step_t *out_step) {
    if (!logits || vocab_size == 0 || !out_step) return CLSV2_ERR_INVALID_ARG;
    clsv2_salience_config_t dcfg = cfg ? *cfg : clsv2_salience_config_default();
    uint32_t k = dcfg.topk;
    if (k < 2u) k = 2u;
    if (k > CLSV2_MAX_TOPK) k = CLSV2_MAX_TOPK;
    if (k > vocab_size) k = (uint32_t)vocab_size;

    /* Pass 1: max logit (portable SIMD: NEON / AVX2 / scalar) */
    float max_l = clsv2_simd_max_f32(logits, vocab_size);
    size_t i = 0;

    /* Pass 2: sum(exp(z - max)), sum(exp(z - max) * (z - max)), and top-K unnormalized exp */
    double sum_e = 0.0;
    double sum_ez = 0.0;
    float top_l[CLSV2_MAX_TOPK];
    for (uint32_t j = 0; j < k; ++j) top_l[j] = -INFINITY;

    for (i = 0; i < vocab_size; ++i) {
        float z = logits[i];
        float diff = z - max_l;
        float e = expf(diff);
        sum_e += (double)e;
        sum_ez += (double)e * (double)diff;
        topk_insert(top_l, k, z);
    }

    double log_z = log(sum_e > 1e-30 ? sum_e : 1e-30);
    double ent_nats = log_z - (sum_ez / (sum_e > 1e-30 ? sum_e : 1e-30));
    if (ent_nats < 0.0) ent_nats = 0.0;
    float ent_bits = (float)(ent_nats * (double)CLSV2_INV_LN2);

    size_t tid = 0;
    if (target_id > 0) {
        tid = (size_t)target_id;
        if (tid >= vocab_size) tid = vocab_size - 1u;
    }
    double lp_t = (double)(logits[tid] - max_l) - log_z;
    float surp_bits = (float)(-lp_t * (double)CLSV2_INV_LN2);
    if (surp_bits < 0.0f) surp_bits = 0.0f;

    float topv[CLSV2_MAX_TOPK];
    for (uint32_t j = 0; j < k; ++j) {
        topv[j] = isfinite(top_l[j]) ? (float)(exp((double)(top_l[j] - max_l) - log_z)) : 0.0f;
    }

    finalize_step_from_stats(topv, k, ent_bits, surp_bits, &dcfg, out_step);
    return CLSV2_OK;
}

clsv2_status_t clsv2_salience_from_probs_row(const float *probs,
                                             size_t vocab_size,
                                             int32_t target_id,
                                             const clsv2_salience_config_t *cfg,
                                             clsv2_salience_step_t *out_step) {
    if (!probs || vocab_size == 0 || !out_step) return CLSV2_ERR_INVALID_ARG;
    clsv2_salience_config_t dcfg = cfg ? *cfg : clsv2_salience_config_default();
    uint32_t k = dcfg.topk;
    if (k < 2u) k = 2u;
    if (k > CLSV2_MAX_TOPK) k = CLSV2_MAX_TOPK;
    if (k > vocab_size) k = (uint32_t)vocab_size;

    float topv[CLSV2_MAX_TOPK];
    for (uint32_t j = 0; j < k; ++j) topv[j] = 0.0f;

    double ent_nats = 0.0;
    for (size_t i = 0; i < vocab_size; ++i) {
        float p = probs[i];
        float pc = (p > 1e-12f) ? p : 1e-12f;
        ent_nats -= (double)p * log((double)pc);
        topk_insert(topv, k, p);
    }
    if (ent_nats < 0.0) ent_nats = 0.0;
    float ent_bits = (float)(ent_nats * (double)CLSV2_INV_LN2);

    size_t tid = 0;
    if (target_id > 0) {
        tid = (size_t)target_id;
        if (tid >= vocab_size) tid = vocab_size - 1u;
    }
    float pt = probs[tid];
    if (pt < 1e-12f) pt = 1e-12f;
    float surp_bits = -logf(pt) * CLSV2_INV_LN2;
    if (surp_bits < 0.0f) surp_bits = 0.0f;

    finalize_step_from_stats(topv, k, ent_bits, surp_bits, &dcfg, out_step);
    return CLSV2_OK;
}

clsv2_status_t clsv2_salience_signals_alloc(clsv2_salience_signals_t *sig, size_t len) {
    if (!sig) return CLSV2_ERR_INVALID_ARG;
    memset(sig, 0, sizeof(*sig));
    sig->len = len;
    if (len == 0) return CLSV2_OK;

    sig->surprisal_bits    = (float *)calloc(len, sizeof(float));
    sig->entropy_bits      = (float *)calloc(len, sizeof(float));
    sig->top2_mass         = (float *)calloc(len, sizeof(float));
    sig->topk_mass         = (float *)calloc(len, sizeof(float));
    sig->bimodal_fork      = (float *)calloc(len, sizeof(float));
    sig->oligomodal_fork   = (float *)calloc(len, sizeof(float));
    sig->fork_score        = (float *)calloc(len, sizeof(float));
    sig->violation_ratio   = (float *)calloc(len, sizeof(float));
    sig->excess_spike_bits = (float *)calloc(len, sizeof(float));
    sig->macro_excess_bits = (float *)calloc(len, sizeof(float));
    sig->micro_excess_bits = (float *)calloc(len, sizeof(float));
    sig->is_noise          = (uint8_t *)calloc(len, sizeof(uint8_t));
    sig->ambient_bpb       = (float *)calloc(len, sizeof(float));
    sig->neo_gate          = (float *)calloc(len, sizeof(float));
    sig->spike_bits        = (float *)calloc(len, sizeof(float));
    sig->window_excess_bits = (float *)calloc(len, sizeof(float));

    if (!sig->surprisal_bits || !sig->entropy_bits || !sig->top2_mass ||
        !sig->topk_mass || !sig->bimodal_fork || !sig->oligomodal_fork ||
        !sig->fork_score || !sig->violation_ratio || !sig->excess_spike_bits ||
        !sig->macro_excess_bits || !sig->micro_excess_bits || !sig->is_noise ||
        !sig->ambient_bpb || !sig->neo_gate || !sig->spike_bits ||
        !sig->window_excess_bits) {
        clsv2_salience_signals_free(sig);
        return CLSV2_ERR_NOMEM;
    }
    return CLSV2_OK;
}

void clsv2_salience_signals_free(clsv2_salience_signals_t *sig) {
    if (!sig) return;
    free(sig->surprisal_bits);
    free(sig->entropy_bits);
    free(sig->top2_mass);
    free(sig->topk_mass);
    free(sig->bimodal_fork);
    free(sig->oligomodal_fork);
    free(sig->fork_score);
    free(sig->violation_ratio);
    free(sig->excess_spike_bits);
    free(sig->macro_excess_bits);
    free(sig->micro_excess_bits);
    free(sig->is_noise);
    free(sig->ambient_bpb);
    free(sig->neo_gate);
    free(sig->spike_bits);
    free(sig->window_excess_bits);
    free(sig->h_summary);
    memset(sig, 0, sizeof(*sig));
}

static int cmp_float_asc(const void *a, const void *b) {
    float fa = *(const float *)a;
    float fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

static float compute_median(const float *arr, size_t n) {
    if (n == 0) return 0.0f;
    float *tmp = (float *)malloc(n * sizeof(float));
    if (!tmp) return 0.0f;
    memcpy(tmp, arr, n * sizeof(float));
    qsort(tmp, n, sizeof(float), cmp_float_asc);
    /* torch.Tensor.median() = lower middle value for even counts (not averaged). */
    float med = (n % 2u == 1u) ? tmp[n / 2u] : tmp[n / 2u - 1u];
    free(tmp);
    return med;
}

clsv2_status_t clsv2_compute_flanking_ambient(const float *rate,
                                              size_t len,
                                              uint32_t flank_inner,
                                              uint32_t flank_outer,
                                              float *out_ambient) {
    if (!out_ambient) return CLSV2_ERR_INVALID_ARG;
    if (len == 0) return CLSV2_OK;
    if (!rate) return CLSV2_ERR_INVALID_ARG;

    float global_med = compute_median(rate, len);
    if (len < 2u * (size_t)flank_inner) {
        for (size_t i = 0; i < len; ++i) out_ambient[i] = global_med;
        return CLSV2_OK;
    }

    float *csum = (float *)malloc((len + 1u) * sizeof(float));
    if (!csum) return CLSV2_ERR_NOMEM;
    csum[0] = 0.0f;
    for (size_t i = 0; i < len; ++i) csum[i + 1u] = csum[i] + rate[i];

    for (size_t i = 0; i < len; ++i) {
        long li = (long)i;
        long l_lo_i = li - (long)flank_outer; if (l_lo_i < 0) l_lo_i = 0;
        long l_hi_i = li - (long)flank_inner; if (l_hi_i < 0) l_hi_i = 0;
        long l_cnt_i = l_hi_i - l_lo_i;
        float l_mean = (l_cnt_i >= 8) ? (csum[l_hi_i] - csum[l_lo_i]) / (float)l_cnt_i : INFINITY;

        long r_lo_i = li + (long)flank_inner + 1;
        long r_hi_i = li + (long)flank_outer + 1;
        if (r_lo_i > (long)len) r_lo_i = (long)len;
        if (r_hi_i > (long)len) r_hi_i = (long)len;
        long r_cnt_i = r_hi_i - r_lo_i;
        float r_mean = (r_cnt_i >= 8) ? (csum[r_hi_i] - csum[r_lo_i]) / (float)r_cnt_i : INFINITY;

        float best = (l_mean < r_mean) ? l_mean : r_mean;
        out_ambient[i] = isfinite(best) ? best : global_med;
    }

    free(csum);
    return CLSV2_OK;
}

clsv2_status_t clsv2_sliding_window_sum(const float *vals,
                                        size_t len,
                                        uint32_t window,
                                        float *out_sums) {
    if (!out_sums) return CLSV2_ERR_INVALID_ARG;
    if (len == 0) return CLSV2_OK;
    if (!vals) return CLSV2_ERR_INVALID_ARG;

    size_t w = (window < 1u) ? 1u : (size_t)window;
    if (w > len) w = len;

    float *csum = (float *)malloc((len + 1u) * sizeof(float));
    if (!csum) return CLSV2_ERR_NOMEM;
    csum[0] = 0.0f;
    for (size_t i = 0; i < len; ++i) csum[i + 1u] = csum[i] + vals[i];

    size_t half_w = w / 2u;
    size_t n_mid = len - w + 1u;
    for (size_t i = 0; i < half_w; ++i) {
        size_t hi = i + (w - half_w);
        if (hi > len) hi = len;
        out_sums[i] = csum[hi] - csum[0];
    }
    for (size_t i = 0; i < n_mid; ++i) {
        out_sums[half_w + i] = csum[i + w] - csum[i];
    }
    for (size_t i = half_w + n_mid; i < len; ++i) {
        size_t lo = (i > half_w) ? (i - half_w) : 0u;
        out_sums[i] = csum[len] - csum[lo];
    }

    free(csum);
    return CLSV2_OK;
}

float clsv2_shannon_h0_bytes(const uint8_t *data, size_t len) {
    if (!data || len <= 1u) return 0.0f;
    uint32_t counts[256];
    memset(counts, 0, sizeof(counts));
    for (size_t i = 0; i < len; ++i) counts[data[i]] += 1u;
    double inv_n = 1.0 / (double)len;
    double h = 0.0;
    for (int b = 0; b < 256; ++b) {
        if (counts[b] == 0u) continue;
        double p = (double)counts[b] * inv_n;
        h -= p * log2(p);
    }
    return (float)h;
}

/* =========================================================================
 * Empirical bits/byte — parity with router.py _compute_empirical_bpb
 * ========================================================================= */

static int cmp_i32_asc(const void *a, const void *b) {
    int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    return (x > y) - (x < y);
}

static size_t clsv2_count_distinct_i32(const int32_t *v, size_t n) {
    if (n == 0) return 0;
    int32_t *tmp = (int32_t *)malloc(n * sizeof(int32_t));
    if (!tmp) return 0;
    memcpy(tmp, v, n * sizeof(int32_t));
    qsort(tmp, n, sizeof(int32_t), cmp_i32_asc);
    size_t d = 1;
    for (size_t i = 1; i < n; ++i) if (tmp[i] != tmp[i - 1]) ++d;
    free(tmp);
    return d;
}

/* zlib level-1 payload minus the 11-byte framing, floored at 1 (reference:
 * comp_len = max(1, len(zlib.compress(chunk, level=1)) - 11)). 0 when built without zlib. */
static size_t clsv2_comp_len(const uint8_t *buf, size_t n) {
#ifdef CLSV2_HAVE_ZLIB
    uLongf bound = compressBound((uLong)n);
    uint8_t *dst = (uint8_t *)malloc((size_t)bound);
    if (!dst) return 0u;
    uLongf dlen = bound;
    size_t out = 0u;
    if (compress2(dst, &dlen, buf, (uLong)n, 1) == Z_OK) {
        out = ((size_t)dlen > 11u) ? ((size_t)dlen - 11u) : 1u;
    }
    free(dst);
    return out;
#else
    (void)buf; (void)n;
    return 0u;
#endif
}

/* bits/byte for one raw block: clamp(min(8*comp_len/len, H0), 0.2, 8.0);
 * short_block_3 reproduces the source-bytes branch's `c_len < 16 -> 3.0` rule. */
static float clsv2_block_bpb(const uint8_t *buf, size_t n, int short_block_3) {
    if (short_block_3 && n < 16u) return 3.0f;
    double bpb = (double)clsv2_shannon_h0_bytes(buf, n);
    size_t comp = clsv2_comp_len(buf, n);
    if (comp > 0u) {
        double zbpb = 8.0 * (double)comp / (double)(n ? n : 1u);
        if (zbpb < bpb) bpb = zbpb;
    }
    if (bpb < 0.2) bpb = 0.2;
    if (bpb > 8.0) bpb = 8.0;
    return (float)bpb;
}

clsv2_status_t clsv2_compute_empirical_bpb(const uint8_t *source_bytes,
                                           size_t raw_len,
                                           const int32_t *tokens,
                                           size_t num_tokens,
                                           uint32_t block_size,
                                           float *out_emp_bpb) {
    if (!out_emp_bpb) return CLSV2_ERR_INVALID_ARG;
    if (num_tokens == 0) return CLSV2_OK;
    uint32_t bs = (block_size < 16u) ? 512u : block_size;
    memset(out_emp_bpb, 0, num_tokens * sizeof(float));

    if (source_bytes && raw_len > 0) {
        size_t n_blocks = (raw_len + bs - 1u) / bs;
        double scale = (double)raw_len / (double)num_tokens;
        for (size_t bi = 0; bi < n_blocks; ++bi) {
            size_t b0 = bi * (size_t)bs;
            size_t b1 = b0 + (size_t)bs;
            if (b1 > raw_len) b1 = raw_len;
            const uint8_t *chunk = source_bytes + b0;
            size_t clen = b1 - b0;
            if (clen < (size_t)bs && raw_len >= (size_t)bs) {
                chunk = source_bytes + (raw_len - (size_t)bs);
                clen = (size_t)bs;
            }
            float rate = clsv2_block_bpb(chunk, clen, 1);
            long t0 = lrint((double)(bi * (size_t)bs) / scale);
            long t1 = lrint((double)((bi + 1u) * (size_t)bs) / scale);
            if (t0 < 0) t0 = 0;
            if (t1 > (long)num_tokens) t1 = (long)num_tokens;
            for (long t = t0; t < t1; ++t) out_emp_bpb[t] = rate;
        }
        return CLSV2_OK;
    }

    if (!tokens) return CLSV2_ERR_INVALID_ARG;
    size_t n_blocks = (num_tokens + bs - 1u) / bs;
    int32_t max_tok = 0;
    for (size_t i = 0; i < num_tokens; ++i) if (tokens[i] > max_tok) max_tok = tokens[i];
    int byte_vocab = (max_tok < 256);
    uint8_t *scratch = NULL;
    if (byte_vocab) {
        scratch = (uint8_t *)malloc((size_t)bs);
        if (!scratch) return CLSV2_ERR_NOMEM;
    }
    for (size_t bi = 0; bi < n_blocks; ++bi) {
        size_t t0 = bi * (size_t)bs;
        size_t t1 = t0 + (size_t)bs;
        if (t1 > num_tokens) t1 = num_tokens;
        size_t w0 = t0, w1 = t1;
        if (w1 - w0 < (size_t)bs && num_tokens >= (size_t)bs) {
            w0 = num_tokens - (size_t)bs;
            w1 = num_tokens;
        }
        size_t bn = w1 - w0;
        float bpb;
        if (byte_vocab) {
            for (size_t i = 0; i < bn; ++i)
                scratch[i] = (uint8_t)((uint32_t)tokens[w0 + i] & 0xFFu);
            bpb = clsv2_block_bpb(scratch, bn, 0);
        } else {
            size_t distinct = clsv2_count_distinct_i32(tokens + w0, bn);
            double uniq = (bn > 0) ? ((double)distinct / (double)bn) : 0.0;
            bpb = (float)(1.5 + 6.5 * uniq * uniq);
        }
        for (size_t t = t0; t < t1; ++t) out_emp_bpb[t] = bpb;
    }
    free(scratch);
    return CLSV2_OK;
}

clsv2_status_t clsv2_finalize_salience_signals_ex(clsv2_salience_signals_t *sig,
                                                  size_t vocab_size,
                                                  const clsv2_salience_config_t *cfg,
                                                  float tau_noise_bpb,
                                                  float bytes_per_tok,
                                                  const float *emp_bpb_opt,
                                                  const uint8_t *struct_noise_tok_opt,
                                                  const float *local_spike_opt) {
    if (!sig) return CLSV2_ERR_INVALID_ARG;
    size_t L = sig->len;
    if (L == 0) {
        sig->is_calibrated = false;
        return CLSV2_OK;
    }
    clsv2_salience_config_t dcfg = cfg ? *cfg : clsv2_salience_config_default();
    if (dcfg.flank_inner == 0u || dcfg.flank_outer == 0u) return CLSV2_ERR_INVALID_ARG;

    double bpt = (double)bytes_per_tok;
    if (!(bpt >= 1.0)) bpt = 1.0;   /* reference: max(1.0, bytes_per_tok) */

    /* 1-2. model_bpb = surp / bpt; eff_ambient_input = min(model_bpb, emp_bpb) */
    float *rate = (float *)malloc(L * sizeof(float));
    if (!rate) return CLSV2_ERR_NOMEM;
    for (size_t i = 0; i < L; ++i) {
        double mb = (double)sig->surprisal_bits[i] / bpt;
        if (emp_bpb_opt && (double)emp_bpb_opt[i] < mb) mb = (double)emp_bpb_opt[i];
        rate[i] = (float)mb;
    }

    /* 3. flanking ambient of the element-wise min (L < 2*fi handled inside the helper) */
    clsv2_status_t st = clsv2_compute_flanking_ambient(rate, L, dcfg.flank_inner,
                                                       dcfg.flank_outer, sig->ambient_bpb);
    free(rate);
    if (st != CLSV2_OK) return st;

    /* A19 (router.py:1237-1238): boost ambient above tau on sustained structural noise
     * blocks: ambient = max(ambient, tau + 2.0) where struct_noise_tok_opt[i]. */
    if (struct_noise_tok_opt) {
        double boost = (double)tau_noise_bpb + 2.0;
        for (size_t i = 0; i < L; ++i) {
            if (struct_noise_tok_opt[i] && (double)sig->ambient_bpb[i] < boost)
                sig->ambient_bpb[i] = (float)boost;
        }
    }

    /* 4. is_noise = ambient > tau (STRICT >, router.py:1242)
     * A4: neo_gate = sigmoid((tau - ambient) / max(noise_temp, 1e-3)), zeroed where is_noise
     * (router.py:1243-1244). */
    double nt = (double)dcfg.noise_temp;
    if (!(nt >= 1e-3)) nt = 1e-3;
    for (size_t i = 0; i < L; ++i) {
        bool noise = (sig->ambient_bpb[i] > tau_noise_bpb);
        sig->is_noise[i] = noise ? 1u : 0u;
        if (noise) {
            sig->neo_gate[i] = 0.0f;
        } else {
            double z = ((double)tau_noise_bpb - (double)sig->ambient_bpb[i]) / nt;
            sig->neo_gate[i] = (float)(1.0 / (1.0 + exp(-z)));
        }
    }

    /* A16 calibration (router.py:1170 / semantic_salience build_signals_from_per_token):
     * is_calibrated = (max_ent > 0) && (mean(model_bpb) < ratio * log2(max(V,2))). */
    double max_ent = log2((double)(vocab_size > 2u ? vocab_size : 2u));
    double mean_model_bpb = 0.0;
    for (size_t i = 0; i < L; ++i) mean_model_bpb += (double)sig->surprisal_bits[i] / bpt;
    mean_model_bpb /= (double)L;
    sig->is_calibrated = (max_ent > 0.0) &&
                         (mean_model_bpb < (double)dcfg.calibration_entropy_ratio * max_ent);

    /* 5. cold-start-safe baseline cap over non-noise surprisals:
     *    max(floor, cold_start_median_scale * median + 0.5) */
    float *clean_surp = (float *)malloc(L * sizeof(float));
    size_t n_clean = 0;
    if (clean_surp) {
        for (size_t i = 0; i < L; ++i)
            if (!sig->is_noise[i]) clean_surp[n_clean++] = sig->surprisal_bits[i];
    }
    double base_cap = INFINITY;
    if (dcfg.use_cold_start_safe_ambient && n_clean > 0) {
        double med = (double)compute_median(clean_surp, n_clean);
        double cap = (double)dcfg.cold_start_median_scale * med + 0.5;
        if (cap < (double)dcfg.cold_start_floor_bits) cap = (double)dcfg.cold_start_floor_bits;
        base_cap = cap;
    }
    free(clean_surp);

    /* 6. excess = clamp(surp - min(amb * bpt, base_cap), 0); zero on noise.
     *    A10: fork/violation are zeroed on Regime-3 noise AND on uncalibrated models
     *    (semantic_salience.py build_signals_from_per_token: `if is_calibrated: ... else: 0`). */
    for (size_t i = 0; i < L; ++i) {
        if (sig->is_noise[i]) {
            sig->excess_spike_bits[i] = 0.0f;
            sig->fork_score[i] = 0.0f;
            sig->violation_ratio[i] = 0.0f;
        } else {
            double sb = (double)sig->ambient_bpb[i] * bpt;
            if (base_cap < sb) sb = base_cap;
            double exc = (double)sig->surprisal_bits[i] - sb;
            sig->excess_spike_bits[i] = (exc > 0.0) ? (float)exc : 0.0f;
            if (!sig->is_calibrated) {
                sig->fork_score[i] = 0.0f;
                sig->violation_ratio[i] = 0.0f;
            }
        }
    }

    /* 7. macro/micro window sums of excess_spike */
    st = clsv2_sliding_window_sum(sig->excess_spike_bits, L, dcfg.macro_window, sig->macro_excess_bits);
    if (st != CLSV2_OK) return st;
    st = clsv2_sliding_window_sum(sig->excess_spike_bits, L, dcfg.micro_window, sig->micro_excess_bits);
    if (st != CLSV2_OK) return st;

    /* A15 (router.py:1171, 1247-1262): route-level spike bits in bits/byte.
     *   eff_bpb = model_bpb if calibrated else emp_bpb + local_spike
     *   raw_spike = clamp(eff_bpb - ambient, 0); if uncalibrated max(raw_spike, local_spike)
     *   spike_bits = is_noise ? 0 : raw_spike
     *   window_excess = centred window integral of spike_bits over window_span_bytes tokens.
     * local_spike_opt is the per-token 4.2 literal boost (clsv2_compute_local_spike); NULL = 0. */
    for (size_t i = 0; i < L; ++i) {
        double local_sp = local_spike_opt ? (double)local_spike_opt[i] : 0.0;
        double eff_bpb;
        if (sig->is_calibrated) {
            eff_bpb = (double)sig->surprisal_bits[i] / bpt;
        } else {
            double emp_use = emp_bpb_opt ? (double)emp_bpb_opt[i]
                                         : (double)sig->surprisal_bits[i] / bpt;
            eff_bpb = emp_use + local_sp;
        }
        double raw_sp = eff_bpb - (double)sig->ambient_bpb[i];
        if (raw_sp < 0.0) raw_sp = 0.0;
        if (!sig->is_calibrated && local_sp > raw_sp) raw_sp = local_sp;
        sig->spike_bits[i] = sig->is_noise[i] ? 0.0f : (float)raw_sp;
    }
    clsv2_compute_window_excess(sig->spike_bits, L, dcfg.window_span_bytes,
                                sig->window_excess_bits);

    uint32_t k = (dcfg.topk < 2u) ? 2u : dcfg.topk;
    double topk_ops = (double)(vocab_size > 2u ? vocab_size : 2u) *
                      (double)(ceil(log2((double)(k + 1u))));
    sig->extra_salience_flops = (double)L * (topk_ops + (double)(16u * k + 32u));
    return CLSV2_OK;
}

clsv2_status_t clsv2_finalize_salience_signals(clsv2_salience_signals_t *sig,
                                               size_t vocab_size,
                                               const clsv2_salience_config_t *cfg,
                                               float tau_noise_bpb) {
    return clsv2_finalize_salience_signals_ex(sig, vocab_size, cfg, tau_noise_bpb, 1.0f,
                                              NULL, NULL, NULL);
}

clsv2_status_t clsv2_compute_salience_from_probs(const float *probs,
                                                 const int32_t *targets,
                                                 size_t n,
                                                 size_t vocab_size,
                                                 const clsv2_salience_config_t *cfg,
                                                 float tau_noise_bpb,
                                                 clsv2_salience_signals_t *out_sig) {
    if (!out_sig) return CLSV2_ERR_INVALID_ARG;
    clsv2_status_t st = clsv2_salience_signals_alloc(out_sig, n);
    if (st != CLSV2_OK) return st;
    if (n == 0) return CLSV2_OK;
    if (!probs || !targets || vocab_size == 0) {
        clsv2_salience_signals_free(out_sig);
        return CLSV2_ERR_INVALID_ARG;
    }

    for (size_t i = 0; i < n; ++i) {
        clsv2_salience_step_t step;
        st = clsv2_salience_from_probs_row(probs + i * vocab_size, vocab_size, targets[i], cfg, &step);
        if (st != CLSV2_OK) {
            clsv2_salience_signals_free(out_sig);
            return st;
        }
        out_sig->surprisal_bits[i]  = step.surprisal_bits;
        out_sig->entropy_bits[i]    = step.entropy_bits;
        out_sig->top2_mass[i]       = step.top2_mass;
        out_sig->topk_mass[i]       = step.topk_mass;
        out_sig->bimodal_fork[i]    = step.bimodal_fork;
        out_sig->oligomodal_fork[i] = step.oligomodal_fork;
        out_sig->fork_score[i]      = step.raw_fork_score;
        out_sig->violation_ratio[i] = step.raw_violation_ratio;
    }
    return clsv2_finalize_salience_signals(out_sig, vocab_size, cfg, tau_noise_bpb);
}

/* =========================================================================
 * Peak picking, adaptive expansion, merge & dedup
 * ========================================================================= */

static int cmp_span_prio_desc(const void *a, const void *b) {
    const clsv2_candidate_span_t *x = (const clsv2_candidate_span_t *)a;
    const clsv2_candidate_span_t *y = (const clsv2_candidate_span_t *)b;
    if (x->priority > y->priority) return -1;
    if (x->priority < y->priority) return 1;
    if (x->start < y->start) return -1;
    if (x->start > y->start) return 1;
    return 0;
}

static float compute_quantile(const float *arr, size_t n, float q) {
    if (n == 0) return 0.0f;
    float *tmp = (float *)malloc(n * sizeof(float));
    if (!tmp) return 0.0f;
    memcpy(tmp, arr, n * sizeof(float));
    qsort(tmp, n, sizeof(float), cmp_float_asc);
    double pos = (double)q * (double)(n - 1u);
    size_t lo = (size_t)floor(pos);
    size_t hi = (lo + 1u < n) ? (lo + 1u) : lo;
    double frac = pos - (double)lo;
    float val = (float)((double)tmp[lo] * (1.0 - frac) + (double)tmp[hi] * frac);
    free(tmp);
    return val;
}

/* _canonical_span_symbol (semantic_salience.py:326-336): payload = little-endian
 * uint32 token ids over [start,end); blake2b(digest_size=6) -> `<chan>:<12hex>`.
 * NULL tokens or an empty span yields `<chan>@<start>:<end>`. */
void clsv2_canonical_span_symbol(const int32_t *tokens, size_t start, size_t end,
                                 const char *channel, char *out, size_t cap) {
    if (!out || cap == 0) return;
    const char *ch = (channel && channel[0]) ? channel : "surp";
    if (tokens && end > start) {
        size_t n = end - start;
        uint8_t *payload = (uint8_t *)malloc(n * 4u);
        if (payload) {
            for (size_t i = 0; i < n; ++i) {
                uint32_t v = (uint32_t)tokens[start + i];
                payload[i * 4u + 0u] = (uint8_t)(v & 0xFFu);
                payload[i * 4u + 1u] = (uint8_t)((v >> 8) & 0xFFu);
                payload[i * 4u + 2u] = (uint8_t)((v >> 16) & 0xFFu);
                payload[i * 4u + 3u] = (uint8_t)((v >> 24) & 0xFFu);
            }
            uint8_t dig[6];
            clsv2_blake2b(payload, n * 4u, dig, 6u);
            free(payload);
            static const char HEX[] = "0123456789abcdef";
            char hex[13];
            for (int b = 0; b < 6; ++b) {
                hex[2 * b] = HEX[dig[b] >> 4];
                hex[2 * b + 1] = HEX[dig[b] & 0x0Fu];
            }
            hex[12] = '\0';
            snprintf(out, cap, "%s:%s", ch, hex);
            return;
        }
    }
    snprintf(out, cap, "%s@%zu:%zu", ch, start, end);
}

/* _adaptive_expand_span (semantic_salience.py:700-750): grow across contiguous
 * active tokens (stopping on noise, bridging gaps <= expand_gap_bridge), split
 * the context pad budget inside max_w, then trim Regime-3 noise edges. */
static void adaptive_expand_span(size_t center, uint32_t core_half,
                                 const uint8_t *active_mask, const uint8_t *is_noise,
                                 size_t L, const clsv2_salience_config_t *cfg,
                                 size_t *out_s, size_t *out_e) {
    size_t max_w = cfg->max_span_tokens;
    size_t bridge = cfg->expand_gap_bridge;
    size_t t0 = (center > core_half) ? (center - core_half) : 0u;
    size_t t1 = center + core_half + 1u;
    if (t1 > L) t1 = L;
    if (t1 < t0) t1 = t0;

    size_t gap = 0;
    size_t best_left = t0;
    size_t cursor = t0;
    while (cursor > 0u) {
        size_t c = cursor - 1u;
        if ((t1 - c) > max_w) break;
        if (is_noise[c]) break;
        if (active_mask[c]) { best_left = c; gap = 0; }
        else { ++gap; if (gap > bridge) break; }
        cursor = c;
    }
    t0 = best_left;

    gap = 0;
    size_t best_right = t1;
    cursor = t1;
    while (cursor < L && (cursor - t0) < max_w) {
        if (is_noise[cursor]) break;
        if (active_mask[cursor]) { best_right = cursor + 1u; gap = 0; }
        else { ++gap; if (gap > bridge) break; }
        ++cursor;
    }
    t1 = best_right;

    size_t pad = cfg->context_pad_tokens;
    size_t width = (t1 > t0) ? (t1 - t0) : 0u;
    size_t room = (max_w > width) ? (max_w - width) : 0u;
    size_t pad_left = (pad < room / 2u) ? pad : (room / 2u);
    size_t rem = room - pad_left;
    size_t pad_right = (pad < rem) ? pad : rem;
    t0 = (t0 > pad_left) ? (t0 - pad_left) : 0u;
    t1 += pad_right;
    if (t1 > L) t1 = L;

    while (t0 < t1 && is_noise[t0]) ++t0;
    while (t1 > t0 && is_noise[t1 - 1u]) --t1;
    *out_s = t0;
    *out_e = t1;
}

/* Masked greedy argmax over channel scores (covered entries act as 0).
 * Ties resolve to the first maximal index (torch.max convention). */
static float greedy_masked_max(const float *scores, const uint8_t *covered,
                               size_t L, size_t *out_bp) {
    float best = covered[0] ? 0.0f : scores[0];
    size_t bp = 0;
    for (size_t i = 1; i < L; ++i) {
        float v = covered[i] ? 0.0f : scores[i];
        if (v > best) { best = v; bp = i; }
    }
    *out_bp = bp;
    return best;
}

static float span_spike_sum(const clsv2_salience_signals_t *sig, size_t t0, size_t t1) {
    float sum = 0.0f;
    for (size_t j = t0; j < t1; ++j) sum += sig->excess_spike_bits[j];
    return sum;
}

static void span_init(clsv2_candidate_span_t *sp, size_t t0, size_t t1,
                      float score, float excess, clsv2_span_kind_t kind,
                      const char *kind_str, bool is_critical,
                      const int32_t *tokens, const char *channel) {
    memset(sp, 0, sizeof(*sp));
    sp->start = t0;
    sp->end = t1;
    sp->priority = score;
    sp->excess_bits = excess;
    sp->kind = kind;
    sp->is_critical = is_critical;
    strncpy(sp->kind_str, kind_str, sizeof(sp->kind_str) - 1u);
    clsv2_canonical_span_symbol(tokens, t0, t1, channel, sp->symbol_key,
                                sizeof(sp->symbol_key));
}

/* Port of MinimalSemanticSalienceExtractor.extract_candidates
 * (semantic_salience.py:764-951), including _adaptive_expand_span and
 * _merge_and_dedup_spans. Channels run in reference order:
 * macro -> violation -> micro -> fork. */
size_t clsv2_extract_intrinsic_spans(const int32_t *tokens,
                                     size_t len,
                                     const clsv2_salience_signals_t *sig,
                                     const clsv2_salience_config_t *cfg,
                                     clsv2_candidate_span_t *out_spans,
                                     size_t max_spans) {
    if (!sig || !out_spans || max_spans == 0 || len == 0 || sig->len == 0) return 0;
    size_t L = (sig->len < len) ? sig->len : len;
    clsv2_salience_config_t dcfg = cfg ? *cfg : clsv2_salience_config_default();

    /* Adaptive anti-fluff fork threshold: max(fork_threshold, p75(non_noise fork) + fork_excess_margin) */
    float fork_p75 = 0.0f;
    float *nn_fork = (float *)malloc(L * sizeof(float));
    if (nn_fork) {
        size_t n_nn = 0;
        for (size_t i = 0; i < L; ++i) {
            if (!sig->is_noise[i]) nn_fork[n_nn++] = sig->fork_score[i];
        }
        if (n_nn >= 4u) fork_p75 = compute_quantile(nn_fork, n_nn, 0.75f);
        free(nn_fork);
    }
    float eff_fork_thr = fork_p75 + dcfg.fork_excess_margin;
    if (eff_fork_thr < dcfg.fork_threshold) eff_fork_thr = dcfg.fork_threshold;
    float active_fork_floor = eff_fork_thr * 0.90f;
    if (active_fork_floor < dcfg.expand_fork_floor) active_fork_floor = dcfg.expand_fork_floor;

    /* Shared active mask union across channels for adaptive expansion. */
    uint8_t *active = (uint8_t *)malloc(L);
    float *ws = (float *)malloc(L * sizeof(float));
    uint8_t *cov = (uint8_t *)malloc(L);
    if (!active || !ws || !cov) { free(active); free(ws); free(cov); return 0; }
    for (size_t i = 0; i < L; ++i) {
        bool a = !sig->is_noise[i] &&
                 (sig->excess_spike_bits[i] >= dcfg.expand_spike_bits ||
                  sig->fork_score[i] >= active_fork_floor ||
                  sig->violation_ratio[i] >= dcfg.expand_violation_floor);
        active[i] = a ? 1u : 0u;
    }

    size_t cap = dcfg.max_macro_peaks + dcfg.max_micro_peaks +
                 dcfg.max_fork_peaks + dcfg.max_violation_peaks + 4u;
    clsv2_candidate_span_t *tmp = (clsv2_candidate_span_t *)calloc(cap, sizeof(*tmp));
    if (!tmp) { free(active); free(ws); free(cov); return 0; }
    size_t count = 0;

    /* --- Channel 1a: macro window-integral excess surprisal --- */
    for (size_t i = 0; i < L; ++i) {
        ws[i] = sig->is_noise[i] ? 0.0f : sig->macro_excess_bits[i];
        cov[i] = sig->is_noise[i];
    }
    {
        uint32_t half = dcfg.macro_window / 3u;
        if (half < 3u) half = 3u;
        if (half > 8u) half = 8u;
        for (uint32_t it = 0; it < dcfg.max_macro_peaks && count < cap; ++it) {
            size_t bp = 0;
            float val = greedy_masked_max(ws, cov, L, &bp);
            if (val < dcfg.macro_min_bits) break;
            size_t t0 = 0, t1 = 0;
            adaptive_expand_span(bp, half, active, sig->is_noise, L, &dcfg, &t0, &t1);
            memset(cov + t0, 1, t1 - t0);
            if (t1 - t0 < dcfg.min_span_tokens) { cov[bp] = 1u; continue; }
            float span_exc = span_spike_sum(sig, t0, t1);
            float mx = (val > span_exc) ? val : span_exc;
            float density = span_exc / (float)((t1 - t0) > 0u ? (t1 - t0) : 1u);
            float cold = (t0 < 16u && density < 3.0f) ? 0.72f : 1.0f;
            float score = (70.0f + mx) * cold;
            span_init(&tmp[count++], t0, t1, score, mx, CLSV2_SPAN_MACRO,
                      "intrinsic_surprisal", mx >= 48.0f, tokens, "surp");
        }
    }

    /* --- Channel 2b: violated-expectation flips --- */
    if (dcfg.enable_violation_axis && sig->is_calibrated) {
        for (size_t i = 0; i < L; ++i) {
            ws[i] = sig->is_noise[i] ? 0.0f : sig->violation_ratio[i];
            cov[i] = sig->is_noise[i];
        }
        for (uint32_t it = 0; it < dcfg.max_violation_peaks && count < cap; ++it) {
            size_t bp = 0;
            float val = greedy_masked_max(ws, cov, L, &bp);
            if (val < dcfg.violation_ratio_threshold) break;
            size_t t0 = 0, t1 = 0;
            adaptive_expand_span(bp, 2u, active, sig->is_noise, L, &dcfg, &t0, &t1);
            memset(cov + t0, 1, t1 - t0);
            if (t1 - t0 < dcfg.min_span_tokens) { cov[bp] = 1u; continue; }
            float span_exc = span_spike_sum(sig, t0, t1);
            float score = 90.0f + 18.0f * log2f(1.0f + val) + 0.85f * span_exc;
            float excess = span_exc;
            float surp2 = sig->surprisal_bits[bp] * 2.0f;
            if (surp2 > excess) excess = surp2;
            span_init(&tmp[count++], t0, t1, score, excess, CLSV2_SPAN_VIOLATION,
                      "intrinsic_violation", val >= 12.0f, tokens, "viol");
        }
    }

    /* --- Channel 1b: micro window-integral excess surprisal --- */
    for (size_t i = 0; i < L; ++i) {
        ws[i] = sig->is_noise[i] ? 0.0f : sig->micro_excess_bits[i];
        cov[i] = sig->is_noise[i];
    }
    {
        uint32_t half = dcfg.micro_window / 2u;
        if (half < 2u) half = 2u;
        for (uint32_t it = 0; it < dcfg.max_micro_peaks && count < cap; ++it) {
            size_t bp = 0;
            float val = greedy_masked_max(ws, cov, L, &bp);
            if (val < dcfg.micro_min_bits) break;
            size_t t0 = 0, t1 = 0;
            adaptive_expand_span(bp, half, active, sig->is_noise, L, &dcfg, &t0, &t1);
            memset(cov + t0, 1, t1 - t0);
            if (t1 - t0 < dcfg.min_span_tokens) { cov[bp] = 1u; continue; }
            float span_exc = span_spike_sum(sig, t0, t1);
            float score = 72.0f + 1.8f * val + 0.65f * span_exc;
            float mx = (val > span_exc) ? val : span_exc;
            span_init(&tmp[count++], t0, t1, score, mx, CLSV2_SPAN_MICRO,
                      "intrinsic_surprisal", val >= 22.0f, tokens, "micro");
        }
    }

    /* --- Channel 2a: bimodal / oligomodal closed-set decision forks --- */
    if (dcfg.enable_fork_axis && sig->is_calibrated) {
        float *fex = (float *)malloc(L * sizeof(float));
        float *fwin = (float *)malloc(L * sizeof(float));
        if (fex && fwin) {
            for (size_t i = 0; i < L; ++i) {
                float v = sig->fork_score[i] - eff_fork_thr;
                fex[i] = (v > 0.0f) ? v : 0.0f;
            }
            if (clsv2_sliding_window_sum(fex, L, 8u, fwin) != CLSV2_OK) {
                for (size_t i = 0; i < L; ++i) fwin[i] = 0.0f;
            }
            for (size_t i = 0; i < L; ++i) {
                cov[i] = sig->is_noise[i];
                if (sig->is_noise[i] || sig->fork_score[i] < eff_fork_thr) {
                    ws[i] = 0.0f;
                } else {
                    float mc = sig->micro_excess_bits[i];
                    if (mc > 24.0f) mc = 24.0f;
                    ws[i] = sig->fork_score[i] + 0.50f * fwin[i] + 0.04f * mc;
                }
            }
            for (uint32_t it = 0; it < dcfg.max_fork_peaks && count < cap; ++it) {
                size_t bp = 0;
                float val = greedy_masked_max(ws, cov, L, &bp);
                if (!(val > 0.0f)) break;
                float f_peak = sig->fork_score[bp];
                if (f_peak < eff_fork_thr) { cov[bp] = 1u; continue; }
                size_t t0 = 0, t1 = 0;
                adaptive_expand_span(bp, 2u, active, sig->is_noise, L, &dcfg, &t0, &t1);
                memset(cov + t0, 1, t1 - t0);
                if (t1 - t0 < dcfg.min_span_tokens) { cov[bp] = 1u; continue; }
                float span_exc = span_spike_sum(sig, t0, t1);
                int n_forks = 0;
                for (size_t j = t0; j < t1; ++j)
                    if (sig->fork_score[j] >= eff_fork_thr) ++n_forks;
                int nf_bonus = (n_forks < 5) ? n_forks : 5;
                float score = 82.0f + 42.0f * f_peak + 10.0f * (float)nf_bonus + 0.85f * span_exc;
                float excess = span_exc;
                float f12 = 12.0f * f_peak;
                if (f12 > excess) excess = f12;
                bool crit = (f_peak >= 0.55f) && (n_forks >= 2 || span_exc >= 3.0f);
                span_init(&tmp[count++], t0, t1, score, excess, CLSV2_SPAN_FORK,
                          "intrinsic_fork", crit, tokens, "fork");
            }
        }
        free(fex);
        free(fwin);
    }

    free(active);
    free(ws);
    free(cov);
    if (count == 0) {
        free(tmp);
        return 0;
    }

    /* Exact _merge_and_dedup_spans parity: sort desc by score (tie-break start),
     * merge/dedup by IoU (inter/min_len >= dedup_overlap_ratio) or adjacency,
     * with +14.0 multi-axis bonus when distinct kind strings agree. */
    qsort(tmp, count, sizeof(*tmp), cmp_span_prio_desc);
    clsv2_candidate_span_t *kept = (clsv2_candidate_span_t *)calloc(count, sizeof(*kept));
    if (!kept) { free(tmp); return 0; }
    size_t n_kept = 0;

    for (size_t i = 0; i < count; ++i) {
        const clsv2_candidate_span_t *cur = &tmp[i];
        bool merged_into_existing = false;
        for (size_t k = 0; k < n_kept; ++k) {
            clsv2_candidate_span_t *ex = &kept[k];
            size_t lo_max = (cur->start > ex->start) ? cur->start : ex->start;
            size_t hi_min = (cur->end < ex->end) ? cur->end : ex->end;
            ptrdiff_t inter = (ptrdiff_t)hi_min - (ptrdiff_t)lo_max;
            size_t len_cur = cur->end - cur->start;
            size_t len_ex = ex->end - ex->start;
            size_t min_len = (len_cur < len_ex) ? len_cur : len_ex;
            if (min_len == 0) min_len = 1;
            bool is_heavy_overlap = (inter > 0) &&
                ((float)inter / (float)min_len >= dcfg.dedup_overlap_ratio);
            bool is_adjacent = (cur->start <= ex->end + dcfg.merge_adjacent_gap) &&
                               (ex->start <= cur->end + dcfg.merge_adjacent_gap);

            if (is_heavy_overlap || is_adjacent) {
                size_t new_start = (ex->start < cur->start) ? ex->start : cur->start;
                size_t new_end = (ex->end > cur->end) ? ex->end : cur->end;
                float multi_axis_bonus = (strcmp(cur->kind_str, ex->kind_str) != 0) ? 14.0f : 0.0f;
                if ((new_end - new_start) <= dcfg.max_merge_tokens) {
                    ex->start = new_start;
                    ex->end = new_end;
                    ex->priority += multi_axis_bonus;
                    if (cur->excess_bits > ex->excess_bits) ex->excess_bits = cur->excess_bits;
                    ex->is_critical = ex->is_critical || cur->is_critical;
                    clsv2_canonical_span_symbol(tokens, ex->start, ex->end, ex->kind_str,
                                                ex->symbol_key, sizeof(ex->symbol_key));
                    merged_into_existing = true;
                    break;
                } else if (is_heavy_overlap) {
                    ex->priority += multi_axis_bonus;
                    if (cur->excess_bits > ex->excess_bits) ex->excess_bits = cur->excess_bits;
                    ex->is_critical = ex->is_critical || cur->is_critical;
                    merged_into_existing = true;
                    break;
                }
            }
        }
        if (!merged_into_existing) {
            kept[n_kept++] = *cur;
        }
    }

    qsort(kept, n_kept, sizeof(*kept), cmp_span_prio_desc);
    size_t keep = n_kept;
    if (keep > dcfg.max_candidates) keep = dcfg.max_candidates;
    if (keep > max_spans) keep = max_spans;
    memcpy(out_spans, kept, keep * sizeof(*kept));
    free(kept);
    free(tmp);
    return keep;
}

/* A18 window-excess channel (router.py _build_candidates lines 1427-1487). */
static int cmp_window_span(const void *a, const void *b) {
    const clsv2_candidate_span_t *x = (const clsv2_candidate_span_t *)a;
    const clsv2_candidate_span_t *y = (const clsv2_candidate_span_t *)b;
    if (x->priority > y->priority) return -1;
    if (x->priority < y->priority) return 1;
    if (x->start < y->start) return -1;
    if (x->start > y->start) return 1;
    return 0;
}

/* Shared window-excess peak loop of router.py _build_candidates §2.
 * `covered_seed` (optional [L]) pre-suppresses regions already covered by
 * high-priority secret/document ID site spans (A5). */
static size_t extract_window_spans_impl(const char *utf8_text, size_t text_len,
                                        const clsv2_salience_signals_t *sig,
                                        const clsv2_salience_config_t *cfg,
                                        const int32_t *offset_starts,
                                        const int32_t *offset_ends,
                                        const uint8_t *covered_seed,
                                        bool do_sort,
                                        clsv2_candidate_span_t *out_spans,
                                        size_t max_spans) {
    if (!sig || !out_spans || max_spans == 0 || sig->len == 0) return 0;
    if (!sig->window_excess_bits || !sig->is_noise) return 0;
    size_t L = sig->len;
    clsv2_salience_config_t dcfg = cfg ? *cfg : clsv2_salience_config_default();

    size_t txt_len = (utf8_text && text_len > 0) ? clsv2_utf8_cp_len(utf8_text, text_len) : 0;
    double scale = (txt_len > 0) ? ((double)txt_len / (double)L) : 1.0;

    size_t capL = L;
    size_t ws = (size_t)dcfg.window_span_bytes;
    size_t w_span = (ws < capL) ? ws : capL;
    if (w_span < 4u) w_span = 4u;
    size_t half_w = w_span / 2u;
    if (half_w < 8u) half_w = 8u;

    double min_peak = (double)dcfg.min_evict_excess_bits * 0.75;
    if (min_peak < 12.0) min_peak = 12.0;

    float *win = (float *)malloc(L * sizeof(float));
    uint8_t *covered = (uint8_t *)calloc(L, 1);
    if (!win || !covered) { free(win); free(covered); return 0; }
    for (size_t i = 0; i < L; ++i)
        win[i] = sig->is_noise[i] ? 0.0f : sig->window_excess_bits[i];
    if (covered_seed) memcpy(covered, covered_seed, L);

    size_t count = 0;
    for (int peak_idx = 0; peak_idx < 64 && count < max_spans; ++peak_idx) {
        float best = 0.0f;
        size_t bp = 0;
        for (size_t i = 0; i < L; ++i) {
            float v = covered[i] ? 0.0f : win[i];
            if (v > best) { best = v; bp = i; }   /* first max (torch.max tie-break) */
        }
        if ((double)best < min_peak) break;
        size_t t0 = (bp > half_w) ? (bp - half_w) : 0u;
        size_t t1 = bp + half_w + (w_span % 2u);
        if (t1 > L) t1 = L;
        while (t0 < t1 && sig->is_noise[t0]) ++t0;
        while (t1 > t0 && sig->is_noise[t1 - 1u]) --t1;
        if (t1 - t0 < 4u) { covered[bp] = 1u; continue; }
        size_t cov0 = (t0 > half_w) ? (t0 - half_w) : 0u;
        size_t cov1 = t1 + half_w;
        if (cov1 > L) cov1 = L;
        if (cov0 < cov1) memset(covered + cov0, 1, cov1 - cov0);

        char sym[128];
        int got_sym = 0;
        if (utf8_text && txt_len > 0) {
            size_t c0 = 0, c1 = 0;
            if (offset_starts && offset_ends) {
                long long os = (long long)offset_starts[t0];
                c0 = (os > 16) ? (size_t)(os - 16) : 0u;
                if (c0 > txt_len) c0 = txt_len;
                size_t last = (t1 - 1u > t0) ? (t1 - 1u) : t0;
                if (last >= L) last = L - 1u;
                long long oe = (long long)offset_ends[last] + 8;
                if (oe < 0) oe = 0;
                c1 = (oe > (long long)txt_len) ? txt_len : (size_t)oe;
            } else {
                double v0 = (double)t0 * scale;
                c0 = (v0 > 16.0) ? (size_t)(v0 - 16.0) : 0u;
                if (c0 > txt_len) c0 = txt_len;
                double v1 = (double)t1 * scale + 8.0;
                c1 = (v1 > (double)txt_len) ? txt_len : (size_t)v1;
            }
            if (c1 > c0)
                got_sym = clsv2_peak_symbol(utf8_text, text_len, c0, c1, sym, sizeof(sym));
        }
        if (!got_sym) snprintf(sym, sizeof(sym), "span@%zu:%zu", t0, t1);

        clsv2_candidate_span_t *sp = &out_spans[count++];
        memset(sp, 0, sizeof(*sp));
        sp->start = t0;
        sp->end = t1;
        double score = 75.0 + 1.2 * (double)best;
        if (score > 155.0) score = 155.0;
        sp->priority = (float)score;
        sp->excess_bits = best;
        sp->kind = CLSV2_SPAN_SURPRISAL_PEAK;
        sp->is_critical = (best >= 52.0f);
        memcpy(sp->kind_str, "surprisal_span", 15);
        strncpy(sp->symbol_key, sym, sizeof(sp->symbol_key) - 1u);
    }
    free(win);
    free(covered);
    if (do_sort && count > 1u) qsort(out_spans, count, sizeof(*out_spans), cmp_window_span);
    return count;
}

size_t clsv2_extract_window_excess_spans(const char *utf8_text, size_t text_len,
                                         const clsv2_salience_signals_t *sig,
                                         const clsv2_salience_config_t *cfg,
                                         const int32_t *offset_starts,
                                         const int32_t *offset_ends,
                                         clsv2_candidate_span_t *out_spans,
                                         size_t max_spans) {
    return extract_window_spans_impl(utf8_text, text_len, sig, cfg, offset_starts, offset_ends,
                                     NULL, true, out_spans, max_spans);
}

/* A5: full router.py _build_candidates plugin channels (sections 1 + 2):
 *   §1 SiteTable structural spans (clsv2_site_extract mapped through
 *      clsv2_char_to_tok_span with pad_tokens=1 when offsets are present, width cap,
 *      >50% Regime-3 noise skip, kind-specific excess/score floors, critical flag);
 *   §2 window-integral excess peaks, pre-suppressing regions covered by
 *      secret_assignment / document_id site spans.
 * Final sort mirrors Python `candidates.sort(key=lambda c: (-c.score, c.start_tok))`. */
size_t clsv2_extract_plugin_spans(const char *utf8_text, size_t text_len,
                                  const clsv2_salience_signals_t *sig,
                                  const clsv2_salience_config_t *cfg,
                                  const int32_t *offset_starts,
                                  const int32_t *offset_ends,
                                  clsv2_candidate_span_t *out_spans,
                                  size_t max_spans) {
    if (!sig || !out_spans || max_spans == 0 || sig->len == 0) return 0;
    size_t L = sig->len;
    clsv2_salience_config_t dcfg = cfg ? *cfg : clsv2_salience_config_default();
    if (!utf8_text || text_len == 0) {
        return extract_window_spans_impl(utf8_text, text_len, sig, cfg, offset_starts,
                                         offset_ends, NULL, true, out_spans, max_spans);
    }
    size_t txt_len = clsv2_utf8_cp_len(utf8_text, text_len);
    size_t ws = (size_t)dcfg.window_span_bytes;
    size_t w_span = (ws < (L > 0u ? L : 1u)) ? ws : (L > 0u ? L : 1u);
    if (w_span < 4u) w_span = 4u;
    bool have_offsets = (offset_starts != NULL && offset_ends != NULL);

    size_t count = 0;
    const size_t site_cap = 4096u;
    clsv2_site_record_t *sites = (clsv2_site_record_t *)calloc(site_cap, sizeof(*sites));
    size_t n_sites = 0;
    if (sites) {
        n_sites = clsv2_site_extract(utf8_text, text_len, sites, site_cap);
        for (size_t i = 0; i < n_sites && count < max_spans; ++i) {
            const clsv2_site_record_t *rec = &sites[i];
            size_t t0 = 0, t1 = 0;
            clsv2_char_to_tok_span(rec->char_start, rec->char_end, L, txt_len,
                                   offset_starts, offset_ends,
                                   have_offsets ? 1u : 0u, &t0, &t1);
            if (t1 < t0) t1 = t0;
            bool is_secret = strcmp(rec->kind, "secret_assignment") == 0;
            bool is_docid = strcmp(rec->kind, "document_id") == 0;
            bool is_auth = strcmp(rec->kind, "auth_guard") == 0;
            bool is_constraint = strcmp(rec->kind, "constraint_clause") == 0;
            bool is_sig = strcmp(rec->kind, "signature") == 0;
            size_t max_span_toks = (is_secret || is_auth || is_sig || is_docid || is_constraint)
                                       ? (w_span * 4u > 128u ? w_span * 4u : 128u)
                                       : (w_span * 3u > 80u ? w_span * 3u : 80u);
            if (t1 - t0 > max_span_toks) t1 = t0 + max_span_toks;
            /* Skip if > 50% of the span is Regime-3 shed noise. */
            if (t1 > t0) {
                size_t n_noise = 0;
                for (size_t j = t0; j < t1; ++j) if (sig->is_noise[j]) ++n_noise;
                if ((double)n_noise / (double)(t1 - t0) > 0.50) continue;
            }
            double span_excess = 0.0;
            for (size_t j = t0; j < t1; ++j) span_excess += (double)sig->spike_bits[j];
            if (is_secret || is_docid) {
                if (span_excess < 56.0) span_excess = 56.0;
            } else if (is_auth || is_constraint || rec->is_critical) {
                if (span_excess < 24.0) span_excess = 24.0;
            }
            bool is_crit = rec->is_critical || is_secret || is_auth || is_docid || is_constraint;
            double score = (double)rec->priority + 1.5 * span_excess;
            if (is_secret || is_docid) {
                if (score < 200.0 + span_excess) score = 200.0 + span_excess;
            } else if (is_crit) {
                if (score < 165.0 + span_excess) score = 165.0 + span_excess;
            }
            clsv2_candidate_span_t *sp = &out_spans[count++];
            memset(sp, 0, sizeof(*sp));
            sp->start = t0;
            sp->end = t1;
            sp->priority = (float)score;
            sp->excess_bits = (float)span_excess;
            sp->kind = CLSV2_SPAN_PLUGIN;
            sp->is_critical = is_crit;
            strncpy(sp->kind_str, rec->kind, sizeof(sp->kind_str) - 1u);
            strncpy(sp->symbol_key, rec->symbol, sizeof(sp->symbol_key) - 1u);
        }
        free(sites);
    }

    /* §2 covered seed: secret_assignment / document_id site spans. */
    uint8_t *covered = (uint8_t *)calloc(L, 1);
    if (covered) {
        for (size_t i = 0; i < count; ++i) {
            if (strcmp(out_spans[i].kind_str, "secret_assignment") == 0 ||
                strcmp(out_spans[i].kind_str, "document_id") == 0) {
                for (size_t j = out_spans[i].start;
                     j < out_spans[i].end && j < L; ++j) covered[j] = 1u;
            }
        }
    }
    size_t room = (max_spans > count) ? (max_spans - count) : 0u;
    if (room > 0) {
        count += extract_window_spans_impl(utf8_text, text_len, sig, cfg, offset_starts,
                                           offset_ends, covered, false,
                                           out_spans + count, room);
    }
    free(covered);
    if (count > 1u) qsort(out_spans, count, sizeof(*out_spans), cmp_span_prio_desc);
    return count;
}

/* =========================================================================
 * Reference chunk geometry (router.py route()) — shared chunk iterator.
 * ========================================================================= */

size_t clsv2_route_chunk_size(uint32_t chunk_size) {
    return (chunk_size >= 16u) ? (size_t)chunk_size : 16u;
}

size_t clsv2_route_chunk_overlap(uint32_t chunk_size, uint32_t chunk_overlap) {
    size_t csz = clsv2_route_chunk_size(chunk_size);
    size_t ov = (size_t)chunk_overlap;
    if (ov > csz / 2u) ov = csz / 2u;
    return ov;
}

void clsv2_route_chunk_iter_init(clsv2_route_chunk_iter_t *it,
                                 uint32_t chunk_size, uint32_t chunk_overlap, size_t len) {
    if (!it) return;
    memset(it, 0, sizeof(*it));
    it->len = len;
    it->chunk_size = clsv2_route_chunk_size(chunk_size);
    it->overlap = clsv2_route_chunk_overlap(chunk_size, chunk_overlap);
    it->stride = (it->chunk_size > it->overlap) ? (it->chunk_size - it->overlap) : 1u;
    it->pos = 0;
    it->next_pos = 0;
    it->done = (len == 0);
}

bool clsv2_route_chunk_iter_next(clsv2_route_chunk_iter_t *it) {
    if (!it || it->done) return false;
    size_t pos = it->next_pos;
    size_t c_start = (pos > it->overlap) ? (pos - it->overlap) : 0u;
    size_t c_end = (pos > 0u) ? (pos + it->stride) : it->chunk_size;
    if (c_end > it->len) c_end = it->len;
    if (c_start > c_end) c_start = c_end;
    size_t write_start = (pos > c_start + 1u) ? pos : (c_start + 1u);
    if (write_start > c_end) write_start = c_end;
    it->pos = pos;
    it->c_start = c_start;
    it->c_end = c_end;
    it->write_start = write_start;
    if (c_end >= it->len) it->done = true;
    else it->next_pos = c_end;
    return true;
}

void clsv2_salience_scatter_window(clsv2_salience_signals_t *sig, size_t sig_len,
                                   const clsv2_route_chunk_iter_t *window,
                                   const clsv2_salience_step_t *steps) {
    if (!sig || !window || !steps) return;
    size_t n = (sig->len < sig_len) ? sig->len : sig_len;
    size_t e = (window->c_end < n) ? window->c_end : n;
    size_t g = window->write_start;
    if (g > e) g = e;
    /* Backend convention (A43): steps[j] scores the token after the window's j-th
     * token, i.e. token (c_start + j + 1); so token g reads steps[g - c_start - 1].
     * The last row (j = c_end - c_start - 1) scores the out-of-window next token
     * and is never read (g < e => j < e - c_start - 1). */
    size_t first = window->c_start + 1u;
    if (g < first) g = first;
    for (; g < e; ++g) {
        size_t j = g - first;
        sig->surprisal_bits[g]  = steps[j].surprisal_bits;
        sig->entropy_bits[g]    = steps[j].entropy_bits;
        sig->top2_mass[g]       = steps[j].top2_mass;
        sig->topk_mass[g]       = steps[j].topk_mass;
        sig->bimodal_fork[g]    = steps[j].bimodal_fork;
        sig->oligomodal_fork[g] = steps[j].oligomodal_fork;
        sig->fork_score[g]      = steps[j].raw_fork_score;
        sig->violation_ratio[g] = steps[j].raw_violation_ratio;
    }
}
