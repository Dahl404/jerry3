/* SPDX-License-Identifier: LicenseRef-MITNC-1.0
 *
 * C11/AArch64-NEON port and Android work for Jerry-3 (Dahl404,
 * github.com/Dahl404), derived from the Hybrid CLS-v2 reference design
 * (github.com/Symbolia-Assurance/hybrid-cls-v2). MITNC-1.0 applies.
 *
 * Stage 3: Hippocampus Bounded Episodic Store (<= 10% of B) + INT4/INT8 Session KV Cache.
 */

#include "clsv2.h"
#include "clsv2_simd.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float row_max_abs(const float *row, size_t cols) {
    float max_a = clsv2_simd_max_abs_f32(row, cols);
    return (max_a > 1e-8f) ? max_a : 1e-8f;
}

clsv2_status_t clsv2_kv_quantize_int4(const float *src, size_t rows, size_t cols,
                                      clsv2_qkv_tensor_t *out) {
    if (!out) return CLSV2_ERR_INVALID_ARG;
    memset(out, 0, sizeof(*out));
    if (rows == 0 || cols == 0) return CLSV2_OK;
    if (!src) return CLSV2_ERR_INVALID_ARG;

    size_t total = rows * cols;
    size_t pbytes = (total + 1u) / 2u;
    out->packed = (uint8_t *)calloc(pbytes, 1);
    out->scales = (float *)calloc(rows, sizeof(float));
    if (!out->packed || !out->scales) {
        clsv2_qkv_tensor_free(out);
        return CLSV2_ERR_NOMEM;
    }
    out->packed_bytes = pbytes;
    out->rows = rows;
    out->cols = cols;
    out->bits = 4u;

    for (size_t r = 0; r < rows; ++r) {
        const float *row = src + r * cols;
        float sc = row_max_abs(row, cols) / 7.0f;
        float inv = 1.0f / sc;
        out->scales[r] = sc;
        for (size_t c = 0; c < cols; ++c) {
            float q = roundf(row[c] * inv);
            if (q < -7.0f) q = -7.0f;
            if (q >  7.0f) q =  7.0f;
            uint8_t nib = (uint8_t)((int)q + 7);
            size_t idx = r * cols + c;
            if ((idx & 1u) == 0u) out->packed[idx >> 1] |= (uint8_t)(nib << 4);
            else                  out->packed[idx >> 1] |= (uint8_t)(nib & 0x0Fu);
        }
    }
    return CLSV2_OK;
}

clsv2_status_t clsv2_kv_dequantize_int4(const clsv2_qkv_tensor_t *qt, float *dst) {
    if (!qt || !dst) return CLSV2_ERR_INVALID_ARG;
    if (qt->bits != 4u) return CLSV2_ERR_INVALID_ARG;
    size_t rows = qt->rows, cols = qt->cols;
    for (size_t r = 0; r < rows; ++r) {
        float sc = qt->scales[r];
        float *row = dst + r * cols;
        for (size_t c = 0; c < cols; ++c) {
            size_t idx = r * cols + c;
            uint8_t byte = qt->packed[idx >> 1];
            int nib = ((idx & 1u) == 0u) ? ((byte >> 4) & 0x0Fu) : (byte & 0x0Fu);
            row[c] = (float)(nib - 7) * sc;
        }
    }
    return CLSV2_OK;
}

clsv2_status_t clsv2_kv_quantize_int8(const float *src, size_t rows, size_t cols,
                                      clsv2_qkv_tensor_t *out) {
    if (!out) return CLSV2_ERR_INVALID_ARG;
    memset(out, 0, sizeof(*out));
    if (rows == 0 || cols == 0) return CLSV2_OK;
    if (!src) return CLSV2_ERR_INVALID_ARG;

    size_t total = rows * cols;
    out->packed = (uint8_t *)malloc(total);
    out->scales = (float *)malloc(rows * sizeof(float));
    if (!out->packed || !out->scales) {
        clsv2_qkv_tensor_free(out);
        return CLSV2_ERR_NOMEM;
    }
    out->packed_bytes = total;
    out->rows = rows;
    out->cols = cols;
    out->bits = 8u;

    int8_t *dst = (int8_t *)out->packed;
    for (size_t r = 0; r < rows; ++r) {
        const float *row = src + r * cols;
        float sc = row_max_abs(row, cols) / 127.0f;
        float inv = 1.0f / sc;
        out->scales[r] = sc;
        for (size_t c = 0; c < cols; ++c) {
            float q = roundf(row[c] * inv);
            if (q < -127.0f) q = -127.0f;
            if (q >  127.0f) q =  127.0f;
            dst[r * cols + c] = (int8_t)q;
        }
    }
    return CLSV2_OK;
}

clsv2_status_t clsv2_kv_dequantize_int8(const clsv2_qkv_tensor_t *qt, float *dst) {
    if (!qt || !dst) return CLSV2_ERR_INVALID_ARG;
    if (qt->bits != 8u) return CLSV2_ERR_INVALID_ARG;
    size_t rows = qt->rows, cols = qt->cols;
    const int8_t *src = (const int8_t *)qt->packed;
    for (size_t r = 0; r < rows; ++r) {
        float sc = qt->scales[r];
        float *row = dst + r * cols;
        for (size_t c = 0; c < cols; ++c) {
            row[c] = (float)src[r * cols + c] * sc;
        }
    }
    return CLSV2_OK;
}

void clsv2_qkv_tensor_free(clsv2_qkv_tensor_t *qt) {
    if (!qt) return;
    free(qt->packed);
    free(qt->scales);
    memset(qt, 0, sizeof(*qt));
}

uint64_t clsv2_qkv_tensor_exact_bytes(const clsv2_qkv_tensor_t *qt) {
    if (!qt) return 0;
    return (uint64_t)qt->packed_bytes + (uint64_t)qt->rows * sizeof(float);
}

void clsv2_packed_hippocampus_free(clsv2_packed_hippocampus_t *ph) {
    if (!ph) return;
    free(ph->token_ids);
    clsv2_spill_free(&ph->spill);
    memset(ph, 0, sizeof(*ph));
}

uint64_t clsv2_packed_hippocampus_exact_bytes(const clsv2_packed_hippocampus_t *ph) {
    if (!ph) return 0;
    /* A28: flat fixed-capacity storage (capacity * width) + 4-byte valid_len + spill. */
    return (uint64_t)ph->token_capacity * (uint64_t)ph->token_byte_width +
           4u + clsv2_spill_exact_bytes(&ph->spill);
}

/* A30: element width is 1 for byte vocabularies (<= 256) and 4 otherwise. */
static uint32_t token_width_for_vocab(uint32_t vocab_size) {
    return (vocab_size <= 256u) ? 1u : 4u;
}

/* compute_token_capacity (hippocampus.py:295-300): reserve spill_boundary_bytes (bloom+16)
 * and 4 bytes for valid_len; width 1 or 4; clamp to max_hippocampus_tokens. */
static void hippocampus_capacity_for(const clsv2_config_t *cfg, uint32_t vocab_size,
                                     const clsv2_spill_boundary_t *spill,
                                     size_t *out_cap, uint32_t *out_width) {
    uint32_t width = token_width_for_vocab(vocab_size);
    uint64_t hip_budget = clsv2_config_hippocampus_budget_bytes(cfg);
    uint64_t sb_bytes = spill ? clsv2_spill_exact_bytes(spill)
                              : ((uint64_t)cfg->bloom_bytes + 16u);
    uint64_t fixed_overhead = sb_bytes + 4u;
    uint64_t avail = (hip_budget > fixed_overhead) ? (hip_budget - fixed_overhead) : 0u;
    uint64_t cap64 = avail / (uint64_t)width;
    if (cap64 > cfg->max_hippocampus_tokens) cap64 = cfg->max_hippocampus_tokens;
    *out_cap = (size_t)cap64;
    *out_width = width;
}

static bool hipp_kind_in(const char *kind, const char *const *kinds, size_t n) {
    if (!kind) return false;
    for (size_t i = 0; i < n; ++i) if (strcmp(kind, kinds[i]) == 0) return true;
    return false;
}

static bool hipp_is_irreducible(const clsv2_candidate_span_t *ev, float min_evict) {
    static const char *const KINDS[] = {"secret_assignment", "auth_guard", "constant",
                                        "document_id", "constraint_clause"};
    float high_excess_thresh = (min_evict > 48.0f) ? min_evict : 48.0f;
    return hipp_kind_in(ev->kind_str, KINDS, sizeof(KINDS) / sizeof(KINDS[0])) ||
           ev->is_critical ||
           ev->excess_bits >= high_excess_thresh;
}

clsv2_status_t clsv2_hippocampus_pack_spans(const int32_t *tokens, size_t total_len,
                                            const uint8_t *is_noise_opt,
                                            const clsv2_candidate_span_t *spans,
                                            size_t num_spans,
                                            uint32_t vocab_size,
                                            const clsv2_config_t *cfg,
                                            clsv2_packed_hippocampus_t *out_ph) {
    if (!cfg || !out_ph) return CLSV2_ERR_INVALID_ARG;
    memset(out_ph, 0, sizeof(*out_ph));

    clsv2_status_t st = clsv2_spill_init(
        &out_ph->spill,
        cfg->bloom_bytes,
        cfg->bloom_saturation_threshold,
        cfg->bloom_num_hashes,
        cfg->excess_bits_spill_threshold,
        cfg->noise_dominant_threshold);
    if (st != CLSV2_OK) return st;

    /* reference: spill.set_noise_shed_ratio(profile.noise_shed_ratio) before packing */
    size_t noise_count = 0;
    if (is_noise_opt && total_len > 0) {
        for (size_t i = 0; i < total_len; ++i) if (is_noise_opt[i]) ++noise_count;
    }
    float noise_ratio = (total_len > 0) ? ((float)noise_count / (float)total_len) : 0.0f;
    clsv2_spill_set_noise_shed_ratio(&out_ph->spill, noise_ratio);

    size_t cap = 0;
    uint32_t width = 1u;
    hippocampus_capacity_for(cfg, vocab_size, &out_ph->spill, &cap, &width);
    out_ph->token_byte_width = width;
    out_ph->token_capacity = cap;
    uint64_t hip_budget = clsv2_config_hippocampus_budget_bytes(cfg);

    if (cap > 0) {
        out_ph->token_ids = (int32_t *)calloc(cap, sizeof(int32_t));
        if (!out_ph->token_ids) {
            clsv2_packed_hippocampus_free(out_ph);
            return CLSV2_ERR_NOMEM;
        }
    }

    /* A38: empty input or 100% shed sustained noise -> valid_len = 0, zero evicted symbols. */
    size_t L = total_len;
    size_t non_noise_count = (is_noise_opt && L > 0) ? (L - noise_count) : L;
    if (cap == 0 || L == 0 || !tokens || non_noise_count == 0) {
        out_ph->retained_span_count = 0.0f;
        out_ph->evicted_span_count = 0.0f;
        out_ph->evicted_symbol_count = 0.0f;
        out_ph->num_tokens = 0;
        return CLSV2_OK;
    }

    size_t *nn_idx = (size_t *)malloc(non_noise_count * sizeof(size_t));
    if (!nn_idx) { clsv2_packed_hippocampus_free(out_ph); return CLSV2_ERR_NOMEM; }
    {
        size_t k = 0;
        for (size_t i = 0; i < L; ++i) {
            if (!is_noise_opt || !is_noise_opt[i]) nn_idx[k++] = i;
        }
    }

    /* A40: fast path — all non-noise tokens fit verbatim inside token_cap. */
    if (non_noise_count <= cap) {
        for (size_t i = 0; i < non_noise_count; ++i) out_ph->token_ids[i] = tokens[nn_idx[i]];
        out_ph->num_tokens = non_noise_count;
        out_ph->retained_span_count = (float)num_spans;
        out_ph->evicted_span_count = 0.0f;
        out_ph->evicted_symbol_count = 0.0f;
        free(nn_idx);
        if (clsv2_packed_hippocampus_exact_bytes(out_ph) > hip_budget) {
            clsv2_packed_hippocampus_free(out_ph);
            return CLSV2_ERR_BUFFER_TOO_SMALL;   /* A31 hard invariant */
        }
        return CLSV2_OK;
    }

    /* A39: reserve recency tail = max(16, min(cap//3, round(cap * tail_fraction))).
     * round() matches Python round (half-even). */
    double tf = (double)cap * (double)cfg->tail_fraction;
    size_t rounded = (size_t)llrint(tf);
    size_t target_tail = rounded;
    size_t cap_third = cap / 3u;
    if (target_tail > cap_third) target_tail = cap_third;
    if (target_tail < 16u) target_tail = 16u;
    size_t tail_count = (non_noise_count < target_tail) ? non_noise_count : target_tail;
    size_t tail_first = nn_idx[non_noise_count - tail_count];
    size_t episodic_budget = (cap > tail_count) ? (cap - tail_count) : 0u;

    uint8_t *kept_mask = (uint8_t *)calloc(L, 1);
    uint8_t *used = (uint8_t *)calloc(L, 1);
    if (!kept_mask || !used) {
        free(nn_idx); free(kept_mask); free(used);
        clsv2_packed_hippocampus_free(out_ph);
        return CLSV2_ERR_NOMEM;
    }
    for (size_t i = 0; i < L; ++i) if (is_noise_opt && is_noise_opt[i]) used[i] = 1u;
    for (size_t i = non_noise_count - tail_count; i < non_noise_count; ++i) {
        size_t pos = nn_idx[i];
        kept_mask[pos] = 1u;
        used[pos] = 1u;
    }

    typedef struct { size_t s, e; } sel_span_t;
    size_t max_spans = (cfg->max_episodic_spans > 0u) ? (size_t)cfg->max_episodic_spans : 1u;
    sel_span_t *selected = (sel_span_t *)calloc(max_spans + 1u, sizeof(sel_span_t));
    /* Evicted candidates are stored as indices into `spans` (they are not reallocated). */
    size_t *evicted = (size_t *)calloc(num_spans + 1u, sizeof(size_t));
    if (!selected || !evicted) {
        free(nn_idx); free(kept_mask); free(used); free(selected); free(evicted);
        clsv2_packed_hippocampus_free(out_ph);
        return CLSV2_ERR_NOMEM;
    }
    size_t n_selected = 0, n_evicted = 0;
    size_t remaining = episodic_budget;
    (void)tail_first;   /* tail region is [tail_first, L) in canonical indices */

    for (size_t ci = 0; ci < num_spans; ++ci) {
        const clsv2_candidate_span_t *cand = &spans[ci];
        size_t s_tok = cand->start;
        size_t e_tok = cand->end;
        if (s_tok > L) s_tok = L;
        if (e_tok > L) e_tok = L;
        if (e_tok < s_tok) e_tok = s_tok;
        if (e_tok <= s_tok) continue;

        /* Already covered by recency tail or an already-kept span? */
        double cover_thresh = cand->is_critical ? 0.99 : 0.70;
        size_t kept_in = 0;
        for (size_t j = s_tok; j < e_tok; ++j) if (kept_mask[j]) ++kept_in;
        if (((double)kept_in / (double)(e_tok - s_tok)) >= cover_thresh) continue;

        while (s_tok < e_tok && used[s_tok]) ++s_tok;
        while (e_tok > s_tok && used[e_tok - 1u]) --e_tok;
        size_t span_len = e_tok - s_tok;
        size_t min_len = cand->is_critical ? 1u : 3u;
        if (span_len < min_len) continue;

        size_t sep_cost = (n_selected > 0) ? 1u : 0u;
        size_t needed = span_len + sep_cost;
        if (n_selected < max_spans && needed <= remaining) {
            selected[n_selected].s = s_tok;
            selected[n_selected].e = e_tok;
            ++n_selected;
            for (size_t j = s_tok; j < e_tok; ++j) { used[j] = 1u; kept_mask[j] = 1u; }
            remaining -= needed;
        } else {
            evicted[n_evicted++] = ci;
        }
    }

    /* A13: irreducible / critical evicted whole symbols only into Stage-4 Bloom. */
    size_t evicted_tracked = 0;
    for (size_t ei = 0; ei < n_evicted; ++ei) {
        const clsv2_candidate_span_t *ev = &spans[evicted[ei]];
        if (!hipp_is_irreducible(ev, cfg->min_evict_excess_bits)) continue;
        if (clsv2_spill_add_symbol(&out_ph->spill, ev->symbol_key, ev->excess_bits)) {
            ++evicted_tracked;
        }
    }

    /* Chronological order: selected spans ascending + separator + recency tail. */
    for (size_t i = 1; i < n_selected; ++i) {
        sel_span_t key = selected[i];
        size_t j = i;
        while (j > 0 && selected[j - 1u].s > key.s) { selected[j] = selected[j - 1u]; --j; }
        selected[j] = key;
    }
    int32_t sep_tok = (vocab_size <= 256u) ? 10 : 0;
    size_t asm_cap = cap + n_selected + 2u;
    int32_t *assembled = (int32_t *)malloc(asm_cap * sizeof(int32_t));
    if (!assembled) {
        free(nn_idx); free(kept_mask); free(used); free(selected); free(evicted);
        clsv2_packed_hippocampus_free(out_ph);
        return CLSV2_ERR_NOMEM;
    }
    size_t alen = 0;
    for (size_t i = 0; i < n_selected; ++i) {
        if (i > 0) assembled[alen++] = sep_tok;
        for (size_t j = selected[i].s; j < selected[i].e; ++j) assembled[alen++] = tokens[j];
    }
    if (alen > 0) assembled[alen++] = sep_tok;
    for (size_t i = non_noise_count - tail_count; i < non_noise_count; ++i)
        assembled[alen++] = tokens[nn_idx[i]];
    if (alen > cap) {
        size_t skip = alen - cap;
        memmove(assembled, assembled + skip, cap * sizeof(int32_t));
        alen = cap;
    }
    if (alen > 0) memcpy(out_ph->token_ids, assembled, alen * sizeof(int32_t));
    out_ph->num_tokens = alen;
    out_ph->retained_span_count = (float)n_selected;
    out_ph->evicted_span_count = (float)n_evicted;
    out_ph->evicted_symbol_count = (float)evicted_tracked;

    free(assembled);
    free(nn_idx);
    free(kept_mask);
    free(used);
    free(selected);
    free(evicted);

    /* A31: hard 10%-budget invariant. */
    if (clsv2_packed_hippocampus_exact_bytes(out_ph) > hip_budget) {
        clsv2_packed_hippocampus_free(out_ph);
        return CLSV2_ERR_BUFFER_TOO_SMALL;
    }
    return CLSV2_OK;
}

/* A23: merge_diff_pack — incremental diff merge into an existing hippocampus.
 * Reference hippocampus.py:484-600:
 *   - empty / 100% noise diff leaves base bit-for-bit untouched;
 *   - select_and_pack on the diff; spill boundary merged conservatively
 *     (bitwise-OR bloom + stats[0]/[1] add + saturation fuse);
 *   - when base is populated only critical/high-salience diff candidates may
 *     displace base anchors; non-critical boilerplate never evicts anchors;
 *   - overflow of critical diff spans records `diff_overflow@<n>` in the spill. */
clsv2_status_t clsv2_hippocampus_merge_diff_pack(const clsv2_packed_hippocampus_t *base,
                                                 const int32_t *diff_tokens, size_t diff_len,
                                                 const uint8_t *diff_is_noise_opt,
                                                 const clsv2_candidate_span_t *diff_spans,
                                                 size_t num_diff_spans,
                                                 uint32_t vocab_size,
                                                 const clsv2_config_t *cfg,
                                                 clsv2_packed_hippocampus_t *out_ph) {
    if (!base || !cfg || !out_ph) return CLSV2_ERR_INVALID_ARG;
    memset(out_ph, 0, sizeof(*out_ph));

    clsv2_spill_boundary_t merged_spill;
    memset(&merged_spill, 0, sizeof(merged_spill));
    clsv2_status_t st = clsv2_spill_init(
        &merged_spill, base->spill.bloom_bytes, base->spill.saturation_threshold,
        base->spill.num_hashes, base->spill.excess_bits_threshold,
        base->spill.noise_dominant_threshold);
    if (st != CLSV2_OK) return st;
    if (base->spill.bloom) memcpy(merged_spill.bloom, base->spill.bloom, base->spill.bloom_bytes);
    memcpy(merged_spill.stats, base->spill.stats, sizeof(merged_spill.stats));

    size_t cap = 0;
    uint32_t width = 1u;
    hippocampus_capacity_for(cfg, vocab_size, &merged_spill, &cap, &width);
    uint64_t hip_budget = clsv2_config_hippocampus_budget_bytes(cfg);

    size_t noise_cnt = 0;
    if (diff_is_noise_opt) {
        for (size_t i = 0; i < diff_len; ++i) if (diff_is_noise_opt[i]) ++noise_cnt;
    }
    size_t non_noise = (diff_is_noise_opt && diff_len > 0) ? (diff_len - noise_cnt) : diff_len;

    if (diff_len == 0 || non_noise == 0 || cap == 0 || !diff_tokens) {
        /* Preserve base Hippocampus bit-for-bit (with the cloned merged spill). */
        out_ph->token_capacity = cap;
        out_ph->token_byte_width = width;
        out_ph->spill = merged_spill;
        if (cap > 0) {
            out_ph->token_ids = (int32_t *)calloc(cap, sizeof(int32_t));
            if (!out_ph->token_ids) { clsv2_spill_free(&out_ph->spill); return CLSV2_ERR_NOMEM; }
            size_t copy_n = base->num_tokens;
            if (copy_n > cap) copy_n = cap;
            if (base->token_ids && copy_n > 0)
                memcpy(out_ph->token_ids, base->token_ids, copy_n * sizeof(int32_t));
            out_ph->num_tokens = copy_n;
        }
        out_ph->retained_span_count = 0.0f;
        out_ph->evicted_span_count = 0.0f;
        out_ph->evicted_symbol_count = 0.0f;
        if (clsv2_packed_hippocampus_exact_bytes(out_ph) > hip_budget) {
            clsv2_packed_hippocampus_free(out_ph);
            return CLSV2_ERR_BUFFER_TOO_SMALL;
        }
        return CLSV2_OK;
    }

    clsv2_packed_hippocampus_t diff_packed;
    st = clsv2_hippocampus_pack_spans(diff_tokens, diff_len, diff_is_noise_opt,
                                      diff_spans, num_diff_spans, vocab_size, cfg, &diff_packed);
    if (st != CLSV2_OK) {
        clsv2_spill_free(&merged_spill);
        return st;
    }
    st = clsv2_spill_merge(&merged_spill, &diff_packed.spill);
    if (st != CLSV2_OK) {
        clsv2_spill_free(&merged_spill);
        clsv2_packed_hippocampus_free(&diff_packed);
        return st;
    }

    /* Critical/high-salience diff candidates may displace base anchors. */
    static const char *const CRIT_KINDS[] = {
        "secret_assignment", "auth_guard", "return_literal",
        "branch_predicate", "document_id", "constraint_clause"
    };
    bool has_critical = false;
    for (size_t i = 0; i < num_diff_spans; ++i) {
        if (diff_spans[i].is_critical ||
            hipp_kind_in(diff_spans[i].kind_str, CRIT_KINDS,
                         sizeof(CRIT_KINDS) / sizeof(CRIT_KINDS[0]))) {
            has_critical = true;
            break;
        }
    }

    size_t n_base = base->num_tokens;
    size_t n_diff = diff_packed.num_tokens;
    const int32_t *base_toks = base->token_ids;
    const int32_t *diff_toks = diff_packed.token_ids;
    int32_t sep_tok = (vocab_size <= 256u) ? 10 : 0;

    size_t comb_cap = cap + n_base + n_diff + 4u;
    int32_t *combined = (int32_t *)malloc(comb_cap * sizeof(int32_t));
    if (!combined) {
        clsv2_spill_free(&merged_spill);
        clsv2_packed_hippocampus_free(&diff_packed);
        return CLSV2_ERR_NOMEM;
    }
    size_t clen = 0;
    if (n_base == 0) {
        size_t take = (n_diff < cap) ? n_diff : cap;
        if (diff_toks && take > 0) memcpy(combined, diff_toks, take * sizeof(int32_t));
        clen = take;
    } else if (n_diff == 0) {
        size_t take = (n_base < cap) ? n_base : cap;
        memcpy(combined, base_toks, take * sizeof(int32_t));
        clen = take;
    } else if (n_base + 1u + n_diff <= cap) {
        memcpy(combined, base_toks, n_base * sizeof(int32_t));
        combined[n_base] = sep_tok;
        memcpy(combined + n_base + 1u, diff_toks, n_diff * sizeof(int32_t));
        clen = n_base + 1u + n_diff;
    } else if (!has_critical) {
        size_t free_slots = (cap > n_base + 1u) ? (cap - n_base - 1u) : 0u;
        if (free_slots >= 8u) {
            memcpy(combined, base_toks, n_base * sizeof(int32_t));
            combined[n_base] = sep_tok;
            size_t take = (n_diff < free_slots) ? n_diff : free_slots;
            memcpy(combined + n_base + 1u, diff_toks, take * sizeof(int32_t));
            clen = n_base + 1u + take;
        } else {
            size_t take = (n_base < cap) ? n_base : cap;
            memcpy(combined, base_toks, take * sizeof(int32_t));
            clen = take;
        }
    } else {
        size_t half = cap / 2u;
        size_t max_diff_keep = (half > 32u) ? half : 32u;
        if (max_diff_keep > n_diff) max_diff_keep = n_diff;
        size_t avail_base = (cap > max_diff_keep + 1u) ? (cap - max_diff_keep - 1u) : 0u;
        size_t base_keep = (n_base < avail_base) ? n_base : avail_base;
        if (base_keep > 0) {
            memcpy(combined, base_toks, base_keep * sizeof(int32_t));
            combined[base_keep] = sep_tok;
            memcpy(combined + base_keep + 1u, diff_toks, max_diff_keep * sizeof(int32_t));
            clen = base_keep + 1u + max_diff_keep;
        } else {
            size_t take = (n_diff < cap) ? n_diff : cap;
            memcpy(combined, diff_toks, take * sizeof(int32_t));
            clen = take;
        }
        if (n_diff > max_diff_keep) {
            char sym[64];
            snprintf(sym, sizeof(sym), "diff_overflow@%zu", n_diff);
            clsv2_spill_add_symbol(&merged_spill, sym, cfg->excess_bits_spill_threshold);
        }
    }

    out_ph->token_capacity = cap;
    out_ph->token_byte_width = width;
    out_ph->spill = merged_spill;   /* ownership transferred */
    if (cap > 0) {
        out_ph->token_ids = (int32_t *)calloc(cap, sizeof(int32_t));
        if (!out_ph->token_ids) {
            free(combined);
            clsv2_spill_free(&out_ph->spill);
            clsv2_packed_hippocampus_free(&diff_packed);
            return CLSV2_ERR_NOMEM;
        }
        size_t valid_len = (clen < cap) ? clen : cap;
        if (valid_len > 0) memcpy(out_ph->token_ids, combined, valid_len * sizeof(int32_t));
        out_ph->num_tokens = valid_len;
    }
    out_ph->retained_span_count = diff_packed.retained_span_count;
    out_ph->evicted_span_count = diff_packed.evicted_span_count;
    out_ph->evicted_symbol_count = diff_packed.evicted_symbol_count;

    free(combined);
    clsv2_packed_hippocampus_free(&diff_packed);

    if (clsv2_packed_hippocampus_exact_bytes(out_ph) > hip_budget) {
        clsv2_packed_hippocampus_free(out_ph);
        return CLSV2_ERR_BUFFER_TOO_SMALL;
    }
    return CLSV2_OK;
}

clsv2_status_t clsv2_hippocampus_serialize(const clsv2_packed_hippocampus_t *ph,
                                           uint8_t *out, size_t cap, size_t *out_len) {
    if (!ph || !out_len) return CLSV2_ERR_INVALID_ARG;
    size_t sb_len = 0;
    clsv2_spill_serialize(&ph->spill, NULL, 0, &sb_len);
    uint32_t width = ph->token_byte_width ? ph->token_byte_width : 4u;
    /* A29: width-coded token payload (uint8 for vocab <= 256, int32 LE otherwise) sized
     * to token_capacity; header layout matches hippocampus.py PackedHippocampus.to_bytes
     * (24 B `<IIIIII`); the spill body remains the C-only layout (A42). */
    size_t tok_len = ph->token_capacity * (size_t)width;
    size_t need = 24u + tok_len + sb_len;
    *out_len = need;
    if (!out || cap < need) return CLSV2_ERR_BUFFER_TOO_SMALL;

    uint8_t *p = out;
    uint32_t vals[6];
    vals[0] = (uint32_t)ph->token_capacity;
    vals[1] = (uint32_t)ph->num_tokens;
    vals[2] = width;
    vals[3] = (uint32_t)tok_len;
    vals[4] = (uint32_t)sb_len;
    vals[5] = 0u;
    for (int i = 0; i < 6; ++i) { memcpy(p, &vals[i], 4); p += 4; }
    if (width == 1u) {
        for (size_t i = 0; i < ph->token_capacity; ++i)
            p[i] = ph->token_ids ? (uint8_t)(ph->token_ids[i] & 0xFF) : 0u;
    } else {
        for (size_t i = 0; i < ph->token_capacity; ++i) {
            uint32_t v = ph->token_ids ? (uint32_t)ph->token_ids[i] : 0u;
            p[i * 4u + 0u] = (uint8_t)(v & 0xFFu);
            p[i * 4u + 1u] = (uint8_t)((v >> 8) & 0xFFu);
            p[i * 4u + 2u] = (uint8_t)((v >> 16) & 0xFFu);
            p[i * 4u + 3u] = (uint8_t)((v >> 24) & 0xFFu);
        }
    }
    p += tok_len;
    size_t written = 0;
    return clsv2_spill_serialize(&ph->spill, p, sb_len, &written);
}

clsv2_status_t clsv2_hippocampus_deserialize(const uint8_t *data, size_t len,
                                             clsv2_packed_hippocampus_t *out_ph) {
    if (!data || !out_ph || len < 24u) return CLSV2_ERR_BAD_FORMAT;
    memset(out_ph, 0, sizeof(*out_ph));
    const uint8_t *p = data;
    uint32_t vals[6];
    for (int i = 0; i < 6; ++i) { memcpy(&vals[i], p, 4); p += 4; }
    size_t tcap = (size_t)vals[0];
    size_t ntok = (size_t)vals[1];
    uint32_t width = vals[2];
    size_t tok_len = (size_t)vals[3];
    size_t sb_len = (size_t)vals[4];
    if (width != 1u && width != 4u) return CLSV2_ERR_BAD_FORMAT;
    if (tok_len != tcap * (size_t)width) return CLSV2_ERR_BAD_FORMAT;
    if (ntok > tcap) return CLSV2_ERR_BAD_FORMAT;
    if (len < 24u + tok_len + sb_len) return CLSV2_ERR_BAD_FORMAT;

    out_ph->token_capacity = tcap;
    out_ph->num_tokens = ntok;
    out_ph->token_byte_width = width;
    if (tcap > 0) {
        out_ph->token_ids = (int32_t *)calloc(tcap, sizeof(int32_t));
        if (!out_ph->token_ids) return CLSV2_ERR_NOMEM;
        const uint8_t *tp = p;
        if (width == 1u) {
            for (size_t i = 0; i < tcap; ++i) out_ph->token_ids[i] = (int32_t)tp[i];
        } else {
            for (size_t i = 0; i < tcap; ++i) {
                uint32_t v = (uint32_t)tp[i * 4u] |
                             ((uint32_t)tp[i * 4u + 1u] << 8) |
                             ((uint32_t)tp[i * 4u + 2u] << 16) |
                             ((uint32_t)tp[i * 4u + 3u] << 24);
                out_ph->token_ids[i] = (int32_t)v;
            }
        }
    }
    p += tok_len;
    clsv2_status_t st = clsv2_spill_deserialize(&out_ph->spill, p, sb_len);
    if (st != CLSV2_OK) {
        clsv2_packed_hippocampus_free(out_ph);
        return st;
    }
    return CLSV2_OK;
}

void clsv2_session_kv_free(clsv2_session_kv_t *skv) {
    if (!skv) return;
    if (skv->k_layers) {
        for (size_t i = 0; i < skv->num_layers; ++i) clsv2_qkv_tensor_free(&skv->k_layers[i]);
        free(skv->k_layers);
    }
    if (skv->v_layers) {
        for (size_t i = 0; i < skv->num_layers; ++i) clsv2_qkv_tensor_free(&skv->v_layers[i]);
        free(skv->v_layers);
    }
    if (skv->raw_fallback_cache && skv->raw_fallback_free_fn) {
        skv->raw_fallback_free_fn(skv->raw_fallback_free_ctx, skv->raw_fallback_cache);
    }
    memset(skv, 0, sizeof(*skv));
}

uint64_t clsv2_session_kv_exact_bytes(const clsv2_session_kv_t *skv) {
    if (!skv) return 0;
    uint64_t total = 0;
    for (size_t i = 0; i < skv->num_layers; ++i) {
        if (skv->k_layers) total += clsv2_qkv_tensor_exact_bytes(&skv->k_layers[i]);
        if (skv->v_layers) total += clsv2_qkv_tensor_exact_bytes(&skv->v_layers[i]);
    }
    if (total == 0u && skv->raw_fallback_cache) total = (uint64_t)skv->raw_fallback_bytes;
    return total;
}
