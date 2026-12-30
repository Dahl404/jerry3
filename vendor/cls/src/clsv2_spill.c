/* SPDX-License-Identifier: LicenseRef-MITNC-1.0
 *
 * C11/AArch64-NEON port and Android work for Jerry-3 (Dahl404,
 * github.com/Dahl404), derived from the Hybrid CLS-v2 reference design
 * (github.com/Symbolia-Assurance/hybrid-cls-v2). MITNC-1.0 applies.
 *
 * Stage 4: Calibrated O(1) Whole-Symbol Spill Boundary.
 * Parity-exact with hybrid_cls_v2/spill_boundary.py (BLAKE2b-128 double hashing,
 * whitespace normalization, saturation fuse, bitwise-OR merge, fail-closed evaluate).
 */

#include "clsv2.h"
#include <ctype.h>
#include <stdlib.h>
#include <string.h>

/* A42: normalize without truncation (reference _SYMBOL_CLEAN_RE.sub(" ", strip)).
 * Returns a heap buffer (*out_len bytes, NUL-terminated); caller frees. */
static char *normalize_symbol_alloc(const char *src, size_t *out_len) {
    if (out_len) *out_len = 0;
    if (!src) return NULL;
    size_t n = strlen(src);
    char *dst = (char *)malloc(n + 1u);
    if (!dst) return NULL;
    size_t i = 0, j = 0;
    while (src[i] && isspace((unsigned char)src[i])) ++i;
    bool in_ws = false;
    while (src[i]) {
        if (isspace((unsigned char)src[i])) {
            in_ws = true;
        } else {
            if (in_ws && j > 0) dst[j++] = ' ';
            dst[j++] = src[i];
            in_ws = false;
        }
        ++i;
    }
    dst[j] = '\0';
    if (out_len) *out_len = j;
    return dst;
}

static inline uint64_t rd_le64(const uint8_t *p) {
    return ((uint64_t)p[0])       | ((uint64_t)p[1] << 8)  |
           ((uint64_t)p[2] << 16) | ((uint64_t)p[3] << 24) |
           ((uint64_t)p[4] << 32) | ((uint64_t)p[5] << 40) |
           ((uint64_t)p[6] << 48) | ((uint64_t)p[7] << 56);
}

static void hash_positions(const clsv2_spill_boundary_t *sb,
                           const char *norm, size_t norm_len,
                           uint32_t out_pos[8]) {
    uint8_t digest[16];
    clsv2_blake2b_128((const uint8_t *)norm, norm_len, digest);
    uint64_t h1 = rd_le64(digest);
    uint64_t h2 = rd_le64(digest + 8);
    uint64_t m = (uint64_t)sb->num_bits;
    h2 = (h2 | 1ULL) % m;
    if (h2 == 0) h2 = 1ULL;
    for (uint32_t i = 0; i < sb->num_hashes; ++i) {
        out_pos[i] = (uint32_t)((h1 + (uint64_t)i * h2) % m);
    }
}

static inline bool get_bit(const clsv2_spill_boundary_t *sb, uint32_t idx) {
    return ((sb->bloom[idx >> 3] >> (idx & 7u)) & 1u) != 0;
}

static inline void set_bit(clsv2_spill_boundary_t *sb, uint32_t idx) {
    sb->bloom[idx >> 3] |= (uint8_t)(1u << (idx & 7u));
}

clsv2_status_t clsv2_spill_init(clsv2_spill_boundary_t *sb,
                                uint32_t bloom_bytes,
                                float saturation_threshold,
                                uint32_t num_hashes,
                                float excess_bits_threshold,
                                float noise_dominant_threshold) {
    if (!sb || bloom_bytes < 64u || num_hashes < 2u || num_hashes > 8u) {
        return CLSV2_ERR_INVALID_ARG;
    }
    memset(sb, 0, sizeof(*sb));
    sb->bloom = (uint8_t *)calloc(bloom_bytes, 1);
    if (!sb->bloom) return CLSV2_ERR_NOMEM;
    sb->bloom_bytes = bloom_bytes;
    sb->num_bits = bloom_bytes * 8u;
    sb->num_hashes = num_hashes;
    sb->saturation_threshold = saturation_threshold;
    sb->excess_bits_threshold = excess_bits_threshold;
    sb->noise_dominant_threshold = noise_dominant_threshold;
    return CLSV2_OK;
}

void clsv2_spill_free(clsv2_spill_boundary_t *sb) {
    if (!sb) return;
    free(sb->bloom);
    memset(sb, 0, sizeof(*sb));
}

void clsv2_spill_reset(clsv2_spill_boundary_t *sb) {
    if (!sb || !sb->bloom) return;
    memset(sb->bloom, 0, sb->bloom_bytes);
    memset(sb->stats, 0, sizeof(sb->stats));
}

uint32_t clsv2_spill_popcount(const clsv2_spill_boundary_t *sb) {
    if (!sb || !sb->bloom) return 0;
    uint32_t count = 0;
    for (uint32_t i = 0; i < sb->bloom_bytes; ++i) {
        count += (uint32_t)__builtin_popcount((unsigned int)sb->bloom[i]);
    }
    return count;
}

float clsv2_spill_fill_ratio(const clsv2_spill_boundary_t *sb) {
    if (!sb || sb->num_bits == 0) return 0.0f;
    return (float)clsv2_spill_popcount(sb) / (float)sb->num_bits;
}

bool clsv2_spill_is_saturated(const clsv2_spill_boundary_t *sb) {
    if (!sb) return false;
    return (sb->stats[3] >= 0.5f) || (clsv2_spill_fill_ratio(sb) > sb->saturation_threshold);
}

uint64_t clsv2_spill_exact_bytes(const clsv2_spill_boundary_t *sb) {
    if (!sb) return 0;
    return (uint64_t)sb->bloom_bytes + 16u;
}

static bool contains_norm(const clsv2_spill_boundary_t *sb, const char *norm, size_t norm_len) {
    if (norm_len == 0 || !sb->bloom) return false;
    if (sb->stats[0] <= 0.0f) {
        bool any = false;
        for (uint32_t i = 0; i < sb->bloom_bytes; ++i) {
            if (sb->bloom[i] != 0) { any = true; break; }
        }
        if (!any) return false;
    }
    uint32_t pos[8];
    hash_positions(sb, norm, norm_len, pos);
    for (uint32_t i = 0; i < sb->num_hashes; ++i) {
        if (!get_bit(sb, pos[i])) return false;
    }
    return true;
}

bool clsv2_spill_contains_symbol(const clsv2_spill_boundary_t *sb, const char *symbol) {
    if (!sb || !symbol) return false;
    size_t n = 0;
    char *norm = normalize_symbol_alloc(symbol, &n);
    if (!norm) return false;
    bool hit = contains_norm(sb, norm, n);
    free(norm);
    return hit;
}

bool clsv2_spill_add_symbol(clsv2_spill_boundary_t *sb, const char *symbol, float excess_bits) {
    if (!sb || !sb->bloom || !symbol) return false;
    size_t n = 0;
    char *norm = normalize_symbol_alloc(symbol, &n);
    if (!norm) return false;
    if (n == 0) { free(norm); return false; }
    bool existed = contains_norm(sb, norm, n);
    uint32_t pos[8];
    hash_positions(sb, norm, n, pos);
    free(norm);
    for (uint32_t i = 0; i < sb->num_hashes; ++i) {
        set_bit(sb, pos[i]);
    }
    if (!existed) sb->stats[0] += 1.0f;
    if (excess_bits > 0.0f) sb->stats[1] += excess_bits;
    if (clsv2_spill_fill_ratio(sb) > sb->saturation_threshold) sb->stats[3] = 1.0f;
    return !existed;
}

void clsv2_spill_set_noise_shed_ratio(clsv2_spill_boundary_t *sb, float ratio) {
    if (!sb) return;
    if (ratio < 0.0f) ratio = 0.0f;
    if (ratio > 1.0f) ratio = 1.0f;
    sb->stats[2] = ratio;
}

clsv2_status_t clsv2_spill_merge(clsv2_spill_boundary_t *dst, const clsv2_spill_boundary_t *src) {
    if (!dst || !src || !dst->bloom || !src->bloom) return CLSV2_ERR_INVALID_ARG;
    if (dst->bloom_bytes != src->bloom_bytes) return CLSV2_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < dst->bloom_bytes; ++i) {
        dst->bloom[i] |= src->bloom[i];
    }
    dst->stats[0] += src->stats[0];
    dst->stats[1] += src->stats[1];
    if (clsv2_spill_is_saturated(src) || clsv2_spill_fill_ratio(dst) > dst->saturation_threshold) {
        dst->stats[3] = 1.0f;
    }
    return CLSV2_OK;
}

clsv2_spill_decision_t clsv2_spill_evaluate(const clsv2_spill_boundary_t *sb,
                                            const char *const *query_symbols,
                                            size_t num_query_symbols) {
    clsv2_spill_decision_t d;
    memset(&d, 0, sizeof(d));
    if (!sb) return d;

    d.bloom_fill_ratio = clsv2_spill_fill_ratio(sb);
    d.bloom_saturated = clsv2_spill_is_saturated(sb);
    d.evicted_symbol_count = (uint32_t)(sb->stats[0] + 0.5f);
    d.excess_dropped_bits = sb->stats[1];
    d.noise_shed_ratio = sb->stats[2];

    if (query_symbols && num_query_symbols > 0) {
        for (size_t i = 0; i < num_query_symbols; ++i) {
            if (clsv2_spill_contains_symbol(sb, query_symbols[i])) {
                ++d.matched_symbol_count;
            }
        }
    }
    d.evicted_symbol_hit = (d.matched_symbol_count > 0);

    if (d.bloom_saturated) {
        d.status = CLSV2_SPILL_CAPACITY_EXCEEDED;
        d.should_escalate_to_ol = true;
    } else if (d.evicted_symbol_hit || d.excess_dropped_bits >= sb->excess_bits_threshold) {
        d.status = CLSV2_SPILL_CAPACITY_EXCEEDED;
        d.should_escalate_to_ol = true;
    } else if (d.noise_shed_ratio >= sb->noise_dominant_threshold && d.evicted_symbol_count == 0) {
        d.status = CLSV2_SPILL_NOISE_SHED;
        d.should_escalate_to_ol = false;
    } else {
        d.status = CLSV2_SPILL_WITHIN_CAPACITY;
        d.should_escalate_to_ol = false;
    }
    return d;
}

/* A42: reference spill_boundary.py to_bytes layout `<IIffff` header (bloom_bytes,
 * num_hashes, sat, excess, noise_dominant, 0.0) + `<4f` stats + bloom. */
clsv2_status_t clsv2_spill_serialize(const clsv2_spill_boundary_t *sb,
                                     uint8_t *out, size_t cap, size_t *out_len) {
    if (!sb || !sb->bloom || !out_len) return CLSV2_ERR_INVALID_ARG;
    size_t need = 40u + (size_t)sb->bloom_bytes;
    *out_len = need;
    if (!out || cap < need) return CLSV2_ERR_BUFFER_TOO_SMALL;
    uint32_t bb = sb->bloom_bytes, nh = sb->num_hashes;
    float zero = 0.0f;
    memcpy(out, &bb, 4);
    memcpy(out + 4, &nh, 4);
    memcpy(out + 8, &sb->saturation_threshold, 4);
    memcpy(out + 12, &sb->excess_bits_threshold, 4);
    memcpy(out + 16, &sb->noise_dominant_threshold, 4);
    memcpy(out + 20, &zero, 4);
    memcpy(out + 24, sb->stats, 16);
    memcpy(out + 40, sb->bloom, sb->bloom_bytes);
    return CLSV2_OK;
}

clsv2_status_t clsv2_spill_deserialize(clsv2_spill_boundary_t *sb,
                                       const uint8_t *data, size_t len) {
    if (!sb || !data || len < 40u) return CLSV2_ERR_BAD_FORMAT;
    uint32_t bb = 0, nh = 0;
    float sat = 0.0f, exc = 0.0f, noise = 0.0f;
    memcpy(&bb, data, 4);
    memcpy(&nh, data + 4, 4);
    memcpy(&sat, data + 8, 4);
    memcpy(&exc, data + 12, 4);
    memcpy(&noise, data + 16, 4);
    if (bb < 64u || nh < 2u || nh > 8u || len < 40u + (size_t)bb) {
        return CLSV2_ERR_BAD_FORMAT;
    }
    clsv2_status_t st = clsv2_spill_init(sb, bb, sat, nh, exc, noise);
    if (st != CLSV2_OK) return st;
    memcpy(sb->stats, data + 24, 16);
    memcpy(sb->bloom, data + 40, bb);
    return CLSV2_OK;
}

const char *clsv2_spill_status_name(clsv2_spill_status_t status) {
    switch (status) {
        case CLSV2_SPILL_WITHIN_CAPACITY:   return "WITHIN_CAPACITY";
        case CLSV2_SPILL_NOISE_SHED:        return "NOISE_SHED";
        case CLSV2_SPILL_CAPACITY_EXCEEDED: return "CAPACITY_EXCEEDED";
        default:                            return "UNKNOWN";
    }
}
