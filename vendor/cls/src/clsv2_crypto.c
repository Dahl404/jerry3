/* SPDX-License-Identifier: LicenseRef-MITNC-1.0
 *
 * C11/AArch64-NEON port and Android work for Jerry-3 (Dahl404,
 * github.com/Dahl404), derived from the Hybrid CLS-v2 reference design
 * (github.com/Symbolia-Assurance/hybrid-cls-v2). MITNC-1.0 applies.
 *
 * Self-contained cryptographic primitives for libclsv2:
 *   - FIPS 180-4 SHA-256
 *   - RFC 2104 HMAC-SHA256
 *   - RFC 7693 BLAKE2b (16-byte / 128-bit digest)
 *   - FNV-1a 64-bit + SplitMix64 finalizer
 */

#include "clsv2.h"
#include <string.h>

/* =========================================================================
 * SHA-256 (FIPS 180-4)
 * ========================================================================= */

static const uint32_t K256[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

typedef struct sha256_ctx {
    uint32_t h[8];
    uint8_t  buf[64];
    size_t   buf_len;
    uint64_t total_bits;
} sha256_ctx_t;

static void sha256_init(sha256_ctx_t *ctx) {
    ctx->h[0] = 0x6a09e667u; ctx->h[1] = 0xbb67ae85u;
    ctx->h[2] = 0x3c6ef372u; ctx->h[3] = 0xa54ff53au;
    ctx->h[4] = 0x510e527fu; ctx->h[5] = 0x9b05688cu;
    ctx->h[6] = 0x1f83d9abu; ctx->h[7] = 0x5be0cd19u;
    ctx->buf_len = 0;
    ctx->total_bits = 0;
}

/* ---- hardware SHA-256 compression (runtime dispatched) -------------------
 * The isolation tag HMACs the whole packed register on every update_diff
 * (verify + re-tag), so compression throughput is on the ingest hot path.
 * Scalar FIPS 180-4 above remains the fallback and the reference. */
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define CLSV2_SHA_X86 1
#include <immintrin.h>
#include <cpuid.h>
__attribute__((target("sha,ssse3,sse4.1")))
static void sha256_compress_x86(uint32_t h[8], const uint8_t block[64]) {
    __m128i state0 = _mm_loadu_si128((const __m128i *)(h));
    __m128i state1 = _mm_loadu_si128((const __m128i *)(h + 4));
    __m128i tmp = _mm_shuffle_epi32(state0, 0xB1);          /* CDAB */
    state1 = _mm_shuffle_epi32(state1, 0x1B);               /* HGFE */
    state0 = _mm_alignr_epi8(tmp, state1, 8);               /* ABEF */
    state1 = _mm_blend_epi16(state1, tmp, 0xF0);            /* CDGH */
    const __m128i abef_save = state0, cdgh_save = state1;
    const __m128i mask = _mm_set_epi8(12,13,14,15, 8,9,10,11, 4,5,6,7, 0,1,2,3);
    __m128i msg[4];
    for (int i = 0; i < 4; ++i) {
        msg[i] = _mm_loadu_si128((const __m128i *)(block + i * 16));
        msg[i] = _mm_shuffle_epi8(msg[i], mask);
    }
    for (int r = 0; r < 16; ++r) {
        __m128i k = _mm_loadu_si128((const __m128i *)(K256 + r * 4));
        __m128i m = _mm_add_epi32(msg[r & 3], k);
        state1 = _mm_sha256rnds2_epu32(state1, state0, m);
        m = _mm_shuffle_epi32(m, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, m);
        if (r < 12) {
            __m128i s = _mm_sha256msg1_epu32(msg[r & 3], msg[(r + 1) & 3]);
            s = _mm_add_epi32(s, _mm_alignr_epi8(msg[(r + 3) & 3], msg[(r + 2) & 3], 4));
            msg[r & 3] = _mm_sha256msg2_epu32(s, msg[(r + 3) & 3]);
        }
    }
    state0 = _mm_add_epi32(state0, abef_save);
    state1 = _mm_add_epi32(state1, cdgh_save);
    tmp = _mm_shuffle_epi32(state0, 0x1B);
    state1 = _mm_shuffle_epi32(state1, 0xB1);
    __m128i out0 = _mm_alignr_epi8(state1, tmp, 8);
    __m128i out1 = _mm_blend_epi16(tmp, state1, 0xF0);
    _mm_storeu_si128((__m128i *)(h), out1);
    _mm_storeu_si128((__m128i *)(h + 4), out0);
}
static int sha256_hw_available(void) {
    unsigned int eax, ebx, ecx, edx;
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return 0;
    return (ebx & bit_SHA) != 0;
}
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#define CLSV2_SHA_ARM 1
#include <arm_neon.h>
#if defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP_SHA2
#define HWCAP_SHA2 (1u << 6)
#endif
#endif
__attribute__((target("+sha2")))
static void sha256_compress_arm(uint32_t h[8], const uint8_t block[64]) {
    /* Explicit 64-word schedule (identical math to sha256_compress_scalar),
     * then the round function on the ARMv8 SHA-2 instructions, 4 rounds per
     * vsha256h. The SHA256SU0/SU1 windowed schedule is deliberately not used:
     * the vector register window makes the update order easy to get subtly
     * wrong, and this form is verifiable against the scalar path. */
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32x4_t abcd = vld1q_u32(h);
    uint32x4_t efgh = vld1q_u32(h + 4);
    const uint32x4_t abcd_save = abcd, efgh_save = efgh;
    for (int g = 0; g < 16; ++g) {
        uint32x4_t k = vld1q_u32(K256 + g * 4);
        uint32x4_t m = vaddq_u32(vld1q_u32(w + g * 4), k);
        uint32x4_t prev = abcd;
        abcd = vsha256hq_u32(abcd, efgh, m);
        efgh = vsha256h2q_u32(efgh, prev, m);
    }
    vst1q_u32(h, vaddq_u32(abcd, abcd_save));
    vst1q_u32(h + 4, vaddq_u32(efgh, efgh_save));
}
static int sha256_hw_available(void) {
#if defined(__linux__)
    return (getauxval(AT_HWCAP) & HWCAP_SHA2) != 0;
#else
    return 0;
#endif
}
#endif

static void sha256_compress_scalar(sha256_ctx_t *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = ctx->h[0], b = ctx->h[1], c = ctx->h[2], d = ctx->h[3];
    uint32_t e = ctx->h[4], f = ctx->h[5], g = ctx->h[6], h = ctx->h[7];

    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + K256[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;

        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }

    ctx->h[0] += a; ctx->h[1] += b; ctx->h[2] += c; ctx->h[3] += d;
    ctx->h[4] += e; ctx->h[5] += f; ctx->h[6] += g; ctx->h[7] += h;
}


static void sha256_compress(sha256_ctx_t *ctx, const uint8_t block[64]) {
#if defined(CLSV2_SHA_X86) || defined(CLSV2_SHA_ARM)
    static int hw = -1;
    if (hw < 0) hw = sha256_hw_available();
    if (hw) {
#if defined(CLSV2_SHA_X86)
        sha256_compress_x86(ctx->h, block);
#else
        sha256_compress_arm(ctx->h, block);
#endif
        return;
    }
#endif
    sha256_compress_scalar(ctx, block);
}

static void sha256_update(sha256_ctx_t *ctx, const uint8_t *data, size_t len) {
    ctx->total_bits += (uint64_t)len * 8u;
    while (len > 0) {
        size_t take = 64u - ctx->buf_len;
        if (take > len) take = len;
        memcpy(ctx->buf + ctx->buf_len, data, take);
        ctx->buf_len += take;
        data += take;
        len -= take;
        if (ctx->buf_len == 64u) {
            sha256_compress(ctx, ctx->buf);
            ctx->buf_len = 0;
        }
    }
}

static void sha256_final(sha256_ctx_t *ctx, uint8_t out[32]) {
    ctx->buf[ctx->buf_len++] = 0x80u;
    if (ctx->buf_len > 56u) {
        memset(ctx->buf + ctx->buf_len, 0, 64u - ctx->buf_len);
        sha256_compress(ctx, ctx->buf);
        ctx->buf_len = 0;
    }
    memset(ctx->buf + ctx->buf_len, 0, 56u - ctx->buf_len);
    uint64_t bits = ctx->total_bits;
    for (int i = 0; i < 8; ++i) {
        ctx->buf[56 + i] = (uint8_t)(bits >> (56 - i * 8));
    }
    sha256_compress(ctx, ctx->buf);
    for (int i = 0; i < 8; ++i) {
        out[i * 4]     = (uint8_t)(ctx->h[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(ctx->h[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(ctx->h[i] >> 8);
        out[i * 4 + 3] = (uint8_t)(ctx->h[i]);
    }
}

void clsv2_sha256(const uint8_t *data, size_t len, uint8_t out_digest[32]) {
    sha256_ctx_t ctx;
    sha256_init(&ctx);
    if (data && len > 0) sha256_update(&ctx, data, len);
    sha256_final(&ctx, out_digest);
}

void clsv2_hmac_sha256(const uint8_t *key, size_t key_len,
                       const uint8_t *data, size_t data_len,
                       uint8_t out_mac[32]) {
    uint8_t k_pad[64];
    memset(k_pad, 0, sizeof(k_pad));
    if (key && key_len > 64u) {
        clsv2_sha256(key, key_len, k_pad);
    } else if (key && key_len > 0) {
        memcpy(k_pad, key, key_len);
    }

    uint8_t i_key[64], o_key[64];
    for (int i = 0; i < 64; ++i) {
        i_key[i] = k_pad[i] ^ 0x36u;
        o_key[i] = k_pad[i] ^ 0x5cu;
    }

    uint8_t inner[32];
    sha256_ctx_t ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, i_key, 64);
    if (data && data_len > 0) sha256_update(&ctx, data, data_len);
    sha256_final(&ctx, inner);

    sha256_init(&ctx);
    sha256_update(&ctx, o_key, 64);
    sha256_update(&ctx, inner, 32);
    sha256_final(&ctx, out_mac);
}

/* =========================================================================
 * BLAKE2b-128 (RFC 7693) — exact parity with Python hashlib.blake2b(digest_size=16)
 * ========================================================================= */

static const uint64_t B2B_IV[8] = {
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
    0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
    0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
    0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
};

static const uint8_t B2B_SIGMA[12][16] = {
    { 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15},
    {14, 10,  4,  8,  9, 15, 13,  6,  1, 12,  0,  2, 11,  7,  5,  3},
    {11,  8, 12,  0,  5,  2, 15, 13, 10, 14,  3,  6,  7,  1,  9,  4},
    { 7,  9,  3,  1, 13, 12, 11, 14,  2,  6,  5, 10,  4,  0, 15,  8},
    { 9,  0,  5,  7,  2,  4, 10, 15, 14,  1, 11, 12,  6,  8,  3, 13},
    { 2, 12,  6, 10,  0, 11,  8,  3,  4, 13,  7,  5, 15, 14,  1,  9},
    {12,  5,  1, 15, 14, 13,  4, 10,  0,  7,  6,  3,  9,  2,  8, 11},
    {13, 11,  7, 14, 12,  1,  3,  9,  5,  0, 15,  4,  8,  6,  2, 10},
    { 6, 15, 14,  9, 11,  3,  0,  8, 12,  2, 13,  7,  1,  4, 10,  5},
    {10,  2,  8,  4,  7,  6,  1,  5, 15, 11,  9, 14,  3, 12, 13,  0},
    { 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15},
    {14, 10,  4,  8,  9, 15, 13,  6,  1, 12,  0,  2, 11,  7,  5,  3}
};

static inline uint64_t rotr64(uint64_t x, uint32_t n) {
    return (x >> n) | (x << (64u - n));
}

static inline uint64_t load_le64(const uint8_t *p) {
    return ((uint64_t)p[0])       | ((uint64_t)p[1] << 8)  |
           ((uint64_t)p[2] << 16) | ((uint64_t)p[3] << 24) |
           ((uint64_t)p[4] << 32) | ((uint64_t)p[5] << 40) |
           ((uint64_t)p[6] << 48) | ((uint64_t)p[7] << 56);
}

static inline void store_le64(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = (uint8_t)(v >> (i * 8));
}

#define B2B_G(r, i, a, b, c, d) do {                                   \
    a = a + b + m[B2B_SIGMA[r][2 * i + 0]];                            \
    d = rotr64(d ^ a, 32);                                             \
    c = c + d;                                                         \
    b = rotr64(b ^ c, 24);                                             \
    a = a + b + m[B2B_SIGMA[r][2 * i + 1]];                            \
    d = rotr64(d ^ a, 16);                                             \
    c = c + d;                                                         \
    b = rotr64(b ^ c, 63);                                             \
} while (0)

static void b2b_compress(uint64_t h[8], const uint8_t block[128],
                         uint64_t t0, uint64_t t1, bool is_last) {
    uint64_t m[16], v[16];
    for (int i = 0; i < 16; ++i) m[i] = load_le64(block + i * 8);
    for (int i = 0; i < 8; ++i)  v[i] = h[i];
    for (int i = 0; i < 8; ++i)  v[i + 8] = B2B_IV[i];
    v[12] ^= t0;
    v[13] ^= t1;
    if (is_last) v[14] = ~v[14];

    for (int r = 0; r < 12; ++r) {
        B2B_G(r, 0, v[0], v[4], v[8],  v[12]);
        B2B_G(r, 1, v[1], v[5], v[9],  v[13]);
        B2B_G(r, 2, v[2], v[6], v[10], v[14]);
        B2B_G(r, 3, v[3], v[7], v[11], v[15]);
        B2B_G(r, 4, v[0], v[5], v[10], v[15]);
        B2B_G(r, 5, v[1], v[6], v[11], v[12]);
        B2B_G(r, 6, v[2], v[7], v[8],  v[13]);
        B2B_G(r, 7, v[3], v[4], v[9],  v[14]);
    }
    for (int i = 0; i < 8; ++i) h[i] ^= v[i] ^ v[i + 8];
}

void clsv2_blake2b(const uint8_t *data, size_t len, uint8_t *out_digest, size_t digest_len) {
    if (!out_digest || digest_len == 0) return;
    if (digest_len > 64u) digest_len = 64u;
    uint64_t h[8];
    memcpy(h, B2B_IV, sizeof(h));
    /* parameter block: digest_len (<=64), key_len=0, fanout=1, depth=1 */
    h[0] ^= 0x01010000ULL ^ (uint64_t)digest_len;

    uint8_t buf[128];
    size_t buf_len = 0;
    uint64_t t0 = 0, t1 = 0;

    if (data && len > 0) {
        for (size_t i = 0; i < len; ++i) {
            if (buf_len == 128u) {
                t0 += 128u;
                if (t0 < 128u) ++t1;
                b2b_compress(h, buf, t0, t1, false);
                buf_len = 0;
            }
            buf[buf_len++] = data[i];
        }
    }
    t0 += (uint64_t)buf_len;
    if (t0 < (uint64_t)buf_len) ++t1;
    memset(buf + buf_len, 0, 128u - buf_len);
    b2b_compress(h, buf, t0, t1, true);

    uint8_t full[64];
    for (int i = 0; i < 8; ++i) store_le64(full + i * 8, h[i]);
    memcpy(out_digest, full, digest_len);
}

void clsv2_blake2b_128(const uint8_t *data, size_t len, uint8_t out_digest[16]) {
    clsv2_blake2b(data, len, out_digest, 16u);
}

/* =========================================================================
 * FNV-1a 64-bit + SplitMix64 finalizer
 * ========================================================================= */

uint64_t clsv2_fnv1a_64(const uint8_t *data, size_t len, uint64_t seed) {
    uint64_t h = 0xcbf29ce484222325ULL ^ seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)data[i];
        h *= 0x100000001b3ULL;
    }
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}
