/* SPDX-License-Identifier: LicenseRef-MITNC-1.0
 *
 * C11/AArch64-NEON port and Android work for Jerry-3 (Dahl404,
 * github.com/Dahl404), derived from the Hybrid CLS-v2 reference design
 * (github.com/Symbolia-Assurance/hybrid-cls-v2). MITNC-1.0 applies.
 *
 * Portable SIMD abstraction for libclsv2:
 *   - ARM NEON (aarch64 / __ARM_NEON)
 *   - x86_64 AVX2 (+ FMA when available)
 *   - Portable C11 scalar fallback (or forced with -DCLSV2_FORCE_SCALAR=1)
 */

#ifndef CLSV2_SIMD_H
#define CLSV2_SIMD_H

#include <math.h>
#include <stddef.h>

#if !defined(CLSV2_FORCE_SCALAR) && (defined(__ARM_NEON) || defined(__aarch64__))
#include <arm_neon.h>
#define CLSV2_SIMD_NEON 1
#define CLSV2_SIMD_AVX2 0
#define CLSV2_SIMD_BACKEND_STR "neon"
#elif !defined(CLSV2_FORCE_SCALAR) && defined(__AVX2__)
#include <immintrin.h>
#define CLSV2_SIMD_NEON 0
#define CLSV2_SIMD_AVX2 1
#define CLSV2_SIMD_BACKEND_STR "avx2"
#else
#define CLSV2_SIMD_NEON 0
#define CLSV2_SIMD_AVX2 0
#define CLSV2_SIMD_BACKEND_STR "scalar"
#endif

static inline const char *clsv2_simd_backend_str(void) {
    return CLSV2_SIMD_BACKEND_STR;
}

#if CLSV2_SIMD_AVX2
static inline float clsv2_hsum256_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    __m128 ss = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, ss);
    return _mm_cvtss_f32(_mm_add_ss(ss, sh));
}

static inline float clsv2_hmax256_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 m  = _mm_max_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(m);
    __m128 mm = _mm_max_ps(m, sh);
    sh = _mm_movehl_ps(sh, mm);
    return _mm_cvtss_f32(_mm_max_ss(mm, sh));
}
#endif

static inline float clsv2_simd_dot_f32(const float *a, const float *b, size_t n) {
    float acc = 0.0f;
    size_t i = 0;
#if CLSV2_SIMD_NEON
    float32x4_t v0 = vdupq_n_f32(0.0f);
    for (; i + 4u <= n; i += 4u) {
        v0 = vfmaq_f32(v0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    acc = vaddvq_f32(v0);
#elif CLSV2_SIMD_AVX2
    __m256 v0 = _mm256_setzero_ps();
    for (; i + 8u <= n; i += 8u) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
#if defined(__FMA__)
        v0 = _mm256_fmadd_ps(va, vb, v0);
#else
        v0 = _mm256_add_ps(v0, _mm256_mul_ps(va, vb));
#endif
    }
    acc = clsv2_hsum256_ps(v0);
#endif
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

static inline void clsv2_simd_axpy_f32(float *dst, float alpha, const float *x, size_t n) {
    size_t i = 0;
#if CLSV2_SIMD_NEON
    float32x4_t va = vdupq_n_f32(alpha);
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), va, vld1q_f32(x + i)));
    }
#elif CLSV2_SIMD_AVX2
    __m256 va = _mm256_set1_ps(alpha);
    for (; i + 8u <= n; i += 8u) {
        __m256 vd = _mm256_loadu_ps(dst + i);
        __m256 vx = _mm256_loadu_ps(x + i);
#if defined(__FMA__)
        vd = _mm256_fmadd_ps(va, vx, vd);
#else
        vd = _mm256_add_ps(vd, _mm256_mul_ps(va, vx));
#endif
        _mm256_storeu_ps(dst + i, vd);
    }
#endif
    for (; i < n; ++i) dst[i] += alpha * x[i];
}

static inline float clsv2_simd_max_f32(const float *x, size_t n) {
    if (n == 0) return 0.0f;
    float max_v = x[0];
    size_t i = 0;
#if CLSV2_SIMD_NEON
    if (n >= 4u) {
        float32x4_t vm = vld1q_f32(x);
        i = 4u;
        for (; i + 4u <= n; i += 4u) {
            vm = vmaxq_f32(vm, vld1q_f32(x + i));
        }
        max_v = vmaxvq_f32(vm);
    }
#elif CLSV2_SIMD_AVX2
    if (n >= 8u) {
        __m256 vm = _mm256_loadu_ps(x);
        i = 8u;
        for (; i + 8u <= n; i += 8u) {
            vm = _mm256_max_ps(vm, _mm256_loadu_ps(x + i));
        }
        max_v = clsv2_hmax256_ps(vm);
    }
#endif
    for (; i < n; ++i) {
        if (x[i] > max_v) max_v = x[i];
    }
    return max_v;
}

static inline float clsv2_simd_max_abs_f32(const float *x, size_t n) {
    float max_a = 0.0f;
    size_t i = 0;
#if CLSV2_SIMD_NEON
    if (n >= 4u) {
        float32x4_t vm = vdupq_n_f32(0.0f);
        for (; i + 4u <= n; i += 4u) {
            vm = vmaxq_f32(vm, vabsq_f32(vld1q_f32(x + i)));
        }
        max_a = vmaxvq_f32(vm);
    }
#elif CLSV2_SIMD_AVX2
    if (n >= 8u) {
        const __m256 mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
        __m256 vm = _mm256_setzero_ps();
        for (; i + 8u <= n; i += 8u) {
            vm = _mm256_max_ps(vm, _mm256_and_ps(_mm256_loadu_ps(x + i), mask));
        }
        max_a = clsv2_hmax256_ps(vm);
    }
#endif
    for (; i < n; ++i) {
        float a = fabsf(x[i]);
        if (a > max_a) max_a = a;
    }
    return max_a;
}

#endif /* CLSV2_SIMD_H */
