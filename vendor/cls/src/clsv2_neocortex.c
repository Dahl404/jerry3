/* SPDX-License-Identifier: LicenseRef-MITNC-1.0
 *
 * C11/AArch64-NEON port and Android work for Jerry-3 (Dahl404,
 * github.com/Dahl404), derived from the Hybrid CLS-v2 reference design
 * (github.com/Symbolia-Assurance/hybrid-cls-v2). MITNC-1.0 applies.
 *
 * Stage 2: Neocortex Fast Weights (>= 90% of B).
 * Bare-metal C11 + ARM NEON LoRA forward/backward, AdamW, exact O(r^2 (d_in + d_out))
 * Gram-trace Frobenius norm, symmetric trust-region clamp, shingle habituation,
 * and symmetric INT8 pack/unpack + binary serialization.
 */

#include "clsv2.h"
#include "clsv2_simd.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

const char *clsv2_simd_backend_name(void) {
    return clsv2_simd_backend_str();
}

static const uint8_t NEO_MAGIC[8] = {'C', 'L', 'S', 'N', 'E', 'O', '0', '1'};

static uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

static float rand_uniform(uint64_t *state) {
    return (float)((xorshift64(state) >> 11) * (1.0 / 9007199254740992.0));
}

/* A33: port of plan_neocortex_budget (neocortex.py:220-276):
 *   avail = max(0, budget_bytes - 128); empty if no targets or avail < 64;
 *   rank descends from max_rank with est = rank*sum(d_in+d_out) + 2*n*4 <= avail;
 *   tight fallback greedily adds targets in supplied order (host must pass deeper
 *   layers first) at rank 1, stopping at the first target that does not fit. */
clsv2_status_t clsv2_plan_neocortex_budget(const clsv2_target_spec_t *targets,
                                           size_t num_targets,
                                           uint64_t budget_bytes,
                                           uint32_t max_rank,
                                           clsv2_neocortex_plan_t *out_plan) {
    if (!out_plan) return CLSV2_ERR_INVALID_ARG;
    memset(out_plan, 0, sizeof(*out_plan));
    out_plan->budget_bytes = budget_bytes;
    uint64_t avail = (budget_bytes > 128u) ? (budget_bytes - 128u) : 0u;
    if (!targets || num_targets == 0 || avail < 64u || max_rank == 0) {
        return CLSV2_OK;
    }

    uint64_t per_rank_params = 0;
    for (size_t i = 0; i < num_targets; ++i)
        per_rank_params += (uint64_t)targets[i].d_in + (uint64_t)targets[i].d_out;
    uint64_t scale_bytes = (uint64_t)num_targets * 2u * sizeof(float);
    if (per_rank_params == 0) return CLSV2_OK;

    uint32_t chosen_rank = 0;
    for (uint32_t r = max_rank; r >= 1u; --r) {
        uint64_t est = per_rank_params * (uint64_t)r + scale_bytes;
        if (est <= avail) { chosen_rank = r; break; }
        if (r == 1u) break;
    }
    if (chosen_rank > 0) {
        out_plan->targets = (clsv2_target_spec_t *)calloc(num_targets, sizeof(clsv2_target_spec_t));
        if (!out_plan->targets) return CLSV2_ERR_NOMEM;
        memcpy(out_plan->targets, targets, num_targets * sizeof(clsv2_target_spec_t));
        out_plan->num_targets = num_targets;
        out_plan->rank = chosen_rank;
        out_plan->total_lora_params = per_rank_params * (uint64_t)chosen_rank;
        out_plan->estimated_packed_bytes =
            out_plan->total_lora_params + scale_bytes;
        return CLSV2_OK;
    }

    /* Tight budget fallback: greedily fit highest-leverage targets at rank 1. */
    size_t chosen = 0;
    uint64_t chosen_params = 0;
    for (size_t i = 0; i < num_targets; ++i) {
        uint64_t cand_params = chosen_params + (uint64_t)targets[i].d_in + (uint64_t)targets[i].d_out;
        uint64_t cand_est = cand_params + (uint64_t)(chosen + 1u) * 2u * sizeof(float);
        if (cand_est <= avail) {
            chosen = chosen + 1u;
            chosen_params = cand_params;
        } else {
            break;
        }
    }
    if (chosen == 0) return CLSV2_OK;
    out_plan->targets = (clsv2_target_spec_t *)calloc(chosen, sizeof(clsv2_target_spec_t));
    if (!out_plan->targets) return CLSV2_ERR_NOMEM;
    memcpy(out_plan->targets, targets, chosen * sizeof(clsv2_target_spec_t));
    out_plan->num_targets = chosen;
    out_plan->rank = 1u;
    out_plan->total_lora_params = chosen_params;
    out_plan->estimated_packed_bytes = chosen_params + (uint64_t)chosen * 2u * sizeof(float);
    return CLSV2_OK;
}

void clsv2_neocortex_plan_free(clsv2_neocortex_plan_t *plan) {
    if (!plan) return;
    free(plan->targets);
    memset(plan, 0, sizeof(*plan));
}

clsv2_status_t clsv2_lora_init(clsv2_lora_adapter_t *ad,
                               uint32_t d_in, uint32_t d_out, uint32_t rank,
                               float init_scale, uint64_t seed) {
    if (!ad || d_in == 0 || d_out == 0 || rank == 0) return CLSV2_ERR_INVALID_ARG;
    memset(ad, 0, sizeof(*ad));
    size_t na = (size_t)rank * (size_t)d_in;
    size_t nb = (size_t)d_out * (size_t)rank;
    ad->A  = (float *)calloc(na, sizeof(float));
    ad->B  = (float *)calloc(nb, sizeof(float));
    ad->mA = (float *)calloc(na, sizeof(float));
    ad->vA = (float *)calloc(na, sizeof(float));
    ad->mB = (float *)calloc(nb, sizeof(float));
    ad->vB = (float *)calloc(nb, sizeof(float));
    if (!ad->A || !ad->B || !ad->mA || !ad->vA || !ad->mB || !ad->vB) {
        clsv2_lora_free(ad);
        return CLSV2_ERR_NOMEM;
    }
    ad->d_in = d_in;
    ad->d_out = d_out;
    ad->rank = rank;
    if (init_scale > 0.0f) {
        uint64_t st = seed ? seed : 0x9e3779b97f4a7c15ULL;
        float bound = init_scale / sqrtf((float)d_in);
        for (size_t i = 0; i < na; ++i) {
            ad->A[i] = (rand_uniform(&st) * 2.0f - 1.0f) * bound;
        }
    }
    return CLSV2_OK;
}

void clsv2_lora_free(clsv2_lora_adapter_t *ad) {
    if (!ad) return;
    free(ad->A);  free(ad->B);
    free(ad->mA); free(ad->vA);
    free(ad->mB); free(ad->vB);
    memset(ad, 0, sizeof(*ad));
}

static double rand_normal(uint64_t *state) {
    double u1 = (double)rand_uniform(state);
    if (u1 < 1e-12) u1 = 1e-12;
    double u2 = (double)rand_uniform(state);
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

/* A32: AmortizedHypernetInit.initialize (neocortex.py:424-455):
 *   A = randn(rank, d_in) / sqrt(d_in)  (Gaussian, independent of init_scale);
 *   B = normalize(h_norm) * init_scale when a hidden summary of length d_out is
 *       supplied, else zeros (so Delta W_0 = 0 without a summary). */
clsv2_status_t clsv2_lora_init_hypernet(clsv2_lora_adapter_t *ad,
                                        uint32_t d_in, uint32_t d_out, uint32_t rank,
                                        float init_scale,
                                        const float *h_norm_opt, size_t h_len,
                                        uint64_t seed) {
    if (!ad || d_in == 0 || d_out == 0 || rank == 0) return CLSV2_ERR_INVALID_ARG;
    clsv2_status_t st = clsv2_lora_init(ad, d_in, d_out, rank, 0.0f, seed);
    if (st != CLSV2_OK) return st;
    uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ULL;
    rng ^= 0x243f6a8885a308d3ULL;
    size_t na = (size_t)rank * (size_t)d_in;
    size_t nb = (size_t)d_out * (size_t)rank;
    double inv_sqrt = 1.0 / sqrt((double)d_in);
    for (size_t i = 0; i < na; ++i)
        ad->A[i] = (float)(rand_normal(&rng) * inv_sqrt);
    if (h_norm_opt && h_len == (size_t)d_out && h_len > 0) {
        double norm_sq = 0.0;
        for (size_t o = 0; o < h_len; ++o) norm_sq += (double)h_norm_opt[o] * (double)h_norm_opt[o];
        double norm = sqrt(norm_sq);
        if (norm < 1e-12) norm = 1e-12;   /* torch F.normalize clamp_min(1e-12) */
        for (size_t o = 0; o < (size_t)d_out; ++o) {
            float v = (float)(((double)h_norm_opt[o] / norm) * (double)init_scale);
            for (uint32_t k = 0; k < rank; ++k) ad->B[o * rank + k] = v;
        }
    }
    (void)nb;
    return CLSV2_OK;
}

/* Reference scale: alpha / sqrt(max(rank, 1)). See neocortex.py (prefill). */
float clsv2_lora_scale(float lora_alpha, uint32_t rank) {
    return lora_alpha / sqrtf((rank > 0u) ? (float)rank : 1.0f);
}

static inline float dot_f32(const float *a, const float *b, size_t n) {
    return clsv2_simd_dot_f32(a, b, n);
}

clsv2_status_t clsv2_lora_forward_f32(const clsv2_lora_adapter_t *ad,
                                      const float *x, size_t seq_len,
                                      float scale, float *y_inout) {
    if (!ad || !x || !y_inout || seq_len == 0) return CLSV2_ERR_INVALID_ARG;
    uint32_t r = ad->rank, di = ad->d_in, dout = ad->d_out;
    float *h = (float *)malloc((size_t)r * sizeof(float));
    if (!h) return CLSV2_ERR_NOMEM;

    for (size_t s = 0; s < seq_len; ++s) {
        const float *xs = x + s * di;
        float *ys = y_inout + s * dout;
        for (uint32_t k = 0; k < r; ++k) {
            h[k] = scale * dot_f32(xs, ad->A + (size_t)k * di, di);
        }
        for (uint32_t o = 0; o < dout; ++o) {
            ys[o] += dot_f32(ad->B + (size_t)o * r, h, r);
        }
    }
    free(h);
    return CLSV2_OK;
}

clsv2_status_t clsv2_lora_backward_f32(const clsv2_lora_adapter_t *ad,
                                       const float *x, const float *dy,
                                       size_t seq_len, float scale,
                                       float *dA_out, float *dB_out,
                                       float *dx_out_opt) {
    if (!ad || !x || !dy || seq_len == 0) return CLSV2_ERR_INVALID_ARG;
    uint32_t r = ad->rank, di = ad->d_in, dout = ad->d_out;
    float *h = (float *)malloc((size_t)r * sizeof(float));
    float *dh = (float *)malloc((size_t)r * sizeof(float));
    if (!h || !dh) { free(h); free(dh); return CLSV2_ERR_NOMEM; }

    for (size_t s = 0; s < seq_len; ++s) {
        const float *xs = x + s * di;
        const float *dys = dy + s * dout;

        /* h = x @ A^T */
        for (uint32_t k = 0; k < r; ++k) {
            h[k] = dot_f32(xs, ad->A + (size_t)k * di, di);
            dh[k] = 0.0f;
        }
        /* dB += scale * dy^T @ h, dh = scale * dy @ B */
        for (uint32_t o = 0; o < dout; ++o) {
            float g = scale * dys[o];
            const float *Bo = ad->B + (size_t)o * r;
            float *dBo = dB_out ? (dB_out + (size_t)o * r) : NULL;
            for (uint32_t k = 0; k < r; ++k) {
                if (dBo) dBo[k] += g * h[k];
                dh[k] += g * Bo[k];
            }
        }
        /* dA += dh^T @ x, dx += dh @ A */
        if (dA_out) {
            for (uint32_t k = 0; k < r; ++k) {
                clsv2_simd_axpy_f32(dA_out + (size_t)k * di, dh[k], xs, di);
            }
        }
        if (dx_out_opt) {
            float *dxs = dx_out_opt + s * di;
            for (uint32_t k = 0; k < r; ++k) {
                clsv2_simd_axpy_f32(dxs, dh[k], ad->A + (size_t)k * di, di);
            }
        }
    }
    free(h);
    free(dh);
    return CLSV2_OK;
}

static void adamw_update_vec(float *w, float *m, float *v, const float *g, size_t n,
                             float lr, float wd, float b1, float b2,
                             float bc1, float bc2, float eps, float gscale) {
    float one_m_b1 = 1.0f - b1;
    float one_m_b2 = 1.0f - b2;
    float wd_factor = 1.0f - lr * wd;
    for (size_t i = 0; i < n; ++i) {
        float gi = g[i] * gscale;
        m[i] = b1 * m[i] + one_m_b1 * gi;
        v[i] = b2 * v[i] + one_m_b2 * (gi * gi);
        float mh = m[i] / bc1;
        float vh = v[i] / bc2;
        w[i] = w[i] * wd_factor - lr * (mh / (sqrtf(vh) + eps));
    }
}

clsv2_status_t clsv2_adamw_step_f32(clsv2_lora_adapter_t *ad,
                                    const float *dA, const float *dB,
                                    float lr, float weight_decay,
                                    float beta1, float beta2, float eps,
                                    float grad_clip) {
    if (!ad || !dA || !dB) return CLSV2_ERR_INVALID_ARG;
    size_t na = (size_t)ad->rank * (size_t)ad->d_in;
    size_t nb = (size_t)ad->d_out * (size_t)ad->rank;

    float gscale = 1.0f;
    if (grad_clip > 0.0f) {
        double sq = (double)dot_f32(dA, dA, na) + (double)dot_f32(dB, dB, nb);
        float norm = (float)sqrt(sq);
        if (norm > grad_clip && norm > 1e-12f) gscale = grad_clip / norm;
    }

    ad->step += 1u;
    float bc1 = 1.0f - powf(beta1, (float)ad->step);
    float bc2 = 1.0f - powf(beta2, (float)ad->step);
    if (bc1 < 1e-12f) bc1 = 1e-12f;
    if (bc2 < 1e-12f) bc2 = 1e-12f;

    adamw_update_vec(ad->A, ad->mA, ad->vA, dA, na, lr, weight_decay, beta1, beta2, bc1, bc2, eps, gscale);
    adamw_update_vec(ad->B, ad->mB, ad->vB, dB, nb, lr, weight_decay, beta1, beta2, bc1, bc2, eps, gscale);
    return CLSV2_OK;
}

float clsv2_lora_fro_norm(const float *A, const float *B,
                          uint32_t rank, uint32_t d_in, uint32_t d_out,
                          float scale) {
    if (!A || !B || rank == 0 || d_in == 0 || d_out == 0) return 0.0f;
    size_t rr = (size_t)rank * (size_t)rank;
    float *ga = (float *)calloc(rr, sizeof(float));
    float *gb = (float *)calloc(rr, sizeof(float));
    if (!ga || !gb) { free(ga); free(gb); return 0.0f; }

    /* Ga[i, j] = dot(A[i,:], A[j,:]) */
    for (uint32_t i = 0; i < rank; ++i) {
        for (uint32_t j = i; j < rank; ++j) {
            float v = dot_f32(A + (size_t)i * d_in, A + (size_t)j * d_in, d_in);
            ga[(size_t)i * rank + j] = v;
            ga[(size_t)j * rank + i] = v;
        }
    }
    /* Gb[i, j] = sum_o B[o, i] * B[o, j] */
    for (uint32_t o = 0; o < d_out; ++o) {
        const float *Bo = B + (size_t)o * rank;
        for (uint32_t i = 0; i < rank; ++i) {
            float boi = Bo[i];
            for (uint32_t j = i; j < rank; ++j) {
                gb[(size_t)i * rank + j] += boi * Bo[j];
            }
        }
    }
    for (uint32_t i = 0; i < rank; ++i) {
        for (uint32_t j = 0; j < i; ++j) {
            gb[(size_t)i * rank + j] = gb[(size_t)j * rank + i];
        }
    }
    double fro_sq = 0.0;
    for (size_t i = 0; i < rr; ++i) fro_sq += (double)ga[i] * (double)gb[i];
    free(ga);
    free(gb);
    if (fro_sq <= 0.0 || !isfinite(fro_sq)) return 0.0f;
    return fabsf(scale) * (float)sqrt(fro_sq);
}

bool clsv2_lora_clamp_trust_region(float *A, float *B,
                                   uint32_t rank, uint32_t d_in, uint32_t d_out,
                                   float scale, float max_norm,
                                   float *out_norm_after) {
    float fn = clsv2_lora_fro_norm(A, B, rank, d_in, d_out, scale);
    if (max_norm <= 0.0f || fn <= max_norm) {
        if (out_norm_after) *out_norm_after = fn;
        return false;
    }
    float factor = sqrtf(max_norm / fn);
    size_t na = (size_t)rank * (size_t)d_in;
    size_t nb = (size_t)d_out * (size_t)rank;
    for (size_t i = 0; i < na; ++i) A[i] *= factor;
    for (size_t i = 0; i < nb; ++i) B[i] *= factor;
    if (out_norm_after) *out_norm_after = max_norm;
    return true;
}

static bool cholesky_factor_d(const double *G, double *L, uint32_t N) {
    memset(L, 0, (size_t)N * (size_t)N * sizeof(double));
    for (uint32_t i = 0; i < N; ++i) {
        for (uint32_t j = 0; j <= i; ++j) {
            double sum = G[(size_t)i * N + j];
            for (uint32_t k = 0; k < j; ++k) {
                sum -= L[(size_t)i * N + k] * L[(size_t)j * N + k];
            }
            if (i == j) {
                if (!(sum > 1e-12) || !isfinite(sum)) return false;
                L[(size_t)i * N + j] = sqrt(sum);
            } else {
                L[(size_t)i * N + j] = sum / L[(size_t)j * N + j];
            }
        }
    }
    return true;
}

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
                                         float *out_fro_norm) {
    if (!Z_in || !dY || !A_out || !B_out || N == 0 || d_in == 0 || d_out == 0) {
        return CLSV2_ERR_INVALID_ARG;
    }
    size_t nn = (size_t)N * (size_t)N;
    float *Z_hat = (float *)malloc((size_t)N * (size_t)d_in * sizeof(float));
    double *G    = (double *)calloc(nn, sizeof(double));
    double *Gr   = (double *)malloc(nn * sizeof(double));
    double *L    = (double *)malloc(nn * sizeof(double));
    double *y    = (double *)malloc((size_t)N * sizeof(double));
    double *u    = (double *)malloc((size_t)N * sizeof(double));
    if (!Z_hat || !G || !Gr || !L || !y || !u) {
        free(Z_hat); free(G); free(Gr); free(L); free(y); free(u);
        return CLSV2_ERR_NOMEM;
    }

    for (uint32_t i = 0; i < N; ++i) {
        const float *zr = Z_in + (size_t)i * d_in;
        float *zh = Z_hat + (size_t)i * d_in;
        if (precond_sqrt_opt) {
            for (uint32_t j = 0; j < d_in; ++j) zh[j] = zr[j] * precond_sqrt_opt[j];
        } else {
            memcpy(zh, zr, (size_t)d_in * sizeof(float));
        }
    }

    double trace_G = 0.0;
    for (uint32_t i = 0; i < N; ++i) {
        for (uint32_t j = i; j < N; ++j) {
            double v = (double)dot_f32(Z_hat + (size_t)i * d_in, Z_hat + (size_t)j * d_in, d_in);
            G[(size_t)i * N + j] = v;
            G[(size_t)j * N + i] = v;
            if (i == j) trace_G += v;
        }
    }

    double alpha = (double)ridge_frac * trace_G / (double)N;
    if (!(alpha > 1e-6) || !isfinite(alpha)) alpha = 1e-6;

    bool factored = false;
    for (int attempt = 0; attempt < 2; ++attempt) {
        memcpy(Gr, G, nn * sizeof(double));
        for (uint32_t i = 0; i < N; ++i) Gr[(size_t)i * N + i] += alpha;
        if (cholesky_factor_d(Gr, L, N)) {
            factored = true;
            break;
        }
        alpha *= 10.0;
    }
    if (!factored) {
        free(Z_hat); free(G); free(Gr); free(L); free(y); free(u);
        return CLSV2_ERR_INVALID_ARG;
    }

    /* Solve (Z_hat Z_hat^T + alpha I) U^T = dY^T for each output dimension o */
    for (uint32_t o = 0; o < d_out; ++o) {
        /* Forward solve L y = dY[:, o] */
        for (uint32_t i = 0; i < N; ++i) {
            double sum = (double)dY[(size_t)i * d_out + o];
            for (uint32_t k = 0; k < i; ++k) sum -= L[(size_t)i * N + k] * y[k];
            y[i] = sum / L[(size_t)i * N + i];
        }
        /* Backward solve L^T u = y */
        for (int32_t i = (int32_t)N - 1; i >= 0; --i) {
            double sum = y[i];
            for (uint32_t k = (uint32_t)i + 1u; k < N; ++k) sum -= L[(size_t)k * N + (uint32_t)i] * u[k];
            u[i] = sum / L[(size_t)i * N + (uint32_t)i];
        }
        for (uint32_t k = 0; k < N; ++k) {
            B_out[(size_t)o * N + k] = (float)((double)eta * u[k]);
        }
    }

    /* A_out[N, d_in] = Z_hat * diag(precond_sqrt) */
    for (uint32_t i = 0; i < N; ++i) {
        const float *zh = Z_hat + (size_t)i * d_in;
        float *ao = A_out + (size_t)i * d_in;
        if (precond_sqrt_opt) {
            for (uint32_t j = 0; j < d_in; ++j) ao[j] = zh[j] * precond_sqrt_opt[j];
        } else {
            memcpy(ao, zh, (size_t)d_in * sizeof(float));
        }
    }

    free(Z_hat); free(G); free(Gr); free(L); free(y); free(u);

    clsv2_lora_clamp_trust_region(A_out, B_out, N, d_in, d_out, 1.0f,
                                  trust_region_max_norm, out_fro_norm);
    return CLSV2_OK;
}

clsv2_status_t clsv2_woodbury_precond_from_activations(const float *Z_anchor,
                                                       uint32_t N_anc,
                                                       uint32_t d_in,
                                                       float gamma,
                                                       float lambda,
                                                       float *out_precond_sqrt) {
    if (!Z_anchor || !out_precond_sqrt || N_anc == 0 || d_in == 0) {
        return CLSV2_ERR_INVALID_ARG;
    }
    double *p0 = (double *)calloc((size_t)d_in, sizeof(double));
    if (!p0) return CLSV2_ERR_NOMEM;

    for (uint32_t n = 0; n < N_anc; ++n) {
        const float *row = Z_anchor + (size_t)n * (size_t)d_in;
        for (uint32_t j = 0; j < d_in; ++j) {
            double v = (double)row[j];
            p0[j] += v * v;
        }
    }
    double inv_n = 1.0 / (double)N_anc;
    double mean_p0 = 0.0;
    for (uint32_t j = 0; j < d_in; ++j) {
        double e_z2 = p0[j] * inv_n;
        double val = 1.0 / ((double)gamma * e_z2 + (double)lambda);
        p0[j] = val;
        mean_p0 += val;
    }
    mean_p0 /= (double)d_in;
    if (!(mean_p0 > 0.0) || !isfinite(mean_p0)) {
        free(p0);
        for (uint32_t j = 0; j < d_in; ++j) out_precond_sqrt[j] = 1.0f;
        return CLSV2_OK;
    }
    for (uint32_t j = 0; j < d_in; ++j) {
        out_precond_sqrt[j] = (float)sqrt(p0[j] / mean_p0);
    }
    free(p0);
    return CLSV2_OK;
}

size_t clsv2_woodbury_gain_weights(const float *nll_nokv,
                                   const float *nll_kv,
                                   size_t len,
                                   float min_gain,
                                   float *out_weights) {
    if (!nll_nokv || !nll_kv || !out_weights || len == 0) return 0u;
    size_t active = 0u;
    for (size_t k = 0; k < len; ++k) {
        float s = nll_nokv[k] - nll_kv[k];
        if (s > min_gain) {
            float c = s * 0.5f;
            if (c < 0.2f) c = 0.2f;
            if (c > 1.0f) c = 1.0f;
            out_weights[k] = sqrtf(c);
            ++active;
        } else {
            out_weights[k] = 0.0f;
        }
    }
    return active;
}

/* =========================================================================
 * Synaptic habituation token-level gating (parity with neocortex.py)
 * ========================================================================= */

bool clsv2_ttt_chunk_weights_ex(const float *ce_per_tok,
                                const uint8_t *is_noise_opt,
                                const float *w_chunk_opt,
                                size_t n,
                                float hab_skip_nll,
                                float hab_tok_nll,
                                float *out_weights,
                                float *out_chunk_nll,
                                float *out_loss_gate) {
    if (!ce_per_tok || n == 0 || !out_weights) return false;

    /* A4: reference neocortex.py:781-843 multiplicative per-token w_chunk path. */
    if (w_chunk_opt) {
        double sum_w = 0.0;
        for (size_t i = 0; i < n; ++i) sum_w += (double)w_chunk_opt[i];
        double mean_w = sum_w / (double)n;
        if (mean_w < 0.05 || sum_w < 1e-3) {
            if (out_chunk_nll) *out_chunk_nll = 0.0f;
            if (out_loss_gate) *out_loss_gate = 0.0f;
            memset(out_weights, 0, n * sizeof(float));
            return false;
        }
        double denom_nll = (sum_w > 1.0) ? sum_w : 1.0;
        double sum_nll = 0.0;
        for (size_t i = 0; i < n; ++i)
            sum_nll += (double)ce_per_tok[i] * (double)w_chunk_opt[i];
        float chunk_nll = (float)(sum_nll / denom_nll);
        if (out_chunk_nll) *out_chunk_nll = chunk_nll;
        if (chunk_nll < hab_skip_nll) {
            if (out_loss_gate) *out_loss_gate = 0.0f;
            memset(out_weights, 0, n * sizeof(float));
            return false;
        }
        double sum_eff = 0.0;
        for (size_t i = 0; i < n; ++i) {
            float z = (ce_per_tok[i] - hab_tok_nll) / 0.25f;
            float hab_tok = 1.0f / (1.0f + expf(-z));
            float eff_w = w_chunk_opt[i] * hab_tok;
            out_weights[i] = eff_w;
            sum_eff += (double)eff_w;
        }
        float denom = (sum_eff > 1.0) ? (float)sum_eff : 1.0f;
        float inv = 1.0f / denom;
        for (size_t i = 0; i < n; ++i) out_weights[i] *= inv;
        if (out_loss_gate) {
            float lg = (chunk_nll - hab_skip_nll) / 1.15f;
            if (lg < 0.05f) lg = 0.05f;
            if (lg > 1.0f)  lg = 1.0f;
            *out_loss_gate = lg;
        }
        return true;
    }

    double sum_nll = 0.0;
    double sum_g = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double g = (is_noise_opt && is_noise_opt[i]) ? 0.0 : 1.0;
        sum_nll += (double)ce_per_tok[i] * g;
        sum_g += g;
    }
    float chunk_nll = (sum_g > 0.0) ? (float)(sum_nll / sum_g) : 0.0f;
    if (out_chunk_nll) *out_chunk_nll = chunk_nll;
    if (chunk_nll < hab_skip_nll) {
        if (out_loss_gate) *out_loss_gate = 0.0f;
        memset(out_weights, 0, n * sizeof(float));
        return false;
    }
    double sum_w = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (is_noise_opt && is_noise_opt[i]) {
            out_weights[i] = 0.0f;
            continue;
        }
        float z = (ce_per_tok[i] - hab_tok_nll) / 0.25f;
        float sig = 1.0f / (1.0f + expf(-z));
        out_weights[i] = sig;
        sum_w += (double)sig;
    }
    float denom = (sum_w > 1.0) ? (float)sum_w : 1.0f;
    float inv = 1.0f / denom;
    for (size_t i = 0; i < n; ++i) out_weights[i] *= inv;
    if (out_loss_gate) {
        float lg = (chunk_nll - hab_skip_nll) / 1.15f;
        if (lg < 0.05f) lg = 0.05f;
        if (lg > 1.0f)  lg = 1.0f;
        *out_loss_gate = lg;
    }
    return true;
}

bool clsv2_ttt_chunk_weights(const float *ce_per_tok,
                             const uint8_t *is_noise_opt,
                             size_t n,
                             float hab_skip_nll,
                             float hab_tok_nll,
                             float *out_weights,
                             float *out_chunk_nll,
                             float *out_loss_gate) {
    return clsv2_ttt_chunk_weights_ex(ce_per_tok, is_noise_opt, NULL, n,
                                      hab_skip_nll, hab_tok_nll,
                                      out_weights, out_chunk_nll, out_loss_gate);
}

/* =========================================================================
 * Shingle novelty tracker (synaptic habituation)
 * ========================================================================= */

clsv2_status_t clsv2_shingle_set_init(clsv2_shingle_set_t *ss, size_t capacity) {
    if (!ss || capacity < 16u) return CLSV2_ERR_INVALID_ARG;
    size_t cap = 16u;
    while (cap < capacity) cap <<= 1;
    ss->slots = (uint64_t *)calloc(cap, sizeof(uint64_t));
    ss->used  = (uint8_t *)calloc(cap, 1);
    if (!ss->slots || !ss->used) {
        clsv2_shingle_set_free(ss);
        return CLSV2_ERR_NOMEM;
    }
    ss->capacity = cap;
    ss->count = 0;
    return CLSV2_OK;
}

void clsv2_shingle_set_free(clsv2_shingle_set_t *ss) {
    if (!ss) return;
    free(ss->slots);
    free(ss->used);
    memset(ss, 0, sizeof(*ss));
}

void clsv2_shingle_set_reset(clsv2_shingle_set_t *ss) {
    if (!ss || !ss->used) return;
    memset(ss->used, 0, ss->capacity);
    ss->count = 0;
}

float clsv2_chunk_shingle_novelty(const int32_t *tokens, size_t len,
                                  clsv2_shingle_set_t *seen,
                                  uint32_t shingle_len, uint32_t stride) {
    if (!tokens || !seen || !seen->slots || shingle_len == 0 || len < shingle_len) return 1.0f;
    if (stride == 0) stride = 1u;
    size_t mask = seen->capacity - 1u;
    size_t total = 0, novel = 0;
    size_t max_fill = (seen->capacity * 3u) / 4u;

    for (size_t i = 0; i + shingle_len <= len; i += stride) {
        uint64_t h = clsv2_fnv1a_64((const uint8_t *)(tokens + i),
                                    (size_t)shingle_len * sizeof(int32_t),
                                    0x517cc1b727220a95ULL);
        ++total;
        size_t pos = (size_t)h & mask;
        bool found = false;
        for (size_t probe = 0; probe < seen->capacity; ++probe) {
            if (!seen->used[pos]) break;
            if (seen->slots[pos] == h) { found = true; break; }
            pos = (pos + 1u) & mask;
        }
        if (!found) {
            ++novel;
            if (seen->count < max_fill && !seen->used[pos]) {
                seen->used[pos] = 1u;
                seen->slots[pos] = h;
                ++seen->count;
            }
        }
    }
    return (total > 0) ? ((float)novel / (float)total) : 1.0f;
}

/* =========================================================================
 * INT8 symmetric packing & serialization
 * ========================================================================= */

static float quantize_int8_sym_vec(const float *src, size_t n, int8_t *dst) {
    float max_abs = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float a = fabsf(src[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs < 1e-12f) {
        memset(dst, 0, n);
        return 0.0f;
    }
    float scale = max_abs / 127.0f;
    float inv = 1.0f / scale;
    for (size_t i = 0; i < n; ++i) {
        float q = roundf(src[i] * inv);
        if (q > 127.0f) q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        dst[i] = (int8_t)q;
    }
    return scale;
}

void clsv2_packed_neocortex_free(clsv2_packed_neocortex_t *pn) {
    if (!pn) return;
    clsv2_neocortex_plan_free(&pn->plan);
    free(pn->q_weights);
    free(pn->scales);
    memset(pn, 0, sizeof(*pn));
}

uint64_t clsv2_packed_neocortex_exact_bytes(const clsv2_packed_neocortex_t *pn) {
    if (!pn) return 0;
    return (uint64_t)pn->q_len + (uint64_t)pn->num_scales * sizeof(float);
}

clsv2_status_t clsv2_neocortex_pack_int8(const clsv2_neocortex_plan_t *plan,
                                         const clsv2_lora_adapter_t *adapters,
                                         float lora_scale,
                                         bool is_zero,
                                         clsv2_packed_neocortex_t *out_pn) {
    if (!plan || !out_pn) return CLSV2_ERR_INVALID_ARG;
    memset(out_pn, 0, sizeof(*out_pn));
    out_pn->plan.rank = plan->rank;
    out_pn->plan.budget_bytes = plan->budget_bytes;
    out_pn->plan.num_targets = plan->num_targets;
    out_pn->plan.total_lora_params = plan->total_lora_params;
    out_pn->plan.estimated_packed_bytes = plan->estimated_packed_bytes;
    out_pn->is_zero = is_zero;

    if (plan->rank == 0 || plan->num_targets == 0) return CLSV2_OK;
    if (!adapters) return CLSV2_ERR_INVALID_ARG;

    out_pn->plan.targets = (clsv2_target_spec_t *)calloc(plan->num_targets, sizeof(clsv2_target_spec_t));
    out_pn->q_len = (size_t)plan->total_lora_params;
    out_pn->num_scales = plan->num_targets * 2u;
    out_pn->q_weights = (int8_t *)calloc(out_pn->q_len, 1);
    out_pn->scales = (float *)calloc(out_pn->num_scales, sizeof(float));
    if (!out_pn->plan.targets || !out_pn->q_weights || !out_pn->scales) {
        clsv2_packed_neocortex_free(out_pn);
        return CLSV2_ERR_NOMEM;
    }
    memcpy(out_pn->plan.targets, plan->targets, plan->num_targets * sizeof(clsv2_target_spec_t));

    size_t off = 0;
    for (size_t i = 0; i < plan->num_targets; ++i) {
        size_t na = (size_t)plan->rank * (size_t)plan->targets[i].d_in;
        size_t nb = (size_t)plan->targets[i].d_out * (size_t)plan->rank;
        float sa = quantize_int8_sym_vec(adapters[i].A, na, out_pn->q_weights + off);
        off += na;
        float sb = quantize_int8_sym_vec(adapters[i].B, nb, out_pn->q_weights + off);
        off += nb;
        out_pn->scales[i * 2u]      = sa;
        out_pn->scales[i * 2u + 1u] = sb * lora_scale;
    }
    return CLSV2_OK;
}

/* A25: match reference neocortex.py:689-703 factoring. The packed B scale already
 * contains lora_scale (scales[2i+1] = sB * lora_scale); warm-start removes it
 * (inv_scale), applies retention_decay to B only, and leaves A untouched. The
 * caller re-applies lora_scale at pack time. */
clsv2_status_t clsv2_neocortex_unpack_f32(const clsv2_packed_neocortex_t *pn,
                                          clsv2_lora_adapter_t *out_adapters,
                                          float retention_decay,
                                          float lora_scale) {
    if (!pn || !out_adapters) return CLSV2_ERR_INVALID_ARG;
    float inv_scale = 1.0f / (fabsf(lora_scale) > 1e-8f ? fabsf(lora_scale) : 1e-8f);
    float decay = retention_decay;
    if (decay < 0.0f) decay = 0.0f;
    if (decay > 1.0f) decay = 1.0f;
    size_t off = 0;
    for (size_t i = 0; i < pn->plan.num_targets; ++i) {
        uint32_t r = pn->plan.rank;
        uint32_t di = pn->plan.targets[i].d_in;
        uint32_t dout = pn->plan.targets[i].d_out;
        size_t na = (size_t)r * (size_t)di;
        size_t nb = (size_t)dout * (size_t)r;
        clsv2_status_t st = clsv2_lora_init(&out_adapters[i], di, dout, r, 0.0f, 0);
        if (st != CLSV2_OK) return st;
        float sa = pn->scales[i * 2u];
        float sb = pn->scales[i * 2u + 1u] * inv_scale * decay;
        for (size_t j = 0; j < na; ++j) out_adapters[i].A[j] = (float)pn->q_weights[off + j] * sa;
        off += na;
        for (size_t j = 0; j < nb; ++j) out_adapters[i].B[j] = (float)pn->q_weights[off + j] * sb;
        off += nb;
    }
    return CLSV2_OK;
}

clsv2_status_t clsv2_neocortex_serialize(const clsv2_packed_neocortex_t *pn,
                                         uint8_t *out, size_t cap, size_t *out_len) {
    if (!pn || !out_len) return CLSV2_ERR_INVALID_ARG;
    size_t nt = pn->plan.num_targets;
    size_t need = 8u + 24u + nt * sizeof(clsv2_target_spec_t) +
                  pn->q_len + pn->num_scales * sizeof(float);
    *out_len = need;
    if (!out || cap < need) return CLSV2_ERR_BUFFER_TOO_SMALL;

    uint8_t *p = out;
    memcpy(p, NEO_MAGIC, 8); p += 8;
    uint32_t nt32 = (uint32_t)nt;
    uint32_t z32 = pn->is_zero ? 1u : 0u;
    memcpy(p, &nt32, 4); p += 4;
    memcpy(p, &pn->plan.rank, 4); p += 4;
    memcpy(p, &pn->plan.budget_bytes, 8); p += 8;
    uint64_t qlen64 = (uint64_t)pn->q_len;
    memcpy(p, &qlen64, 8); p += 8;
    if (nt > 0) {
        memcpy(p, pn->plan.targets, nt * sizeof(clsv2_target_spec_t));
        p += nt * sizeof(clsv2_target_spec_t);
    }
    if (pn->q_len > 0) { memcpy(p, pn->q_weights, pn->q_len); p += pn->q_len; }
    if (pn->num_scales > 0) {
        memcpy(p, pn->scales, pn->num_scales * sizeof(float));
        p += pn->num_scales * sizeof(float);
    }
    (void)z32;
    return CLSV2_OK;
}

clsv2_status_t clsv2_neocortex_deserialize(const uint8_t *data, size_t len,
                                           clsv2_packed_neocortex_t *out_pn) {
    if (!data || !out_pn || len < 32u) return CLSV2_ERR_BAD_FORMAT;
    if (memcmp(data, NEO_MAGIC, 8) != 0) return CLSV2_ERR_BAD_FORMAT;
    memset(out_pn, 0, sizeof(*out_pn));

    const uint8_t *p = data + 8;
    uint32_t nt32 = 0, rank = 0;
    uint64_t budget = 0, qlen = 0;
    memcpy(&nt32, p, 4); p += 4;
    memcpy(&rank, p, 4); p += 4;
    memcpy(&budget, p, 8); p += 8;
    memcpy(&qlen, p, 8); p += 8;

    size_t need = 32u + (size_t)nt32 * sizeof(clsv2_target_spec_t) +
                  (size_t)qlen + (size_t)nt32 * 2u * sizeof(float);
    if (len < need) return CLSV2_ERR_BAD_FORMAT;

    out_pn->plan.num_targets = nt32;
    out_pn->plan.rank = rank;
    out_pn->plan.budget_bytes = budget;
    out_pn->plan.total_lora_params = qlen;
    out_pn->q_len = (size_t)qlen;
    out_pn->num_scales = (size_t)nt32 * 2u;
    out_pn->is_zero = (qlen == 0);

    if (nt32 > 0) {
        out_pn->plan.targets = (clsv2_target_spec_t *)calloc(nt32, sizeof(clsv2_target_spec_t));
        if (!out_pn->plan.targets) { clsv2_packed_neocortex_free(out_pn); return CLSV2_ERR_NOMEM; }
        memcpy(out_pn->plan.targets, p, (size_t)nt32 * sizeof(clsv2_target_spec_t));
        p += (size_t)nt32 * sizeof(clsv2_target_spec_t);
    }
    if (qlen > 0) {
        out_pn->q_weights = (int8_t *)malloc((size_t)qlen);
        if (!out_pn->q_weights) { clsv2_packed_neocortex_free(out_pn); return CLSV2_ERR_NOMEM; }
        memcpy(out_pn->q_weights, p, (size_t)qlen);
        p += (size_t)qlen;
    }
    if (out_pn->num_scales > 0) {
        out_pn->scales = (float *)malloc(out_pn->num_scales * sizeof(float));
        if (!out_pn->scales) { clsv2_packed_neocortex_free(out_pn); return CLSV2_ERR_NOMEM; }
        memcpy(out_pn->scales, p, out_pn->num_scales * sizeof(float));
    }
    return CLSV2_OK;
}
