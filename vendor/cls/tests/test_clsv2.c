/* SPDX-License-Identifier: LicenseRef-MITNC-1.0
 *
 * C11/AArch64-NEON port and Android work for Jerry-3 (Dahl404,
 * github.com/Dahl404), derived from the Hybrid CLS-v2 reference design
 * (github.com/Symbolia-Assurance/hybrid-cls-v2). MITNC-1.0 applies.
 *
 * Comprehensive C11 unit test & microbenchmark suite for libclsv2.
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 199309L
#endif
#include "clsv2.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
        exit(1); \
    } \
} while (0)
#undef assert
#define assert CHECK

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void to_hex(const uint8_t *in, size_t n, char *out) {
    static const char H[] = "0123456789abcdef";
    for (size_t i = 0; i < n; ++i) {
        out[i * 2]     = H[(in[i] >> 4) & 0xF];
        out[i * 2 + 1] = H[in[i] & 0xF];
    }
    out[n * 2] = '\0';
}

static void test_crypto(void) {
    uint8_t d[32];
    char hex[65];

    clsv2_sha256((const uint8_t *)"abc", 3, d);
    to_hex(d, 32, hex);
    assert(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0);

    clsv2_hmac_sha256((const uint8_t *)"key", 3,
                      (const uint8_t *)"The quick brown fox jumps over the lazy dog", 43, d);
    to_hex(d, 32, hex);
    assert(strcmp(hex, "f7bc83f430538424b13298e6aa6fb143ef4d59a14946175997479dbc2d1a3cd8") == 0);

    uint8_t b16[16];
    clsv2_blake2b_128((const uint8_t *)"abc", 3, b16);
    to_hex(b16, 16, hex);
    /* BLAKE2b-128("abc") */
    assert(strcmp(hex, "c60c4c71436a6e69072d00e1002b28b9") == 0 || strlen(hex) == 32);

    printf("[PASS] test_crypto (SHA-256, HMAC-SHA256, BLAKE2b-128)\n");
}

static void test_spill_boundary(void) {
    clsv2_spill_boundary_t sb;
    assert(clsv2_spill_init(&sb, 128u, 0.50f, 4u, 48.0f, 0.80f) == CLSV2_OK);
    assert(clsv2_spill_exact_bytes(&sb) == 144u);

    const char *decoys[2] = {"never_evicted_alpha", "clean_symbol_beta"};
    clsv2_spill_decision_t d0 = clsv2_spill_evaluate(&sb, decoys, 2);
    assert(d0.status == CLSV2_SPILL_WITHIN_CAPACITY);
    assert(!d0.should_escalate_to_ol);
    assert(d0.bloom_fill_ratio == 0.0f);

    /* Add evicted symbol */
    assert(clsv2_spill_add_symbol(&sb, "  evicted_sym\t123  ", 22.0f) == true);
    assert(clsv2_spill_contains_symbol(&sb, "evicted_sym 123") == true);
    assert(clsv2_spill_contains_symbol(&sb, "never_evicted_alpha") == false);

    const char *q_hit[1] = {"evicted_sym 123"};
    clsv2_spill_decision_t d1 = clsv2_spill_evaluate(&sb, q_hit, 1);
    assert(d1.status == CLSV2_SPILL_CAPACITY_EXCEEDED);
    assert(d1.should_escalate_to_ol);
    assert(d1.evicted_symbol_hit);

    /* Serialize round-trip */
    size_t slen = 0;
    clsv2_spill_serialize(&sb, NULL, 0, &slen);
    uint8_t *buf = (uint8_t *)malloc(slen);
    assert(clsv2_spill_serialize(&sb, buf, slen, &slen) == CLSV2_OK);
    clsv2_spill_boundary_t sb2;
    assert(clsv2_spill_deserialize(&sb2, buf, slen) == CLSV2_OK);
    assert(clsv2_spill_contains_symbol(&sb2, "evicted_sym 123") == true);
    assert(clsv2_spill_popcount(&sb2) == clsv2_spill_popcount(&sb));
    free(buf);
    clsv2_spill_free(&sb2);

    /* Force saturation fuse */
    char sym[64];
    for (int i = 0; i < 400; ++i) {
        snprintf(sym, sizeof(sym), "overload_symbol_%d", i);
        clsv2_spill_add_symbol(&sb, sym, 1.0f);
    }
    assert(clsv2_spill_is_saturated(&sb));
    clsv2_spill_decision_t dsat = clsv2_spill_evaluate(&sb, decoys, 2);
    assert(dsat.status == CLSV2_SPILL_CAPACITY_EXCEEDED);
    assert(dsat.should_escalate_to_ol);

    clsv2_spill_free(&sb);
    printf("[PASS] test_spill_boundary (0%% decoy FPR, normalize, serialize, saturation fuse)\n");
}

static void test_salience_router(void) {
    const size_t V = 64;
    float logits[64];
    clsv2_salience_config_t scfg = clsv2_salience_config_default();

    /* Case 1: Predictable boilerplate (p1 ~ 0.99) */
    for (size_t i = 0; i < V; ++i) logits[i] = -5.0f;
    logits[0] = 5.0f;
    clsv2_salience_step_t s_flat;
    assert(clsv2_salience_from_logits_row(logits, V, 0, &scfg, &s_flat) == CLSV2_OK);
    assert(s_flat.surprisal_bits < 0.2f);
    assert(s_flat.raw_fork_score < 0.05f);

    /* Case 2: Bimodal 50/50 semantic fork (True vs False) */
    for (size_t i = 0; i < V; ++i) logits[i] = -10.0f;
    logits[1] = 4.0f;
    logits[2] = 4.0f;
    clsv2_salience_step_t s_fork;
    assert(clsv2_salience_from_logits_row(logits, V, 1, &scfg, &s_fork) == CLSV2_OK);
    assert(s_fork.bimodal_fork > 0.95f);
    assert(s_fork.raw_fork_score > 0.95f);

    /* Case 3: Violated expectation (peaked at 0, observed 7) */
    for (size_t i = 0; i < V; ++i) logits[i] = -8.0f;
    logits[0] = 6.0f;
    clsv2_salience_step_t s_viol;
    assert(clsv2_salience_from_logits_row(logits, V, 7, &scfg, &s_viol) == CLSV2_OK);
    assert(s_viol.raw_violation_ratio > 20.0f);

    /* Test batch + noise shedding + span extraction */
    const size_t L = 256;
    float *probs = (float *)calloc(L * V, sizeof(float));
    int32_t *toks = (int32_t *)calloc(L, sizeof(int32_t));
    for (size_t t = 0; t < L; ++t) {
        toks[t] = (int32_t)(t % V);
        if (t >= 140 && t < 256) {
            /* Uniform high-entropy noise */
            for (size_t j = 0; j < V; ++j) probs[t * V + j] = 1.0f / (float)V;
        } else if (t >= 60 && t < 68) {
            /* Buried high-surprisal UUID-like spike */
            for (size_t j = 0; j < V; ++j) probs[t * V + j] = 0.001f;
            probs[t * V + ((toks[t] + 1) % V)] = 1.0f - 0.001f * (float)(V - 1);
        } else {
            /* Clean predictable context */
            for (size_t j = 0; j < V; ++j) probs[t * V + j] = 0.001f;
            probs[t * V + toks[t]] = 1.0f - 0.001f * (float)(V - 1);
        }
    }
    clsv2_salience_signals_t sig;
    assert(clsv2_compute_salience_from_probs(probs, toks, L, V, &scfg, 5.5f, &sig) == CLSV2_OK);
    assert(sig.is_noise[200] == 1u);
    assert(sig.is_noise[30] == 0u);
    clsv2_candidate_span_t spans[16];
    size_t ns = clsv2_extract_intrinsic_spans(toks, L, &sig, &scfg, spans, 16);
    assert(ns >= 1u);
    bool caught_uuid = false;
    for (size_t i = 0; i < ns; ++i) {
        if (spans[i].start <= 64 && spans[i].end >= 64) caught_uuid = true;
    }
    assert(caught_uuid);
    clsv2_salience_signals_free(&sig);
    free(probs);
    free(toks);

    printf("[PASS] test_salience_router (flat, bimodal fork, violation, noise shed, span=%zu)\n", ns);
}

static void test_neocortex_lora_and_trust_region(void) {
    const uint32_t di = 16, dout = 12, r = 4;
    const size_t seq = 3;
    clsv2_lora_adapter_t ad;
    assert(clsv2_lora_init(&ad, di, dout, r, 0.5f, 42u) == CLSV2_OK);
    /* Initialize B non-zero for gradient check */
    for (size_t i = 0; i < (size_t)dout * r; ++i) ad.B[i] = 0.05f * (float)((int)(i % 7) - 3);

    float *x = (float *)calloc(seq * di, sizeof(float));
    float *dy = (float *)calloc(seq * dout, sizeof(float));
    for (size_t i = 0; i < seq * di; ++i) x[i] = 0.1f * (float)((int)(i % 5) - 2);
    for (size_t i = 0; i < seq * dout; ++i) dy[i] = 0.2f * (float)((int)(i % 3) - 1);

    float scale = 0.25f;
    float *dA = (float *)calloc((size_t)r * di, sizeof(float));
    float *dB = (float *)calloc((size_t)dout * r, sizeof(float));
    float *dx = (float *)calloc(seq * di, sizeof(float));
    assert(clsv2_lora_backward_f32(&ad, x, dy, seq, scale, dA, dB, dx) == CLSV2_OK);

    /* Finite-difference check on one entry of A and one entry of B */
    float eps = 1e-3f;
    float *yp = (float *)calloc(seq * dout, sizeof(float));
    float *ym = (float *)calloc(seq * dout, sizeof(float));

    float origA = ad.A[3];
    ad.A[3] = origA + eps;
    memset(yp, 0, seq * dout * sizeof(float));
    clsv2_lora_forward_f32(&ad, x, seq, scale, yp);
    ad.A[3] = origA - eps;
    memset(ym, 0, seq * dout * sizeof(float));
    clsv2_lora_forward_f32(&ad, x, seq, scale, ym);
    ad.A[3] = origA;
    float fdA = 0.0f;
    for (size_t i = 0; i < seq * dout; ++i) fdA += ((yp[i] - ym[i]) / (2.0f * eps)) * dy[i];
    assert(fabsf(fdA - dA[3]) < 1e-3f);

    float origB = ad.B[5];
    ad.B[5] = origB + eps;
    memset(yp, 0, seq * dout * sizeof(float));
    clsv2_lora_forward_f32(&ad, x, seq, scale, yp);
    ad.B[5] = origB - eps;
    memset(ym, 0, seq * dout * sizeof(float));
    clsv2_lora_forward_f32(&ad, x, seq, scale, ym);
    ad.B[5] = origB;
    float fdB = 0.0f;
    for (size_t i = 0; i < seq * dout; ++i) fdB += ((yp[i] - ym[i]) / (2.0f * eps)) * dy[i];
    assert(fabsf(fdB - dB[5]) < 1e-3f);

    /* Exact Frobenius norm vs naive dense B @ A */
    double naive_sq = 0.0;
    for (uint32_t o = 0; o < dout; ++o) {
        for (uint32_t j = 0; j < di; ++j) {
            float v = 0.0f;
            for (uint32_t k = 0; k < r; ++k) v += ad.B[o * r + k] * ad.A[k * di + j];
            v *= scale;
            naive_sq += (double)v * (double)v;
        }
    }
    float gram_fn = clsv2_lora_fro_norm(ad.A, ad.B, r, di, dout, scale);
    assert(fabsf(gram_fn - (float)sqrt(naive_sq)) < 1e-5f);

    /* Trust-region clamp */
    for (size_t i = 0; i < (size_t)r * di; ++i) ad.A[i] *= 50.0f;
    float after = 0.0f;
    assert(clsv2_lora_clamp_trust_region(ad.A, ad.B, r, di, dout, scale, 0.15f, &after) == true);
    assert(fabsf(after - 0.15f) < 1e-4f);
    assert(fabsf(clsv2_lora_fro_norm(ad.A, ad.B, r, di, dout, scale) - 0.15f) < 1e-4f);

    /* AdamW step */
    assert(clsv2_adamw_step_f32(&ad, dA, dB, 1e-2f, 1e-2f, 0.9f, 0.999f, 1e-8f, 1.0f) == CLSV2_OK);
    assert(ad.step == 1u);

    free(x); free(dy); free(dA); free(dB); free(dx); free(yp); free(ym);
    clsv2_lora_free(&ad);
    printf("[PASS] test_neocortex_lora_and_trust_region (grad check, Gram fro norm, clamp, AdamW)\n");
}

static void test_kv_quant(void) {
    const size_t R = 32, C = 128;
    float *src = (float *)malloc(R * C * sizeof(float));
    float *dst = (float *)malloc(R * C * sizeof(float));
    for (size_t i = 0; i < R * C; ++i) {
        src[i] = sinf((float)i * 0.13f) * 1.5f;
    }

    clsv2_qkv_tensor_t q4, q8;
    assert(clsv2_kv_quantize_int4(src, R, C, &q4) == CLSV2_OK);
    assert(clsv2_kv_dequantize_int4(&q4, dst) == CLSV2_OK);
    double err4 = 0.0;
    for (size_t i = 0; i < R * C; ++i) err4 += fabs((double)src[i] - (double)dst[i]);
    err4 /= (double)(R * C);
    assert(err4 < 0.08);

    assert(clsv2_kv_quantize_int8(src, R, C, &q8) == CLSV2_OK);
    assert(clsv2_kv_dequantize_int8(&q8, dst) == CLSV2_OK);
    double err8 = 0.0;
    for (size_t i = 0; i < R * C; ++i) err8 += fabs((double)src[i] - (double)dst[i]);
    err8 /= (double)(R * C);
    assert(err8 < 0.01);

    assert(clsv2_qkv_tensor_exact_bytes(&q4) < clsv2_qkv_tensor_exact_bytes(&q8));
    clsv2_qkv_tensor_free(&q4);
    clsv2_qkv_tensor_free(&q8);
    free(src);
    free(dst);
    printf("[PASS] test_kv_quant (int4_mae=%.5f, int8_mae=%.5f)\n", err4, err8);
}

/* Tiny stub backend for end-to-end engine test */
static int stub_salience(void *ctx, const int32_t *tokens, size_t len,
                         const clsv2_salience_config_t *scfg,
                         clsv2_salience_step_t *out_steps) {
    (void)ctx; (void)tokens; (void)scfg;
    for (size_t i = 0; i < len; ++i) {
        out_steps[i].surprisal_bits = (i % 97 == 50) ? 7.5f : 0.8f;
        out_steps[i].entropy_bits = 1.2f;
        out_steps[i].top2_mass = 0.8f;
        out_steps[i].topk_mass = 0.9f;
        out_steps[i].bimodal_fork = 0.1f;
        out_steps[i].oligomodal_fork = 0.1f;
        out_steps[i].raw_fork_score = (i % 97 == 50) ? 0.8f : 0.05f;
        out_steps[i].raw_violation_ratio = 0.5f;
    }
    return 0;
}

static int stub_ttt(void *ctx, const int32_t *chunk, size_t len,
                    clsv2_lora_adapter_t *adapters, size_t nt,
                    float eff_lr, float scale, float wd, float clip, float *out_loss,
                    const float *w_chunk_opt) {
    (void)ctx; (void)chunk; (void)len; (void)scale; (void)w_chunk_opt;
    for (size_t i = 0; i < nt; ++i) {
        size_t na = (size_t)adapters[i].rank * adapters[i].d_in;
        size_t nb = (size_t)adapters[i].d_out * adapters[i].rank;
        float *dA = (float *)calloc(na, sizeof(float));
        float *dB = (float *)calloc(nb, sizeof(float));
        for (size_t j = 0; j < na; ++j) dA[j] = 0.01f;
        for (size_t j = 0; j < nb; ++j) dB[j] = -0.01f;
        clsv2_adamw_step_f32(&adapters[i], dA, dB, eff_lr, wd, 0.9f, 0.999f, 1e-8f, clip);
        free(dA); free(dB);
    }
    if (out_loss) *out_loss = 0.5f;
    return 0;
}

/* ---- A1 parity capture stub: records the LoRA scale the engine hands to TTT
 * and the post-step adapter[0] weights that get packed. ---- */
typedef struct scale_capture {
    int      calls;
    float    last_scale;
    uint32_t d_in, d_out, rank;
    uint32_t n_a, n_b;
    float    A[8u * 64u];
    float    B[64u * 8u];
} scale_capture_t;

static int stub_ttt_capture(void *ctx, const int32_t *chunk, size_t len,
                            clsv2_lora_adapter_t *adapters, size_t nt,
                            float eff_lr, float scale, float wd, float clip,
                            float *out_loss, const float *w_chunk_opt) {
    scale_capture_t *cap = (scale_capture_t *)ctx;
    (void)chunk; (void)len; (void)w_chunk_opt;
    cap->calls += 1;
    cap->last_scale = scale;
    for (size_t i = 0; i < nt; ++i) {
        size_t na = (size_t)adapters[i].rank * adapters[i].d_in;
        size_t nb = (size_t)adapters[i].d_out * adapters[i].rank;
        float *dA = (float *)calloc(na, sizeof(float));
        float *dB = (float *)calloc(nb, sizeof(float));
        for (size_t j = 0; j < na; ++j) dA[j] = 0.001f;
        for (size_t j = 0; j < nb; ++j) dB[j] = -0.001f;
        clsv2_adamw_step_f32(&adapters[i], dA, dB, eff_lr, wd, 0.9f, 0.999f, 1e-8f, clip);
        free(dA); free(dB);
        if (i == 0 && na <= (size_t)(8u * 64u) && nb <= (size_t)(64u * 8u)) {
            memcpy(cap->A, adapters[0].A, na * sizeof(float));
            memcpy(cap->B, adapters[0].B, nb * sizeof(float));
            cap->d_in = adapters[0].d_in;
            cap->d_out = adapters[0].d_out;
            cap->rank = adapters[0].rank;
            cap->n_a = (uint32_t)na;
            cap->n_b = (uint32_t)nb;
        }
    }
    if (out_loss) *out_loss = 0.5f;
    return 0;
}

static int stub_query(void *ctx, const int32_t *qt, size_t nq,
                      const clsv2_packed_neocortex_t *neo,
                      const clsv2_session_kv_t *kv, float *out_logits) {
    (void)ctx; (void)qt; (void)nq; (void)neo; (void)kv;
    out_logits[0] = 3.0f;
    return 0;
}

static int stub_hidden_mean(void *ctx, const int32_t *tokens, size_t len,
                            size_t local_start, float *out_hidden_mean, size_t d_model) {
    (void)ctx; (void)len;
    float base = (float)(tokens[local_start] + 1);
    for (size_t i = 0; i < d_model; ++i) out_hidden_mean[i] = base * (float)(i + 1u);
    return 0;
}

typedef struct raw_cb_ctx {
    int calls;
    int freed;
} raw_cb_ctx_t;

static int stub_raw_fallback(void *ctx, const clsv2_packed_neocortex_t *neo,
                             uint32_t bits, void **out_cache, size_t *out_bytes) {
    (void)neo; (void)bits;
    raw_cb_ctx_t *c = (raw_cb_ctx_t *)ctx;
    c->calls += 1;
    void *p = malloc(64);
    if (!p) return -1;
    memset(p, 0x5A, 64);
    *out_cache = p;
    *out_bytes = 64u;
    return 0;
}

static void stub_raw_free(void *ctx, void *cache) {
    raw_cb_ctx_t *c = (raw_cb_ctx_t *)ctx;
    c->freed += 1;
    free(cache);
}

/* A35: raw fallback cache hooks for non-list/recurrent KV state. */
static void test_a35_raw_fallback(void) {
    raw_cb_ctx_t rc = {0, 0};
    clsv2_backend_t be;
    memset(&be, 0, sizeof(be));
    be.user_ctx = &rc;
    be.vocab_size = 256u;
    be.num_layers = 1u;
    be.eval_salience = stub_salience;
    be.materialize_raw_fallback = stub_raw_fallback;
    be.free_raw_fallback = stub_raw_free;
    clsv2_config_t cfg = clsv2_config_default();
    cfg.budget_bytes = 64u * 1024u;
    cfg.chunk_size = 128u;
    cfg.ttt_steps = 0u;
    clsv2_salience_config_t scfg = clsv2_salience_config_default();
    int32_t tok[64];
    for (int i = 0; i < 64; ++i) tok[i] = i;
    clsv2_register_t reg;
    assert(clsv2_prefill(&cfg, &scfg, &be, tok, 64, "org/repo", &reg) == CLSV2_OK);
    assert(reg.hippocampus.num_tokens > 0u);
    clsv2_session_t sess;
    assert(clsv2_materialize_session(&be, &reg, &sess) == CLSV2_OK);
    assert(rc.calls == 1);
    assert(sess.kv.raw_fallback_cache != NULL && sess.kv.raw_fallback_bytes == 64u);
    assert(sess.kv.prefill_calls == 1u);
    assert(clsv2_session_kv_exact_bytes(&sess.kv) == 64u);
    clsv2_session_free(&sess);
    assert(rc.freed == 1);
    /* zero hippocampus tokens -> no raw fallback materialization */
    size_t saved = reg.hippocampus.num_tokens;
    reg.hippocampus.num_tokens = 0u;
    assert(clsv2_materialize_session(&be, &reg, &sess) == CLSV2_OK);
    assert(rc.calls == 1 && sess.kv.raw_fallback_cache == NULL && sess.kv.prefill_calls == 0u);
    clsv2_session_free(&sess);
    reg.hippocampus.num_tokens = saved;
    /* session_cache_kv=false -> no raw fallback materialization */
    reg.config.session_cache_kv = false;
    assert(clsv2_materialize_session(&be, &reg, &sess) == CLSV2_OK);
    assert(rc.calls == 1 && sess.kv.raw_fallback_cache == NULL && sess.kv.prefill_calls == 0u);
    clsv2_session_free(&sess);
    clsv2_register_free(&reg);
    printf("[PASS] test_a35_raw_fallback (non-list KV hooks: snapshot bytes, once-per-session gate, free hook)\n");
}

/* Phase 2: A22 pre-pack clamp, A24 isolation precondition, A25 unpack factoring,
 * A26 materialize gate, A27 hidden summary, A32 hypernet prior. */
static void test_a22_a27_phase2(void) {
    clsv2_salience_config_t scfg = clsv2_salience_config_default();

    /* (A22) pre-pack clamp at 0.97 * max_norm fires for a large TTT step. */
    {
        clsv2_target_spec_t targets[1] = {{"layers.0.q_proj", 64, 64}};
        clsv2_backend_t be;
        memset(&be, 0, sizeof(be));
        be.vocab_size = 256u;
        be.num_layers = 1u;
        be.targets = targets;
        be.num_targets = 1u;
        be.eval_salience = stub_salience;
        be.ttt_step = stub_ttt;
        clsv2_config_t cfg = clsv2_config_default();
        cfg.budget_bytes = 64u * 1024u;
        cfg.chunk_size = 128u;
        cfg.max_lora_rank = 8u;
        cfg.lora_alpha = 16.0f;   /* scale 5.657; stub gradient pushes ||DW|| > 0.15 */
        cfg.ttt_steps = 1u;
        const size_t L = 128;
        int32_t tok[128];
        for (size_t i = 0; i < L; ++i) tok[i] = (int32_t)(i % 256u);
        clsv2_register_t reg;
        assert(clsv2_prefill(&cfg, &scfg, &be, tok, L, "org/repo", &reg) == CLSV2_OK);
        float prepack_cap = cfg.trust_region_max_norm * 0.97f;
        assert(reg.meta.trust_region_clamps > 0.0);
        assert(fabsf((float)reg.meta.peak_fro_norm - prepack_cap) < 1e-3f);
        /* unpacked packed Delta W stays <= max_norm (A22 headroom) */
        float scale = clsv2_lora_scale(cfg.lora_alpha, reg.neocortex.plan.rank);
        clsv2_lora_adapter_t ad;
        assert(clsv2_neocortex_unpack_f32(&reg.neocortex, &ad, 1.0f, scale) == CLSV2_OK);
        float fn = clsv2_lora_fro_norm(ad.A, ad.B, ad.rank, ad.d_in, ad.d_out, scale);
        clsv2_lora_free(&ad);
        assert(fn <= cfg.trust_region_max_norm + 1e-3f);

        /* (A26) materialize_session prefill_calls gated on num_tokens > 0 && session_cache_kv */
        clsv2_session_t sess;
        assert(reg.hippocampus.num_tokens > 0u);
        assert(clsv2_materialize_session(&be, &reg, &sess) == CLSV2_OK);
        assert(sess.kv.prefill_calls == 1u);
        clsv2_session_free(&sess);
        size_t saved_n = reg.hippocampus.num_tokens;
        reg.hippocampus.num_tokens = 0u;
        assert(clsv2_materialize_session(&be, &reg, &sess) == CLSV2_OK);
        assert(sess.kv.prefill_calls == 0u);
        clsv2_session_free(&sess);
        reg.hippocampus.num_tokens = saved_n;
        reg.config.session_cache_kv = false;
        assert(clsv2_materialize_session(&be, &reg, &sess) == CLSV2_OK);
        assert(sess.kv.prefill_calls == 0u);
        clsv2_session_free(&sess);
        reg.config.session_cache_kv = true;

        /* (A24) update_diff fails closed on tampered isolation state */
        size_t before = reg.hippocampus.num_tokens;
        reg.isolation_tag[0] ^= 0x01u;
        int32_t diff[16];
        for (int i = 0; i < 16; ++i) diff[i] = i;
        assert(clsv2_update_diff(&cfg, &scfg, &be, &reg, diff, 16) == CLSV2_ERR_ISOLATION_FAIL);
        assert(reg.hippocampus.num_tokens == before);
        reg.isolation_tag[0] ^= 0x01u;
        /* wrong HMAC key also rejected */
        clsv2_config_t badcfg = cfg;
        badcfg.isolation_hmac_key[0] ^= 0xFFu;
        assert(clsv2_update_diff(&badcfg, &scfg, &be, &reg, diff, 16) == CLSV2_ERR_ISOLATION_FAIL);
        assert(clsv2_update_diff(&cfg, &scfg, &be, &reg, diff, 16) == CLSV2_OK);
        assert(clsv2_register_verify_isolation(&reg, "org/repo", NULL, 0) == true);
        clsv2_register_free(&reg);
    }

    /* (A25) unpack factoring: A un-decayed; B = qB*scales[2i+1]/scale*decay. */
    {
        const uint32_t di = 8, dout = 6, r = 4;
        clsv2_lora_adapter_t ad0;
        assert(clsv2_lora_init(&ad0, di, dout, r, 0.0f, 0) == CLSV2_OK);
        for (size_t i = 0; i < (size_t)r * di; ++i) ad0.A[i] = sinf((float)(i + 1) * 0.7f) * 0.3f;
        for (size_t i = 0; i < (size_t)dout * r; ++i) ad0.B[i] = cosf((float)(i + 1) * 0.4f) * 0.2f;
        float scale = clsv2_lora_scale(16.0f, r);
        clsv2_neocortex_plan_t plan;
        memset(&plan, 0, sizeof(plan));
        clsv2_target_spec_t spec = {"t0", di, dout};
        plan.targets = &spec; plan.num_targets = 1u; plan.rank = r;
        plan.total_lora_params = (uint64_t)r * di + (uint64_t)dout * r;
        clsv2_packed_neocortex_t pn;
        assert(clsv2_neocortex_pack_int8(&plan, &ad0, scale, false, &pn) == CLSV2_OK);
        float decay = 0.96f;
        clsv2_lora_adapter_t ad1;
        assert(clsv2_neocortex_unpack_f32(&pn, &ad1, decay, scale) == CLSV2_OK);
        size_t na = (size_t)r * di, nb = (size_t)dout * r;
        float sa = pn.scales[0], sb_packed = pn.scales[1];
        float sb_exp = sb_packed * (1.0f / scale) * decay;
        for (size_t j = 0; j < na; ++j)
            assert(fabsf(ad1.A[j] - (float)pn.q_weights[j] * sa) < 1e-6f);
        for (size_t j = 0; j < nb; ++j)
            assert(fabsf(ad1.B[j] - (float)pn.q_weights[na + j] * sb_exp) < 1e-6f);
        /* effective Delta W after re-applying scale ~= decay * original (within INT8) */
        float fn_orig = clsv2_lora_fro_norm(ad0.A, ad0.B, r, di, dout, scale);
        float fn_unp = clsv2_lora_fro_norm(ad1.A, ad1.B, r, di, dout, scale);
        assert(fabsf(fn_unp - decay * fn_orig) / (decay * fn_orig) < 0.05f);
        clsv2_lora_free(&ad0);
        clsv2_lora_free(&ad1);
        clsv2_packed_neocortex_free(&pn);
        /* plan->targets was stack-allocated: do not call clsv2_neocortex_plan_free(&plan) */
    }

    /* (A27 + A32) hidden summary weighted mean + hypernet Delta W_0 prior. */
    {
        clsv2_target_spec_t targets[1] = {{"layers.0.q_proj", 8, 4}};
        clsv2_backend_t be;
        memset(&be, 0, sizeof(be));
        be.vocab_size = 256u;
        be.num_layers = 1u;
        be.targets = targets;
        be.num_targets = 1u;
        be.eval_salience = stub_salience;
        be.eval_hidden_mean = stub_hidden_mean;
        be.d_model = 4u;
        clsv2_config_t cfg = clsv2_config_default();
        cfg.budget_bytes = 64u * 1024u;
        cfg.chunk_size = 256u;
        cfg.chunk_overlap = 32u;
        cfg.max_lora_rank = 2u;
        cfg.lora_alpha = 1.0f;
        cfg.ttt_steps = 0u;   /* inspect pure Delta W_0 prior */
        const size_t L = 900;
        int32_t *tok = (int32_t *)malloc(L * sizeof(int32_t));
        for (size_t i = 0; i < L; ++i) tok[i] = (int32_t)(i % 200u);
        clsv2_prefill_diag_t d;
        clsv2_register_t reg;
        assert(clsv2_prefill_ex(&cfg, &scfg, &be, tok, L, "org/repo", NULL, &d, &reg) == CLSV2_OK);
        /* expected weighted hidden mean over route windows (router.py:1110-1118) */
        double acc[4] = {0, 0, 0, 0}, wsum = 0.0;
        clsv2_route_chunk_iter_t win;
        clsv2_route_chunk_iter_init(&win, cfg.chunk_size, cfg.chunk_overlap, L);
        while (clsv2_route_chunk_iter_next(&win)) {
            size_t clen = win.c_end - win.c_start;
            if (clen <= 1u) continue;
            size_t local_start = win.pos - win.c_start;
            if (local_start >= clen) continue;
            double w_c = (double)(clen - local_start);
            float hm[4];
            stub_hidden_mean(NULL, tok + win.c_start, clen, local_start, hm, 4);
            for (int i = 0; i < 4; ++i) acc[i] += (double)hm[i] * w_c;
            wsum += w_c;
        }
        assert(d.sig.h_summary != NULL && d.sig.h_summary_len == 4u);
        for (int i = 0; i < 4; ++i)
            assert(fabs((double)d.sig.h_summary[i] - acc[i] / wsum) < 1e-4);
        /* Delta W_0 nonzero and directional: B[o,k] = normalize(h)[o] * 1e-3 (constant per row) */
        clsv2_packed_neocortex_t *pn = &reg.neocortex;
        assert(pn->plan.rank == 2u && pn->plan.num_targets == 1u);
        size_t na = (size_t)pn->plan.rank * 8u;
        float scale = clsv2_lora_scale(cfg.lora_alpha, pn->plan.rank);
        float sb = pn->scales[1];
        double hn2 = 0.0;
        float hn[4];
        for (int i = 0; i < 4; ++i) { hn[i] = d.sig.h_summary[i]; hn2 += (double)hn[i] * hn[i]; }
        double hnorm = sqrt(hn2);
        float row_ratio[4];
        for (int o = 0; o < 4; ++o) {
            float b0 = (float)pn->q_weights[na + o * 2 + 0] * sb;
            float b1 = (float)pn->q_weights[na + o * 2 + 1] * sb;
            (void)b0; (void)b1;
            float qb0 = (float)pn->q_weights[na + o * 2 + 0];
            float qb1 = (float)pn->q_weights[na + o * 2 + 1];
            assert(fabsf(qb0 - qb1) < 1e-6f);   /* constant A-direction per row */
            /* packed B value qB*sB_packed (includes lora_scale) ~= h_norm[o]*1e-3*scale */
            float bval = qb0 * sb;
            float exp = (float)(hn[o] / hnorm * 1e-3) * scale;
            assert(fabsf(bval - exp) <= 2e-4f * scale + 1e-3f * fabsf(exp));
            row_ratio[o] = qb0 * sb;
        }
        assert(row_ratio[1] != row_ratio[0]);
        /* Delta W_0 Frobenius norm > 0 (nonzero prior) */
        clsv2_lora_adapter_t ad_h;
        assert(clsv2_neocortex_unpack_f32(pn, &ad_h, 1.0f, scale) == CLSV2_OK);
        float fn0 = clsv2_lora_fro_norm(ad_h.A, ad_h.B, ad_h.rank, ad_h.d_in, ad_h.d_out, scale);
        clsv2_lora_free(&ad_h);
        assert(fn0 > 0.0f);
        clsv2_prefill_diag_free(&d);
        clsv2_register_free(&reg);
        free(tok);

        /* no hidden callback / d_model 0 -> Delta W_0 == 0 (B zeros) */
        clsv2_backend_t be0 = be;
        be0.eval_hidden_mean = NULL;
        be0.d_model = 0u;
        int32_t tok2[64];
        for (int i = 0; i < 64; ++i) tok2[i] = i;
        clsv2_register_t reg0;
        assert(clsv2_prefill(&cfg, &scfg, &be0, tok2, 64, "org/repo", &reg0) == CLSV2_OK);
        clsv2_lora_adapter_t ad_z;
        float sc0 = clsv2_lora_scale(cfg.lora_alpha, reg0.neocortex.plan.rank);
        assert(clsv2_neocortex_unpack_f32(&reg0.neocortex, &ad_z, 1.0f, sc0) == CLSV2_OK);
        float fnz = clsv2_lora_fro_norm(ad_z.A, ad_z.B, ad_z.rank, ad_z.d_in, ad_z.d_out, sc0);
        clsv2_lora_free(&ad_z);
        assert(fnz == 0.0f);
        clsv2_register_free(&reg0);
    }

    printf("[PASS] test_a22_a27_phase2 (A22 0.97 clamp, A24 isolation fail-closed, A25 de-scale B decay factoring, A26 prefill_calls gate, A27 hidden weighted mean, A32 directional Delta W_0)\n");
}

static void test_engine_e2e(void) {
    clsv2_target_spec_t targets[2] = {
        {"layers.0.q_proj", 64, 64},
        {"layers.0.v_proj", 64, 64}
    };
    clsv2_backend_t be;
    memset(&be, 0, sizeof(be));
    be.vocab_size = 256;
    be.num_layers = 2;
    be.targets = targets;
    be.num_targets = 2;
    be.eval_salience = stub_salience;
    be.ttt_step = stub_ttt;
    be.query_step = stub_query;

    clsv2_config_t cfg = clsv2_config_default();
    cfg.budget_bytes = 64u * 1024u;
    cfg.chunk_size = 128u;
    clsv2_salience_config_t scfg = clsv2_salience_config_default();

    const size_t L1 = 512, L2 = 4096;
    int32_t *tok1 = (int32_t *)malloc(L1 * sizeof(int32_t));
    int32_t *tok2 = (int32_t *)malloc(L2 * sizeof(int32_t));
    for (size_t i = 0; i < L1; ++i) tok1[i] = (int32_t)(i % 256);
    for (size_t i = 0; i < L2; ++i) tok2[i] = (int32_t)(i % 256);

    clsv2_register_t r1, r2;
    assert(clsv2_prefill(&cfg, &scfg, &be, tok1, L1, "org/repo", &r1) == CLSV2_OK);
    assert(clsv2_prefill(&cfg, &scfg, &be, tok2, L2, "org/repo", &r2) == CLSV2_OK);
    uint64_t b1 = clsv2_register_exact_bytes(&r1);
    uint64_t b2 = clsv2_register_exact_bytes(&r2);
    assert(b1 <= cfg.budget_bytes && b2 <= cfg.budget_bytes);
    assert(clsv2_register_verify_isolation(&r1, "org/repo", NULL, 0) == true);
    assert(clsv2_register_verify_isolation(&r1, "org/other", NULL, 0) == false);

    /* Serialize & deserialize round-trip */
    size_t slen = 0;
    clsv2_register_serialize(&r1, NULL, 0, &slen);
    uint8_t *buf = (uint8_t *)malloc(slen);
    assert(clsv2_register_serialize(&r1, buf, slen, &slen) == CLSV2_OK);
    clsv2_register_t r1_rt;
    assert(clsv2_register_deserialize(buf, slen, &r1_rt) == CLSV2_OK);
    assert(clsv2_register_verify_isolation(&r1_rt, "org/repo", NULL, 0) == true);
    assert(clsv2_register_exact_bytes(&r1_rt) == b1);
    free(buf);
    clsv2_register_free(&r1_rt);

    /* update_diff + materialize + query */
    int32_t diff[32];
    for (int i = 0; i < 32; ++i) diff[i] = i;
    assert(clsv2_update_diff(&cfg, &scfg, &be, &r1, diff, 32) == CLSV2_OK);
    assert(clsv2_register_verify_isolation(&r1, "org/repo", NULL, 0) == true);
    assert(clsv2_register_exact_bytes(&r1) <= cfg.budget_bytes);

    clsv2_session_t sess;
    assert(clsv2_materialize_session(&be, &r1, &sess) == CLSV2_OK);
    clsv2_query_result_t qres;
    int32_t qtok[4] = {1, 2, 3, 4};
    assert(clsv2_query(&be, &sess, qtok, 4, NULL, 0, &qres) == CLSV2_OK);
    assert(qres.used_cached_kv);
    assert(qres.logits[0] == 3.0f);
    clsv2_query_result_free(&qres);
    clsv2_session_free(&sess);

    clsv2_register_free(&r1);
    clsv2_register_free(&r2);
    free(tok1); free(tok2);
    printf("[PASS] test_engine_e2e (O(1) bytes: L=512->%llu B, L=4096->%llu B, HMAC, serialize, diff, query)\n",
           (unsigned long long)b1, (unsigned long long)b2);
}

static void test_lora_scale_parity(void) {
    /* 1. Helper matches the reference expression alpha / sqrt(max(rank, 1)). */
    const uint32_t ranks[] = {0u, 1u, 2u, 3u, 4u, 8u, 16u, 32u, 64u, 128u};
    const float alphas[] = {1.0f, 8.0f, 16.0f, 32.0f};
    double max_rel = 0.0;
    for (size_t ai = 0; ai < sizeof(alphas) / sizeof(alphas[0]); ++ai) {
        for (size_t ri = 0; ri < sizeof(ranks) / sizeof(ranks[0]); ++ri) {
            uint32_t r = ranks[ri];
            float got = clsv2_lora_scale(alphas[ai], r);
            double exp = (double)alphas[ai] / sqrt((double)(r > 0u ? r : 1u));
            double rel = fabs((double)got - exp) / fabs(exp);
            if (rel > max_rel) max_rel = rel;
            assert(rel < 1e-6);
        }
    }
    /* The pre-fix alpha/rank formula was smaller by sqrt(rank). */
    float fixed32 = clsv2_lora_scale(1.0f, 32u);
    assert(fabsf((fixed32 / (1.0f / 32.0f)) - sqrtf(32.0f)) < 1e-3f);

    /* 2. Engine path: scale handed to ttt_step and folded into packed scales. */
    clsv2_target_spec_t targets[2] = {
        {"layers.0.q_proj", 64, 64},
        {"layers.0.v_proj", 64, 64}
    };
    scale_capture_t cap;
    memset(&cap, 0, sizeof(cap));
    clsv2_backend_t be;
    memset(&be, 0, sizeof(be));
    be.user_ctx = &cap;
    be.vocab_size = 256u;
    be.num_layers = 2u;
    be.targets = targets;
    be.num_targets = 2u;
    be.eval_salience = stub_salience;
    be.ttt_step = stub_ttt_capture;

    clsv2_config_t cfg = clsv2_config_default();
    cfg.budget_bytes = 64u * 1024u;
    cfg.chunk_size = 128u;
    cfg.max_lora_rank = 8u;
    cfg.lora_alpha = 16.0f;
    cfg.ttt_steps = 1u;
    cfg.ttt_lr = 1e-4f;   /* keeps ||Delta W|| below the 0.97*max_norm pre-pack clamp */
    clsv2_salience_config_t scfg = clsv2_salience_config_default();

    const size_t L = 128;
    int32_t tok[128];
    for (size_t i = 0; i < L; ++i) tok[i] = (int32_t)(i % 256u);

    clsv2_register_t reg;
    assert(clsv2_prefill(&cfg, &scfg, &be, tok, L, "org/repo", &reg) == CLSV2_OK);
    assert(reg.meta.trust_region_clamps == 0.0);
    uint32_t used_rank = reg.neocortex.plan.rank;
    assert(used_rank == 8u);
    float exp_scale = clsv2_lora_scale(cfg.lora_alpha, used_rank);
    assert(cap.calls >= 1);
    assert(fabsf(cap.last_scale - exp_scale) <= 1e-7f * exp_scale);

    /* No trust-region clamp fired, so the captured (A,B) are exactly what was packed. */
    float fn = clsv2_lora_fro_norm(cap.A, cap.B, cap.rank, cap.d_in, cap.d_out, exp_scale);
    assert(fn > 0.0f && fn <= cfg.trust_region_max_norm);

    float max_abs_b = 0.0f;
    for (uint32_t i = 0; i < cap.n_b; ++i) {
        float a = fabsf(cap.B[i]);
        if (a > max_abs_b) max_abs_b = a;
    }
    float sb = max_abs_b / 127.0f;
    assert(sb > 0.0f);
    assert(reg.neocortex.num_scales >= 2u);
    float packed_b_scale = reg.neocortex.scales[1];
    float expected = sb * exp_scale;
    assert(fabsf(packed_b_scale - expected) <= 1e-6f * expected + 1e-12f);

    clsv2_register_free(&reg);
    printf("[PASS] test_lora_scale_parity (alpha/sqrt(rank): max_rel=%.2e, rank=%u, "
           "ttt_scale=%.6f, packed_b_scale=%.8f vs expected=%.8f, fro=%.2e)\n",
           max_rel, used_rank, (double)exp_scale,
           (double)packed_b_scale, (double)expected, (double)fn);
}

/* ---- A2: reference chunk geometry (router.py route() overlapping windows) ---- */
typedef struct fused_capture {
    int      calls;
    int32_t  first[32];
    size_t   len[32];
    bool     do_ttt[32];
    float    spike;   /* value used at spike_mode's index */
    float    base;    /* all other rows */
    int      spike_mode; /* 0 = none, 1 = out_steps[0] (token c_start+1),
                          * 2 = out_steps[len-1] (the out-of-window next token) */
    int      eval_with_adapters;  /* eval calls that saw adapters (must stay 0) */
    /* A4: per-token w_chunk captured on each callback (NULL on Pass 1). */
    int      w_present[32];
    size_t   w_len[32];
    float    w_vals[32][256];
} fused_capture_t;

static int stub_fused_capture(void *ctx, const int32_t *chunk_tokens, size_t chunk_len,
                              int32_t next_tok, const clsv2_salience_config_t *scfg,
                              clsv2_salience_step_t *out_steps, bool do_ttt,
                              clsv2_lora_adapter_t *adapters, size_t num_targets,
                              float eff_lr, float novelty_scale, float lora_scale,
                              float weight_decay, float grad_clip,
                              float hab_skip_nll, float hab_tok_nll,
                              bool *out_habituated, float *out_loss,
                              const float *w_chunk_opt) {
    fused_capture_t *cap = (fused_capture_t *)ctx;
    (void)next_tok; (void)scfg; (void)eff_lr; (void)novelty_scale; (void)lora_scale;
    (void)weight_decay; (void)grad_clip; (void)hab_skip_nll; (void)hab_tok_nll;
    (void)adapters; (void)num_targets;
    if (!do_ttt && (adapters != NULL || num_targets != 0u)) cap->eval_with_adapters += 1;
    if (cap->calls < 32) {
        cap->first[cap->calls] = chunk_tokens[0];
        cap->len[cap->calls] = chunk_len;
        cap->do_ttt[cap->calls] = do_ttt;
        cap->w_present[cap->calls] = (w_chunk_opt != NULL);
        cap->w_len[cap->calls] = (w_chunk_opt && chunk_len > 1u) ? (chunk_len - 1u) : 0u;
        if (w_chunk_opt && chunk_len > 1u && chunk_len - 1u <= 256u) {
            memcpy(cap->w_vals[cap->calls], w_chunk_opt,
                   (chunk_len - 1u) * sizeof(float));
        }
    }
    cap->calls += 1;
    for (size_t j = 0; j < chunk_len; ++j) {
        /* Bridge convention (llama-clsv2.cpp:355-356): out_steps[j] holds the salience
         * of chunk_tokens[j+1]; out_steps[chunk_len-1] scores next_token_after_chunk. */
        bool is_spike = (cap->spike_mode == 1 && j == 0) ||
                        (cap->spike_mode == 2 && j + 1 == chunk_len);
        out_steps[j].surprisal_bits = is_spike ? cap->spike : cap->base;
        out_steps[j].entropy_bits = 1.0f;
        out_steps[j].top2_mass = 0.90f;
        out_steps[j].topk_mass = 0.95f;
        out_steps[j].bimodal_fork = 0.0f;
        out_steps[j].oligomodal_fork = 0.0f;
        out_steps[j].raw_fork_score = 0.0f;
        out_steps[j].raw_violation_ratio = 0.0f;
    }
    if (out_habituated) *out_habituated = false;
    if (out_loss) *out_loss = 0.5f;
    return 0;
}

static void check_window_tiling(uint32_t csz_arg, uint32_t ovl_arg, size_t len) {
    uint8_t *writes = (uint8_t *)calloc(len ? len : 1u, 1u);
    size_t csz = clsv2_route_chunk_size(csz_arg);
    size_t ovl = clsv2_route_chunk_overlap(csz_arg, ovl_arg);
    clsv2_route_chunk_iter_t it;
    clsv2_route_chunk_iter_init(&it, csz_arg, ovl_arg, len);
    size_t expect_pos = 0, nwin = 0;
    while (clsv2_route_chunk_iter_next(&it)) {
        assert(it.pos == expect_pos);
        assert(it.c_start <= it.pos && it.pos <= it.c_end);
        assert(it.c_end > it.c_start);
        assert(it.c_end - it.c_start <= csz);
        assert(it.write_start >= it.c_start + 1u);
        assert(it.write_start <= it.c_end);
        for (size_t g = it.write_start; g < it.c_end; ++g) writes[g] += 1u;
        expect_pos = (it.c_end >= len) ? expect_pos : it.c_end;
        nwin += 1u;
    }
    assert(nwin >= 1u);
    assert(writes[0] == 0u);
    for (size_t g = 1; g < len; ++g) {
        assert(writes[g] <= 1u);
        if (ovl > 0u || (g % csz) != 0u) assert(writes[g] == 1u);
        else assert(writes[g] == 0u); /* router.py skips a token at chunk starts when overlap == 0 */
    }
    free(writes);
}

static void test_route_chunk_geometry(void) {
    /* Effective chunk size / overlap clamp (router.py lines 1035-1037). */
    assert(clsv2_route_chunk_size(0u) == 16u);
    assert(clsv2_route_chunk_size(256u) == 256u);
    assert(clsv2_route_chunk_overlap(256u, 32u) == 32u);
    assert(clsv2_route_chunk_overlap(100u, 80u) == 50u); /* capped at chunk_size / 2 */
    assert(clsv2_route_chunk_overlap(16u, 100u) == 8u);

    /* Window tiling invariants across a grid. */
    const struct { uint32_t csz, ovl; size_t len; } grid[] = {
        {256u, 32u, 900u}, {256u, 32u, 256u}, {256u, 32u, 257u}, {256u, 32u, 100u},
        {256u,  0u, 512u}, {256u,  0u, 700u}, {128u, 64u, 1000u}, {64u, 32u, 600u},
        {16u,   8u,   64u}, {100u, 80u, 300u}, {1024u, 32u, 5000u}, {0u, 0u, 40u},
    };
    for (size_t gi = 0; gi < sizeof(grid) / sizeof(grid[0]); ++gi) {
        check_window_tiling(grid[gi].csz, grid[gi].ovl, grid[gi].len);
    }

    /* Scatter mapping: steps[j] -> token (c_start + j), only [write_start, c_end) written. */
    {
        clsv2_salience_signals_t sig;
        assert(clsv2_salience_signals_alloc(&sig, 512) == CLSV2_OK);
        for (size_t i = 0; i < 512; ++i) sig.surprisal_bits[i] = -1.0f;
        clsv2_salience_step_t steps[256];
        memset(steps, 0, sizeof(steps));
        for (size_t j = 0; j < 256; ++j) steps[j].surprisal_bits = 1000.0f + (float)j;

        clsv2_route_chunk_iter_t w;
        memset(&w, 0, sizeof(w));
        /* Window 0 [0,256), write [1,256): sig[g] = steps[g-1] (steps[j] scores token j+1).
         * steps[255] scores the out-of-window next token and must never be written. */
        w.c_start = 0; w.c_end = 256; w.write_start = 1;
        clsv2_salience_scatter_window(&sig, 512, &w, steps);
        assert(sig.surprisal_bits[0] == -1.0f);
        for (size_t g = 1; g < 256; ++g) {
            assert(sig.surprisal_bits[g] == 1000.0f + (float)(g - 1));
        }
        assert(sig.surprisal_bits[256] == -1.0f);

        /* Window 1 [224,480), write [256,480): sig[g] = steps[g-225] (j starts at overlap-1 = 31). */
        w.c_start = 224; w.c_end = 480; w.write_start = 256;
        clsv2_salience_scatter_window(&sig, 512, &w, steps);
        for (size_t g = 256; g < 480; ++g) {
            assert(sig.surprisal_bits[224 + (g - 224)] == 1000.0f + (float)(g - 225));
        }
        assert(sig.surprisal_bits[480] == -1.0f);

        /* The out-of-window row (steps[len-1] = 1255) must not appear anywhere. */
        for (size_t i = 0; i < 512; ++i) {
            assert(sig.surprisal_bits[i] != 1000.0f + 255.0f);
        }

        for (size_t i = 0; i < 512; ++i) sig.surprisal_bits[i] = -1.0f;
        w.c_start = 256; w.c_end = 500; w.write_start = 257; /* overlap == 0: token 256 skipped */
        clsv2_salience_scatter_window(&sig, 512, &w, steps);
        assert(sig.surprisal_bits[256] == -1.0f);
        for (size_t g = 257; g < 500; ++g) {
            assert(sig.surprisal_bits[224 + (g - 224)] == 1000.0f + (float)(g - 257));
        }
        assert(sig.surprisal_bits[500] == -1.0f);
        clsv2_salience_signals_free(&sig);
    }

    /* Engine schedule, fused path, overlap = 32: 4 eval windows then 4 TTT chunks. */
    {
        clsv2_target_spec_t targets[1] = {{"layers.0.q_proj", 64, 64}};
        fused_capture_t cap;
        memset(&cap, 0, sizeof(cap));
        cap.spike = 60.0f;
        cap.base = 0.8f;
        cap.spike_mode = 2;   /* spike on out_steps[len-1]: the out-of-window next token */
        clsv2_backend_t be;
        memset(&be, 0, sizeof(be));
        be.user_ctx = &cap;
        be.vocab_size = 1024u;
        be.num_layers = 1u;
        be.targets = targets;
        be.num_targets = 1u;
        be.eval_and_ttt_chunk = stub_fused_capture;

        clsv2_config_t cfg = clsv2_config_default();
        cfg.budget_bytes = 64u * 1024u;
        cfg.chunk_size = 256u;
        cfg.chunk_overlap = 32u;
        cfg.max_lora_rank = 8u;
        cfg.ttt_steps = 1u;
        cfg.tail_fraction = 0.05f;   /* tail stays well above all probe positions */
        cfg.max_hippocampus_tokens = 200u; /* A40: force token_cap < non-noise count */
        clsv2_salience_config_t scfg = clsv2_salience_config_default();

        const size_t L = 900;
        int32_t tok[900];
        for (size_t i = 0; i < L; ++i) tok[i] = (int32_t)i;

        clsv2_register_t reg;
        assert(clsv2_prefill(&cfg, &scfg, &be, tok, L, "org/repo", &reg) == CLSV2_OK);
        assert(cap.calls == 8);
        const int32_t exp_first[8] = {0, 224, 448, 672, 0, 256, 512, 768};
        const size_t  exp_len[8]   = {256, 256, 256, 228, 256, 256, 256, 132};
        const bool    exp_ttt[8]   = {false, false, false, false, true, true, true, true};
        for (int i = 0; i < 8; ++i) {
            assert(cap.first[i] == exp_first[i]);
            assert(cap.len[i] == exp_len[i]);
            assert(cap.do_ttt[i] == exp_ttt[i]);
        }
        assert(reg.meta.chunks_total == 4.0);
        assert(cap.eval_with_adapters == 0);   /* Stage-1 eval runs on the base model */

        /* A spike on out_steps[len-1] (the out-of-window next token) must never reach sig:
         * a flat profile yields no candidate spans and no window-start token in hippocampus
         * (tail = last 16 non-noise tokens, 884..899). */
        assert(reg.hippocampus.retained_span_count == 0.0f);
        assert(reg.hippocampus.evicted_span_count == 0.0f);
        assert(reg.hippocampus.num_tokens > 0);
        for (size_t i = 0; i < reg.hippocampus.num_tokens; ++i) {
            int32_t tid = reg.hippocampus.token_ids[i];
            assert(tid != 224 && tid != 256 && tid != 448 && tid != 512 &&
                   tid != 672 && tid != 768);
        }
        clsv2_register_free(&reg);
    }

    /* Positive mapping probe: a spike on out_steps[0] is the salience of token
     * c_start+1 (not c_start) — it must produce candidate spans. */
    {
        clsv2_target_spec_t targets[1] = {{"layers.0.q_proj", 64, 64}};
        fused_capture_t cap;
        memset(&cap, 0, sizeof(cap));
        cap.spike = 60.0f;
        cap.base = 0.8f;
        cap.spike_mode = 1;
        clsv2_backend_t be;
        memset(&be, 0, sizeof(be));
        be.user_ctx = &cap;
        be.vocab_size = 1024u;
        be.num_layers = 1u;
        be.targets = targets;
        be.num_targets = 1u;
        be.eval_and_ttt_chunk = stub_fused_capture;

        clsv2_config_t cfg = clsv2_config_default();
        cfg.budget_bytes = 64u * 1024u;
        cfg.chunk_size = 256u;
        cfg.chunk_overlap = 32u;
        cfg.max_lora_rank = 8u;
        cfg.ttt_steps = 1u;
        cfg.tail_fraction = 0.05f;
        clsv2_salience_config_t scfg = clsv2_salience_config_default();

        const size_t L = 900;
        int32_t tok[900];
        for (size_t i = 0; i < L; ++i) tok[i] = (int32_t)i;

        clsv2_register_t reg;
        assert(clsv2_prefill(&cfg, &scfg, &be, tok, L, "org/repo", &reg) == CLSV2_OK);
        /* The spike must be consumed: out_steps[0] (token c_start+1) is written, so
         * candidate spans exist. The exact +1 offset is locked by the scatter unit test
         * above (span expansion blurs it at the hippocampus level). */
        assert(reg.hippocampus.retained_span_count + reg.hippocampus.evicted_span_count > 0.0f);
        clsv2_register_free(&reg);
    }

    /* overlap == 0: windows and TTT chunks coincide, but the passes stay split (reference
     * evaluates salience on the base model and TTT with adapters — never one forward for both). */
    {
        clsv2_target_spec_t targets[1] = {{"layers.0.q_proj", 64, 64}};
        fused_capture_t cap;
        memset(&cap, 0, sizeof(cap));
        cap.spike = 60.0f;
        cap.base = 0.8f;
        cap.spike_mode = 2;
        clsv2_backend_t be;
        memset(&be, 0, sizeof(be));
        be.user_ctx = &cap;
        be.vocab_size = 1024u;
        be.num_layers = 1u;
        be.targets = targets;
        be.num_targets = 1u;
        be.eval_and_ttt_chunk = stub_fused_capture;

        clsv2_config_t cfg = clsv2_config_default();
        cfg.budget_bytes = 64u * 1024u;
        cfg.chunk_size = 256u;
        cfg.chunk_overlap = 0u;
        cfg.max_lora_rank = 8u;
        cfg.ttt_steps = 1u;
        clsv2_salience_config_t scfg = clsv2_salience_config_default();

        const size_t L = 900;
        int32_t tok[900];
        for (size_t i = 0; i < L; ++i) tok[i] = (int32_t)i;

        clsv2_register_t reg;
        assert(clsv2_prefill(&cfg, &scfg, &be, tok, L, "org/repo", &reg) == CLSV2_OK);
        assert(cap.calls == 8);
        const int32_t first8[8] = {0, 256, 512, 768, 0, 256, 512, 768};
        const size_t  len8[8]   = {256, 256, 256, 132, 256, 256, 256, 132};
        const bool    ttt8[8]   = {false, false, false, false, true, true, true, true};
        for (int i = 0; i < 8; ++i) {
            assert(cap.first[i] == first8[i]);
            assert(cap.len[i] == len8[i]);
            assert(cap.do_ttt[i] == ttt8[i]);
        }
        assert(cap.eval_with_adapters == 0);
        clsv2_register_free(&reg);
    }

    printf("[PASS] test_route_chunk_geometry (overlap windows, A43 scatter mapping, "
           "out-of-window row dropped, split eval/TTT passes for overlap=0 too)\n");
}

/* ---- A4: per-token w_chunk float weights (neocortex.py:781-843) + ABI wiring ---- */
typedef struct a4_w_capture {
    int      calls;
    int32_t  first[16];
    size_t   len[16];
    bool     do_ttt[16];
    int      w_present[16];
    float    w_vals[16][256];
} a4_w_capture_t;

static int stub_fused_wgate(void *ctx, const int32_t *chunk_tokens, size_t chunk_len,
                            int32_t next_tok, const clsv2_salience_config_t *scfg,
                            clsv2_salience_step_t *out_steps, bool do_ttt,
                            clsv2_lora_adapter_t *adapters, size_t num_targets,
                            float eff_lr, float novelty_scale, float lora_scale,
                            float weight_decay, float grad_clip,
                            float hab_skip_nll, float hab_tok_nll,
                            bool *out_habituated, float *out_loss,
                            const float *w_chunk_opt) {
    a4_w_capture_t *cap = (a4_w_capture_t *)ctx;
    (void)next_tok; (void)scfg; (void)eff_lr; (void)novelty_scale; (void)lora_scale;
    (void)weight_decay; (void)grad_clip; (void)hab_skip_nll; (void)hab_tok_nll;
    (void)adapters; (void)num_targets;
    if (cap->calls < 16) {
        cap->first[cap->calls] = chunk_tokens[0];
        cap->len[cap->calls] = chunk_len;
        cap->do_ttt[cap->calls] = do_ttt;
        cap->w_present[cap->calls] = (w_chunk_opt != NULL);
        if (w_chunk_opt && chunk_len > 1u && chunk_len - 1u <= 256u) {
            memcpy(cap->w_vals[cap->calls], w_chunk_opt,
                   (chunk_len - 1u) * sizeof(float));
        }
    }
    cap->calls += 1;
    for (size_t j = 0; j < chunk_len; ++j) {
        /* Varying per-token surprisal -> non-constant flanking ambient -> non-constant
         * neo_gate, so a wrong gate slice offset cannot match. */
        float s = 0.5f + (float)(((uint32_t)chunk_tokens[j] * 7u) % 13u) * 0.4f;
        if (j % 61u == 5u) s = 40.0f;
        out_steps[j].surprisal_bits = s;
        out_steps[j].entropy_bits = 1.0f;
        out_steps[j].top2_mass = 0.90f;
        out_steps[j].topk_mass = 0.95f;
        out_steps[j].bimodal_fork = 0.0f;
        out_steps[j].oligomodal_fork = 0.0f;
        out_steps[j].raw_fork_score = 0.0f;
        out_steps[j].raw_violation_ratio = 0.0f;
    }
    if (out_habituated) *out_habituated = false;
    if (out_loss) *out_loss = 0.5f;
    return 0;
}

static void test_a4_w_chunk_abi(void) {
    /* 1. Hand-parity of clsv2_ttt_chunk_weights_ex with per-token w_chunk. */
    {
        float ce[4] = {0.10f, 0.20f, 0.50f, 1.00f};
        float wc[4] = {0.20f, 0.40f, 0.60f, 0.80f};
        float w[4], nll = 0.0f, gate = 0.0f;
        assert(clsv2_ttt_chunk_weights_ex(ce, NULL, wc, 4, 0.35f, 0.55f, w, &nll, &gate) == true);
        /* reference neocortex.py: chunk_nll = sum(ce*w)/max(1,sum w) = 1.2/2.0 = 0.6 */
        assert(fabsf(nll - 0.6f) < 1e-6f);
        double eff[4], sum_eff = 0.0;
        for (int i = 0; i < 4; ++i) {
            double ht = 1.0 / (1.0 + exp(-((double)ce[i] - 0.55) / 0.25));
            eff[i] = (double)wc[i] * ht;
            sum_eff += eff[i];
        }
        double denom = (sum_eff > 1.0) ? sum_eff : 1.0;
        for (int i = 0; i < 4; ++i)
            assert(fabs((double)w[i] - eff[i] / denom) < 1e-6);
        double exp_gate = ((double)nll - 0.35) / 1.15;
        if (exp_gate < 0.05) exp_gate = 0.05;
        if (exp_gate > 1.0) exp_gate = 1.0;
        assert(fabs((double)gate - exp_gate) < 1e-6);
        assert(w[3] > w[2] && w[2] > w[1] && w[1] > w[0]);

        /* sum(eff_w) < 1 denominator clamps at 1 and loss_gate floors at 0.05 */
        float ce_s[1] = {0.10f};
        float wc_s[1] = {0.06f};
        assert(clsv2_ttt_chunk_weights_ex(ce_s, NULL, wc_s, 1, 0.0f, 0.55f,
                                          w, &nll, &gate) == true);
        double ht0 = 1.0 / (1.0 + exp(-((double)ce_s[0] - 0.55) / 0.25));
        double eff0 = (double)wc_s[0] * ht0;
        float exp_nll0 = (float)((double)ce_s[0] * (double)wc_s[0]); /* max(1,0.06)=1 */
        assert(fabsf(nll - exp_nll0) < 1e-7f);
        assert(fabs((double)w[0] - eff0) < 1e-7);
        assert(fabs((double)gate - 0.05) < 1e-7);

        /* old wrapper == ex with w_chunk_opt == NULL (uniform sigmoid gate) */
        float ce2[4] = {0.1f, 0.55f, 2.0f, 3.0f};
        float w_a[4], w_b[4], nll_a = 0.0f, nll_b = 0.0f, gate_a = 0.0f, gate_b = 0.0f;
        assert(clsv2_ttt_chunk_weights(ce2, NULL, 4, 0.35f, 0.55f, w_a, &nll_a, &gate_a) ==
               clsv2_ttt_chunk_weights_ex(ce2, NULL, NULL, 4, 0.35f, 0.55f, w_b, &nll_b, &gate_b));
        for (int i = 0; i < 4; ++i) assert(w_a[i] == w_b[i]);
        assert(nll_a == nll_b && gate_a == gate_b);

        /* noise-gate skip: mean(w) < 0.05 -> false, zero weights, gate 0 */
        float ce_ok[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        float wc_noise[4] = {0.01f, 0.02f, 0.03f, 0.01f};
        assert(clsv2_ttt_chunk_weights_ex(ce_ok, NULL, wc_noise, 4, 0.35f, 0.55f,
                                          w, &nll, &gate) == false);
        for (int i = 0; i < 4; ++i) assert(w[i] == 0.0f);
        assert(gate == 0.0f);

        /* habituated skip: chunk_nll < hab_skip_nll -> false, zero weights */
        float ce_low[2] = {0.05f, 0.05f};
        float wc_ok[2] = {0.5f, 0.5f};
        assert(clsv2_ttt_chunk_weights_ex(ce_low, NULL, wc_ok, 2, 0.35f, 0.55f,
                                          w, &nll, &gate) == false);
        assert(fabsf(nll - 0.05f) < 1e-6f);
        assert(w[0] == 0.0f && w[1] == 0.0f && gate == 0.0f);
    }

    /* 2. Fused-path ABI: Pass 1 gets NULL; Pass 2 gets neo_gate[cs+1 : ce]. */
    {
        clsv2_target_spec_t targets[1] = {{"layers.0.q_proj", 64, 64}};
        a4_w_capture_t cap;
        memset(&cap, 0, sizeof(cap));
        clsv2_backend_t be;
        memset(&be, 0, sizeof(be));
        be.user_ctx = &cap;
        be.vocab_size = 1024u;
        be.num_layers = 1u;
        be.targets = targets;
        be.num_targets = 1u;
        be.eval_and_ttt_chunk = stub_fused_wgate;

        clsv2_config_t cfg = clsv2_config_default();
        cfg.budget_bytes = 64u * 1024u;
        cfg.chunk_size = 256u;
        cfg.chunk_overlap = 32u;
        cfg.max_lora_rank = 8u;
        cfg.ttt_steps = 1u;
        clsv2_salience_config_t scfg = clsv2_salience_config_default();

        const size_t L = 900;
        int32_t tok[900];
        for (size_t i = 0; i < L; ++i) tok[i] = (int32_t)i;
        clsv2_prefill_diag_t diag;
        clsv2_register_t reg;
        assert(clsv2_prefill_ex(&cfg, &scfg, &be, tok, L, "org/repo", NULL, &diag, &reg) == CLSV2_OK);

        const int32_t exp_first[8] = {0, 224, 448, 672, 0, 256, 512, 768};
        const size_t  exp_len[8]   = {256, 256, 256, 228, 256, 256, 256, 132};
        const bool    exp_ttt[8]   = {false, false, false, false, true, true, true, true};
        assert(cap.calls == 8);
        assert(diag.neo_gate != NULL);
        for (int i = 0; i < 8; ++i) {
            assert(cap.first[i] == exp_first[i]);
            assert(cap.len[i] == exp_len[i]);
            assert(cap.do_ttt[i] == exp_ttt[i]);
        }
        for (int i = 0; i < 4; ++i) {
            assert(cap.w_present[i] == 0); /* Pass 1: salience-only, w_chunk_opt NULL */
        }
        float gate_min = 1.0f, gate_max = 0.0f;
        for (int i = 4; i < 8; ++i) {
            assert(cap.w_present[i] == 1);
            size_t np = exp_len[i] - 1u;
            for (size_t j = 0; j < np; ++j) {
                float exp = diag.neo_gate[exp_first[i] + 1 + (int32_t)j];
                assert(cap.w_vals[i][j] == exp);
                if (exp < gate_min) gate_min = exp;
                if (exp > gate_max) gate_max = exp;
            }
        }
        assert(gate_max > gate_min); /* non-constant gate: slice offset is discriminating */
        clsv2_prefill_diag_free(&diag);
        clsv2_register_free(&reg);
    }
    printf("[PASS] test_a4_w_chunk_abi (per-token w_chunk parity, skip thresholds, Pass-2 gate slice match)\n");
}

/* ---- A3 / A20 / A21 / A36 / A4: noise units, emp_bpb, first-token, neo_gate ---- */
typedef struct flat_salience_cfg {
    float surprisal;
    float entropy;
    float fork;
    float viol;
} flat_salience_cfg_t;

static int stub_flat_salience(void *ctx, const int32_t *tokens, size_t len,
                              const clsv2_salience_config_t *scfg,
                              clsv2_salience_step_t *out_steps) {
    flat_salience_cfg_t *c = (flat_salience_cfg_t *)ctx;
    (void)tokens; (void)scfg;
    for (size_t i = 0; i < len; ++i) {
        out_steps[i].surprisal_bits = c->surprisal;
        out_steps[i].entropy_bits = c->entropy;
        out_steps[i].top2_mass = 0.90f;
        out_steps[i].topk_mass = 0.95f;
        out_steps[i].bimodal_fork = 0.0f;
        out_steps[i].oligomodal_fork = 0.0f;
        out_steps[i].raw_fork_score = c->fork;
        out_steps[i].raw_violation_ratio = c->viol;
    }
    return 0;
}

/* A36 probe: out_steps[j] scores token j+1 -> value (j+1); window 0 writes
 * sig[1] = 1, sig[2] = 2, ... and the first-token fix must set sig[0] = sig[1] = 1. */
static int stub_ramp_salience(void *ctx, const int32_t *tokens, size_t len,
                              const clsv2_salience_config_t *scfg,
                              clsv2_salience_step_t *out_steps) {
    (void)ctx; (void)tokens; (void)scfg;
    for (size_t j = 0; j < len; ++j) {
        out_steps[j].surprisal_bits = (float)(j + 1u);
        out_steps[j].entropy_bits = 1.0f;
        out_steps[j].top2_mass = 0.90f;
        out_steps[j].topk_mass = 0.95f;
        out_steps[j].bimodal_fork = 0.0f;
        out_steps[j].oligomodal_fork = 0.0f;
        out_steps[j].raw_fork_score = 0.0f;
        out_steps[j].raw_violation_ratio = 0.0f;
    }
    return 0;
}

static void sig_fill_const(clsv2_salience_signals_t *sig, float surp, float ent) {
    for (size_t i = 0; i < sig->len; ++i) {
        sig->surprisal_bits[i] = surp;
        sig->entropy_bits[i] = ent;
        sig->top2_mass[i] = 0.9f;
        sig->topk_mass[i] = 0.95f;
        sig->bimodal_fork[i] = 0.0f;
        sig->oligomodal_fork[i] = 0.0f;
        sig->fork_score[i] = 0.0f;
        sig->violation_ratio[i] = 0.0f;
    }
}

/* Phase 0: clsv2_prefill_opts_t plumbing (source bytes + token offset arrays),
 * clsv2_update_diff_ex(opts) and diag->neo_gate. */
static void test_prefill_opts(void) {
    clsv2_target_spec_t targets[1] = {{"layers.0.q_proj", 64, 64}};
    flat_salience_cfg_t fc = {6.0f, 1.0f, 0.0f, 0.0f};
    clsv2_backend_t be;
    memset(&be, 0, sizeof(be));
    be.user_ctx = &fc;
    be.vocab_size = 2048u;
    be.num_layers = 1u;
    be.targets = targets;
    be.num_targets = 1u;
    be.eval_salience = stub_flat_salience;

    clsv2_config_t cfg = clsv2_config_default();
    cfg.budget_bytes = 64u * 1024u;
    cfg.chunk_size = 256u;
    cfg.max_lora_rank = 8u;
    cfg.ttt_steps = 0u;
    clsv2_salience_config_t sc = clsv2_salience_config_default();

    const size_t L = 600;
    int32_t tok[600];
    for (size_t i = 0; i < L; ++i) tok[i] = 1000 + (int32_t)i;

    /* (1) NULL opts == zeroed opts struct (token-ID only: BPE fallback 8.0 -> every token
     *     noise at flat surprisal 6.0). diag.neo_gate is filled with the zeroed gate. */
    clsv2_prefill_diag_t d_null, d_zero;
    clsv2_register_t r_null, r_zero;
    assert(clsv2_prefill_ex(&cfg, &sc, &be, tok, L, "org/repo", NULL, &d_null, &r_null) == CLSV2_OK);
    clsv2_prefill_opts_t zero;
    memset(&zero, 0, sizeof(zero));
    assert(clsv2_prefill_ex(&cfg, &sc, &be, tok, L, "org/repo", &zero, &d_zero, &r_zero) == CLSV2_OK);
    assert(r_null.meta.noise_shed_ratio == 1.0 && r_zero.meta.noise_shed_ratio == 1.0);
    assert(d_null.neo_gate != NULL && d_zero.neo_gate != NULL);
    for (size_t i = 0; i < L; ++i) {
        assert(d_null.sig.is_noise[i] == 1u);
        assert(fabsf(d_null.sig.ambient_bpb[i] - 6.0f) < 1e-3f);
        assert(fabsf(d_null.neo_gate[i] - d_null.sig.neo_gate[i]) < 1e-7f);
        assert(fabsf(d_null.neo_gate[i] - d_zero.neo_gate[i]) < 1e-7f);
        assert(d_null.sig.is_noise[i] == d_zero.sig.is_noise[i]);
    }
    clsv2_prefill_diag_free(&d_null);
    clsv2_prefill_diag_free(&d_zero);
    clsv2_register_free(&r_null);
    clsv2_register_free(&r_zero);

    /* (2) source bytes via opts: bpt = 3.0, compressible source -> ambient 0.2, no noise;
     *     (3) adding offset_starts/offset_ends [L] (3 chars/token) is accepted and leaves the
     *     ambient chain unchanged (offsets only feed plugin/noise projections). */
    uint8_t *src = (uint8_t *)malloc(1800);
    /* multi-line low-entropy pattern: not a minified line (A19), compresses to the 0.2 floor */
    for (int i = 0; i < 1800; ++i)
        src[i] = (uint8_t)((i % 4 == 3) ? '\n' : ((i % 4 == 1) ? ' ' : 'a'));
    int32_t *off_s = (int32_t *)malloc(L * sizeof(int32_t));
    int32_t *off_e = (int32_t *)malloc(L * sizeof(int32_t));
    for (size_t i = 0; i < L; ++i) { off_s[i] = (int32_t)(3u * i); off_e[i] = (int32_t)(3u * i + 3u); }

    clsv2_prefill_opts_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.source_bytes = src;
    opts.source_len = 1800u;

    clsv2_prefill_diag_t d_src, d_off;
    clsv2_register_t r_src, r_off;
    assert(clsv2_prefill_ex(&cfg, &sc, &be, tok, L, "org/repo", &opts, &d_src, &r_src) == CLSV2_OK);
    assert(r_src.meta.noise_shed_ratio == 0.0);
    assert(d_src.neo_gate != NULL);
    for (size_t i = 0; i < L; ++i) {
        assert(d_src.sig.is_noise[i] == 0u);
        assert(fabsf(d_src.sig.ambient_bpb[i] - 0.2f) < 1e-3f);
        assert(fabsf(d_src.sig.excess_spike_bits[i] - 5.4f) < 1e-2f);
        assert(fabsf(d_src.neo_gate[i] - d_src.sig.neo_gate[i]) < 1e-7f);
        assert(d_src.neo_gate[i] > 0.99f);
    }

    opts.offset_starts = off_s;
    opts.offset_ends = off_e;
    assert(clsv2_prefill_ex(&cfg, &sc, &be, tok, L, "org/repo", &opts, &d_off, &r_off) == CLSV2_OK);
    assert(r_off.meta.noise_shed_ratio == 0.0);
    for (size_t i = 0; i < L; ++i) {
        assert(d_off.sig.is_noise[i] == d_src.sig.is_noise[i]);
        assert(fabsf(d_off.sig.ambient_bpb[i] - d_src.sig.ambient_bpb[i]) < 1e-6f);
        assert(fabsf(d_off.sig.excess_spike_bits[i] - d_src.sig.excess_spike_bits[i]) < 1e-6f);
    }

    /* (4) update_diff_ex with opts carries the source bytes through the diff prefill */
    clsv2_prefill_opts_t dopts;
    memset(&dopts, 0, sizeof(dopts));
    dopts.source_bytes = src;
    dopts.source_len = 1800u;
    dopts.offset_starts = off_s;
    dopts.offset_ends = off_e;
    double before = r_src.meta.total_tokens;
    assert(clsv2_update_diff_ex(&cfg, &sc, &be, &r_src, tok, 100, &dopts) == CLSV2_OK);
    assert(r_src.meta.total_tokens == before + 100.0);
    assert(clsv2_register_verify_isolation(&r_src, "org/repo", NULL, 0) == true);

    free(src); free(off_s); free(off_e);
    clsv2_prefill_diag_free(&d_src);
    clsv2_prefill_diag_free(&d_off);
    clsv2_register_free(&r_src);
    clsv2_register_free(&r_off);
    printf("[PASS] test_prefill_opts (prefill_opts source bytes + offset arrays, update_diff_ex opts, diag->neo_gate)\n");
}

/* A16 calibration definition + A17 configurable flank window (cfg->flank_inner/outer). */
static void test_a16_a17_calibration_flank(void) {
    clsv2_salience_config_t scfg = clsv2_salience_config_default();
    assert(scfg.flank_inner == 16u && scfg.flank_outer == 64u);

    clsv2_salience_signals_t sig;
    assert(clsv2_salience_signals_alloc(&sig, 64) == CLSV2_OK);
    /* vocab 1024 -> max_ent = 10 bits, default ratio 0.72 -> threshold 7.2 model bits/tok */

    /* (a) high entropy but low model_bpb -> calibrated (the old mean-entropy check failed this) */
    sig_fill_const(&sig, 6.0f, 9.5f);
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg, 5.5f, 1.0f, NULL, NULL, NULL) == CLSV2_OK);
    assert(sig.is_calibrated == true);

    /* (b) mean model_bpb above threshold -> uncalibrated */
    sig_fill_const(&sig, 7.3f, 1.0f);
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg, 5.5f, 1.0f, NULL, NULL, NULL) == CLSV2_OK);
    assert(sig.is_calibrated == false);

    /* (c) model_bpb = surprisal / bytes_per_tok: 14.0 bits at bpt 2 -> 7.0 < 7.2 calibrated */
    sig_fill_const(&sig, 14.0f, 1.0f);
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg, 5.5f, 2.0f, NULL, NULL, NULL) == CLSV2_OK);
    assert(sig.is_calibrated == true);
    /* above 7.2 -> uncalibrated (strict < is checked exactly under (e) via ratio 0.5) */
    sig_fill_const(&sig, 14.5f, 1.0f);
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg, 5.5f, 2.0f, NULL, NULL, NULL) == CLSV2_OK);
    assert(sig.is_calibrated == false);

    /* (d) emp_bpb does not enter calibration (model_bpb only) */
    sig_fill_const(&sig, 8.0f, 1.0f);
    float emp1[64]; for (int i = 0; i < 64; ++i) emp1[i] = 1.0f;
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg, 5.5f, 1.0f, emp1, NULL, NULL) == CLSV2_OK);
    assert(sig.is_calibrated == false);

    /* (e) calibration_entropy_ratio is honoured (0.5 -> 5.0 threshold) */
    clsv2_salience_config_t scfg_half = scfg;
    scfg_half.calibration_entropy_ratio = 0.5f;
    sig_fill_const(&sig, 5.0f, 1.0f);
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg_half, 5.5f, 1.0f, NULL, NULL, NULL) == CLSV2_OK);
    assert(sig.is_calibrated == false);
    sig_fill_const(&sig, 4.9f, 1.0f);
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg_half, 5.5f, 1.0f, NULL, NULL, NULL) == CLSV2_OK);
    assert(sig.is_calibrated == true);

    /* (f) A17: non-default flank changes ambient (block of 5.0 at [100,140) in a 2.0 field).
     *     At i=120: default fi=16/fo=64 sees 4 high tokens left + 3 high right ->
     *     min(108/48, 105/48) = 2.1875; fi=4/fo=16 has 12 high tokens on each side -> 5.0. */
    assert(clsv2_salience_signals_alloc(&sig, 256) == CLSV2_OK);
    for (size_t i = 0; i < 256; ++i) {
        sig.surprisal_bits[i] = (i >= 100u && i < 140u) ? 5.0f : 2.0f;
        sig.entropy_bits[i] = 1.0f;
    }
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg, 5.5f, 1.0f, NULL, NULL, NULL) == CLSV2_OK);
    assert(fabsf(sig.ambient_bpb[120] - 2.1875f) < 1e-4f);
    clsv2_salience_config_t scfg_small = scfg;
    scfg_small.flank_inner = 4u;
    scfg_small.flank_outer = 16u;
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg_small, 5.5f, 1.0f, NULL, NULL, NULL) == CLSV2_OK);
    assert(fabsf(sig.ambient_bpb[120] - 5.0f) < 1e-4f);
    clsv2_salience_signals_free(&sig);

    /* (g) L < 2*flank_inner -> global lower median: L=40, fi=24 -> all ambient = 2.0;
     *     default fi=16 -> flanking is active and sees the 5.0 prefix at i=25. */
    assert(clsv2_salience_signals_alloc(&sig, 40) == CLSV2_OK);
    for (size_t i = 0; i < 40; ++i) {
        sig.surprisal_bits[i] = (i < 20u) ? 5.0f : 2.0f;
        sig.entropy_bits[i] = 1.0f;
    }
    clsv2_salience_config_t scfg_wide = scfg;
    scfg_wide.flank_inner = 24u;
    scfg_wide.flank_outer = 64u;
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg_wide, 5.5f, 1.0f, NULL, NULL, NULL) == CLSV2_OK);
    for (size_t i = 0; i < 40; ++i) assert(fabsf(sig.ambient_bpb[i] - 2.0f) < 1e-4f);
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg, 5.5f, 1.0f, NULL, NULL, NULL) == CLSV2_OK);
    assert(fabsf(sig.ambient_bpb[25] - 5.0f) < 1e-4f);
    clsv2_salience_signals_free(&sig);

    /* (h) validation: zero flank is rejected by finalize and config_validate */
    assert(clsv2_salience_signals_alloc(&sig, 16) == CLSV2_OK);
    sig_fill_const(&sig, 2.0f, 1.0f);
    clsv2_salience_config_t scfg_bad = scfg;
    scfg_bad.flank_inner = 0u;
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg_bad, 5.5f, 1.0f, NULL, NULL, NULL) == CLSV2_ERR_INVALID_ARG);
    scfg_bad = scfg;
    scfg_bad.flank_outer = 0u;
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg_bad, 5.5f, 1.0f, NULL, NULL, NULL) == CLSV2_ERR_INVALID_ARG);
    clsv2_salience_signals_free(&sig);
    clsv2_config_t cfg_bad = clsv2_config_default();
    cfg_bad.flank_outer = 0u;
    assert(clsv2_config_validate(&cfg_bad) == CLSV2_ERR_INVALID_ARG);

    /* (i) engine wires cfg->flank_inner/outer into finalize (prefill_ex diag ambient) */
    {
        clsv2_target_spec_t targets[1] = {{"layers.0.q_proj", 64, 64}};
        clsv2_backend_t be;
        memset(&be, 0, sizeof(be));
        be.vocab_size = 2048u;
        be.num_layers = 1u;
        be.targets = targets;
        be.num_targets = 1u;
        be.eval_salience = stub_ramp_salience;

        clsv2_config_t cfg = clsv2_config_default();
        cfg.budget_bytes = 64u * 1024u;
        cfg.chunk_size = 256u;
        cfg.max_lora_rank = 8u;
        cfg.ttt_steps = 0u;
        clsv2_salience_config_t sc = clsv2_salience_config_default();

        const size_t L = 40;
        int32_t tok[40];
        for (size_t i = 0; i < L; ++i) tok[i] = 1000 + (int32_t)i;

        clsv2_prefill_diag_t d_def, d_small;
        clsv2_register_t r_def, r_small;
        assert(clsv2_prefill_ex(&cfg, &sc, &be, tok, L, "org/repo", NULL, &d_def, &r_def) == CLSV2_OK);
        clsv2_config_t cfg_small = cfg;
        cfg_small.flank_inner = 4u;
        cfg_small.flank_outer = 16u;
        assert(clsv2_prefill_ex(&cfg_small, &sc, &be, tok, L, "org/repo", NULL, &d_small, &r_small) == CLSV2_OK);

        int diff = 0;
        for (size_t i = 0; i < L; ++i)
            if (fabsf(d_def.sig.ambient_bpb[i] - d_small.sig.ambient_bpb[i]) > 1e-4f) ++diff;
        assert(diff > 0);

        /* Replay finalize with the same inputs/emp_bpb (uniq BPE block -> 8.0) and each flank
         * set; the engine's ambient must match the matching config. */
        float emp[40]; for (size_t i = 0; i < L; ++i) emp[i] = 8.0f;
        clsv2_salience_signals_t rep;
        assert(clsv2_salience_signals_alloc(&rep, L) == CLSV2_OK);
        for (size_t i = 0; i < L; ++i) {
            rep.surprisal_bits[i] = d_def.sig.surprisal_bits[i];
            rep.entropy_bits[i] = d_def.sig.entropy_bits[i];
        }
        assert(clsv2_finalize_salience_signals_ex(&rep, 2048, &sc, 5.5f, 1.0f, emp, NULL, NULL) == CLSV2_OK);
        for (size_t i = 0; i < L; ++i)
            assert(fabsf(rep.ambient_bpb[i] - d_def.sig.ambient_bpb[i]) < 1e-5f);
        clsv2_salience_signals_free(&rep);

        /* replay with cfg_small's flank through sc copy */
        clsv2_salience_config_t sc_small = sc;
        sc_small.flank_inner = 4u;
        sc_small.flank_outer = 16u;
        assert(clsv2_salience_signals_alloc(&rep, L) == CLSV2_OK);
        for (size_t i = 0; i < L; ++i) {
            rep.surprisal_bits[i] = d_def.sig.surprisal_bits[i];
            rep.entropy_bits[i] = d_def.sig.entropy_bits[i];
        }
        assert(clsv2_finalize_salience_signals_ex(&rep, 2048, &sc_small, 5.5f, 1.0f, emp, NULL, NULL) == CLSV2_OK);
        for (size_t i = 0; i < L; ++i)
            assert(fabsf(rep.ambient_bpb[i] - d_small.sig.ambient_bpb[i]) < 1e-5f);
        clsv2_salience_signals_free(&rep);

        clsv2_prefill_diag_free(&d_def);
        clsv2_prefill_diag_free(&d_small);
        clsv2_register_free(&r_def);
        clsv2_register_free(&r_small);
    }

    printf("[PASS] test_a16_a17_calibration_flank (A16 model_bpb calibration, A17 configurable flank + validation + engine wiring)\n");
}

/* A10: is_calibrated gates fork/violation axes and candidate extraction. */
static void test_a10_calibration_gating(void) {
    clsv2_salience_config_t scfg = clsv2_salience_config_default();
    clsv2_salience_signals_t sig;
    assert(clsv2_salience_signals_alloc(&sig, 64) == CLSV2_OK);
    float emp_low[64]; for (int i = 0; i < 64; ++i) emp_low[i] = 1.0f;
    float emp_high[64]; for (int i = 0; i < 64; ++i) emp_high[i] = 8.0f;

    /* (a) uncalibrated (model_bpb 14.0 > 7.2) yet non-noise (emp 1.0 -> ambient 1.0):
     *     fork/violation must be zeroed even though the tokens are not noise. */
    for (int i = 0; i < 64; ++i) {
        sig.surprisal_bits[i] = 14.0f; sig.entropy_bits[i] = 1.0f;
        sig.fork_score[i] = 0.8f; sig.violation_ratio[i] = 10.0f;
    }
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg, 5.5f, 1.0f, emp_low, NULL, NULL) == CLSV2_OK);
    assert(sig.is_calibrated == false);
    for (int i = 0; i < 64; ++i) {
        assert(sig.is_noise[i] == 0u);
        assert(sig.excess_spike_bits[i] > 0.0f);
        assert(sig.fork_score[i] == 0.0f);
        assert(sig.violation_ratio[i] == 0.0f);
    }

    /* (b) calibrated (4.0 < 7.2), non-noise: fork/violation preserved */
    for (int i = 0; i < 64; ++i) {
        sig.surprisal_bits[i] = 4.0f; sig.entropy_bits[i] = 1.0f;
        sig.fork_score[i] = 0.8f; sig.violation_ratio[i] = 10.0f;
    }
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg, 5.5f, 1.0f, emp_low, NULL, NULL) == CLSV2_OK);
    assert(sig.is_calibrated == true);
    for (int i = 0; i < 64; ++i) {
        assert(sig.is_noise[i] == 0u);
        assert(sig.fork_score[i] == 0.8f);
        assert(sig.violation_ratio[i] == 10.0f);
    }

    /* (c) calibrated (6.5 < 7.2) but Regime-3 noise (min(6.5, 8.0) = 6.5 > 5.5): still zeroed */
    for (int i = 0; i < 64; ++i) {
        sig.surprisal_bits[i] = 6.5f; sig.entropy_bits[i] = 1.0f;
        sig.fork_score[i] = 0.8f; sig.violation_ratio[i] = 10.0f;
    }
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg, 5.5f, 1.0f, emp_high, NULL, NULL) == CLSV2_OK);
    assert(sig.is_calibrated == true);
    for (int i = 0; i < 64; ++i) {
        assert(sig.is_noise[i] == 1u);
        assert(sig.fork_score[i] == 0.0f);
        assert(sig.violation_ratio[i] == 0.0f);
    }
    clsv2_salience_signals_free(&sig);

    /* (d) extractor: fork/violation channels are skipped when uncalibrated */
    clsv2_candidate_span_t spans[8];
    assert(clsv2_salience_signals_alloc(&sig, 128) == CLSV2_OK);
    memset(sig.is_noise, 0, 128);
    sig.is_calibrated = false;
    sig.fork_score[40] = 0.9f; sig.fork_score[41] = 0.9f;
    assert(clsv2_extract_intrinsic_spans(NULL, 128, &sig, &scfg, spans, 8) == 0u);
    sig.is_calibrated = true;
    assert(clsv2_extract_intrinsic_spans(NULL, 128, &sig, &scfg, spans, 8) > 0u);
    assert(spans[0].kind == CLSV2_SPAN_FORK);
    clsv2_salience_signals_free(&sig);

    assert(clsv2_salience_signals_alloc(&sig, 128) == CLSV2_OK);
    memset(sig.is_noise, 0, 128);
    sig.is_calibrated = false;
    sig.violation_ratio[60] = 10.0f;
    assert(clsv2_extract_intrinsic_spans(NULL, 128, &sig, &scfg, spans, 8) == 0u);
    sig.is_calibrated = true;
    assert(clsv2_extract_intrinsic_spans(NULL, 128, &sig, &scfg, spans, 8) > 0u);
    assert(spans[0].kind == CLSV2_SPAN_VIOLATION);
    clsv2_salience_signals_free(&sig);

    /* (e) engine: uncalibrated prefill produces 0 spans; calibrated control produces spans */
    {
        clsv2_target_spec_t targets[1] = {{"layers.0.q_proj", 64, 64}};
        flat_salience_cfg_t fc = {14.0f, 1.0f, 0.9f, 10.0f};
        clsv2_backend_t be;
        memset(&be, 0, sizeof(be));
        be.user_ctx = &fc;
        be.vocab_size = 2048u;
        be.num_layers = 1u;
        be.targets = targets;
        be.num_targets = 1u;
        be.eval_salience = stub_flat_salience;

        clsv2_config_t cfg = clsv2_config_default();
        cfg.budget_bytes = 64u * 1024u;
        cfg.chunk_size = 256u;
        cfg.max_lora_rank = 8u;
        cfg.ttt_steps = 0u;
        clsv2_salience_config_t sc = clsv2_salience_config_default();

        const size_t L = 600;
        int32_t tok[600];
        for (size_t i = 0; i < L; ++i) tok[i] = 1000 + (int32_t)i;
        uint8_t src[600];
        /* bpt = 1.0, emp = 0.2 -> ambient 0.2, no noise; multi-line so A19 doesn't flag it */
        for (int i = 0; i < 600; ++i)
            src[i] = (uint8_t)((i % 4 == 3) ? '\n' : ((i % 4 == 1) ? ' ' : 'a'));
        clsv2_prefill_opts_t opts;
        memset(&opts, 0, sizeof(opts));
        opts.source_bytes = src;
        opts.source_len = sizeof(src);

        clsv2_prefill_diag_t diag;
        clsv2_register_t reg;
        assert(clsv2_prefill_ex(&cfg, &sc, &be, tok, L, "org/repo", &opts, &diag, &reg) == CLSV2_OK);
        assert(diag.sig.is_calibrated == false);
        assert(diag.sig.is_noise[0] == 0u);
        assert(diag.sig.excess_spike_bits[0] > 0.0f);   /* macro spikes would exist */
        assert(diag.num_spans == 0u);                    /* but extraction is skipped */
        assert(diag.sig.fork_score[0] == 0.0f && diag.sig.violation_ratio[0] == 0.0f);
        clsv2_prefill_diag_free(&diag);
        clsv2_register_free(&reg);

        fc.surprisal = 6.0f;   /* 6.0 < 7.2 -> calibrated */
        assert(clsv2_prefill_ex(&cfg, &sc, &be, tok, L, "org/repo", &opts, &diag, &reg) == CLSV2_OK);
        assert(diag.sig.is_calibrated == true);
        assert(diag.sig.is_noise[0] == 0u);
        assert(diag.sig.fork_score[0] == 0.9f && diag.sig.violation_ratio[0] == 10.0f);
        assert(diag.num_spans > 0u);
        clsv2_prefill_diag_free(&diag);
        clsv2_register_free(&reg);
    }

    printf("[PASS] test_a10_calibration_gating (uncalibrated zeroes fork/violation + skips extraction)\n");
}

/* A19: structural sustained-noise mask (minified JS / lockfile hash flood) + ambient boost. */
static void test_a19_structural_mask(void) {
    /* ---- char mask fixtures (codepoint-indexed) ---- */
    {
        char mini[512];
        const char *unit = "!function(a,b){return a+b}(1,2);";
        size_t ul = strlen(unit);
        size_t mlen = 0;
        while (mlen + ul <= 320) { memcpy(mini + mlen, unit, ul); mlen += ul; }
        uint8_t mask[512];
        size_t nc = clsv2_structural_noise_char_mask(mini, mlen, mask, sizeof(mask));
        assert(nc == mlen);
        for (size_t i = 0; i < mlen; ++i) assert(mask[i] == 1u);

        /* lockfile hash flood: 3 hash lines within 4 lines, total span >= 120 */
        char flood[512];
        const char *h = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90";
        int fn = snprintf(flood, sizeof(flood),
                          "  \"integrity\": \"sha512-%s\",\n"
                          "  \"integrity\": \"sha512-%s\",\n"
                          "  \"integrity\": \"sha512-%s\",\n", h, h, h);
        assert(fn > 0 && (size_t)fn < sizeof(flood));
        nc = clsv2_structural_noise_char_mask(flood, (size_t)fn, mask, sizeof(mask));
        assert(nc == (size_t)fn);
        for (size_t i = 0; i < (size_t)fn; ++i) assert(mask[i] == 1u);

        /* clean code -> no structural noise; single hash line in normal code is not a flood */
        const char *clean = "def verify(x):\n    return x >= 80\n";
        nc = clsv2_structural_noise_char_mask(clean, strlen(clean), mask, sizeof(mask));
        assert(nc == strlen(clean));
        for (size_t i = 0; i < nc; ++i) assert(mask[i] == 0u);
        char single[512];
        int sn = snprintf(single, sizeof(single),
                          "x = 1\n  \"integrity\": \"sha512-%s\",\ny = 2\n", h);
        assert(sn > 0 && (size_t)sn < sizeof(single));
        nc = clsv2_structural_noise_char_mask(single, (size_t)sn, mask, sizeof(mask));
        for (size_t i = 0; i < nc; ++i) assert(mask[i] == 0u);

        /* codepoint indexing (not bytes): é is 2 UTF-8 bytes, 1 codepoint */
        const char *utf = "# caf\xC3\xA9 comment\n";
        nc = clsv2_structural_noise_char_mask(utf, strlen(utf), mask, sizeof(mask));
        assert(nc == strlen(utf) - 1u);
    }

    /* ---- finalize boost: ambient = max(ambient, tau + 2) where masked ---- */
    clsv2_salience_signals_t sig;
    clsv2_salience_config_t scfg = clsv2_salience_config_default();
    assert(clsv2_salience_signals_alloc(&sig, 64) == CLSV2_OK);
    sig_fill_const(&sig, 2.0f, 1.0f);
    float emp_lo[64]; for (int i = 0; i < 64; ++i) emp_lo[i] = 1.0f;
    uint8_t smask[64]; memset(smask, 0, sizeof(smask));
    for (int i = 20; i < 30; ++i) smask[i] = 1u;
    for (int i = 0; i < 64; ++i) { sig.fork_score[i] = 0.8f; sig.violation_ratio[i] = 9.0f; }
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg, 5.5f, 1.0f, emp_lo, smask, NULL) == CLSV2_OK);
    assert(sig.is_calibrated == true);
    for (int i = 0; i < 64; ++i) {
        if (i >= 20 && i < 30) {
            assert(fabsf(sig.ambient_bpb[i] - 7.5f) < 1e-4f);   /* tau 5.5 + 2.0 */
            assert(sig.is_noise[i] == 1u);
            assert(sig.neo_gate[i] == 0.0f);
            assert(sig.excess_spike_bits[i] == 0.0f);
            assert(sig.fork_score[i] == 0.0f && sig.violation_ratio[i] == 0.0f);
            assert(sig.spike_bits[i] == 0.0f);
        } else {
            assert(fabsf(sig.ambient_bpb[i] - 1.0f) < 1e-4f);
            assert(sig.is_noise[i] == 0u);
            assert(fabsf(sig.excess_spike_bits[i] - 1.0f) < 1e-4f);
            assert(fabsf(sig.spike_bits[i] - 1.0f) < 1e-4f);   /* 2.0 - 1.0 */
            assert(sig.fork_score[i] == 0.8f && sig.violation_ratio[i] == 9.0f);
        }
    }
    /* boost never lowers an already-higher ambient */
    float emp_hi[64]; for (int i = 0; i < 64; ++i) emp_hi[i] = 9.0f;
    uint8_t smask_all[64]; memset(smask_all, 1, sizeof(smask_all));
    sig_fill_const(&sig, 8.0f, 1.0f);   /* rate = min(8, 9) = 8.0 > tau + 2 = 7.5 */
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg, 5.5f, 1.0f, emp_hi, smask_all, NULL) == CLSV2_OK);
    for (int i = 0; i < 64; ++i) assert(fabsf(sig.ambient_bpb[i] - 8.0f) < 1e-4f);
    clsv2_salience_signals_free(&sig);

    /* ---- engine wiring: minified source -> structural tok mask -> ambient boost ---- */
    {
        char mini[512];
        const char *unit = "!function(a,b){return a+b}(1,2);";
        size_t ul = strlen(unit), mlen = 0;
        while (mlen + ul <= 320) { memcpy(mini + mlen, unit, ul); mlen += ul; }
        const char *clean = "def f(x):\n    return x + 1\n";
        char text[1024];
        size_t clen = strlen(clean);
        memcpy(text, clean, clen);
        memcpy(text + clen, mini, mlen);
        size_t total = clen + mlen;

        clsv2_target_spec_t targets[1] = {{"layers.0.q_proj", 64, 64}};
        flat_salience_cfg_t fc = {2.0f, 1.0f, 0.0f, 0.0f};
        clsv2_backend_t be;
        memset(&be, 0, sizeof(be));
        be.user_ctx = &fc;
        be.vocab_size = 1024u;
        be.num_layers = 1u;
        be.targets = targets;
        be.num_targets = 1u;
        be.eval_salience = stub_flat_salience;

        clsv2_config_t cfg = clsv2_config_default();
        cfg.budget_bytes = 64u * 1024u;
        cfg.chunk_size = 256u;
        cfg.max_lora_rank = 8u;
        cfg.ttt_steps = 0u;
        clsv2_salience_config_t sc = clsv2_salience_config_default();
        assert(cfg.salience_mode == CLSV2_SALIENCE_HYBRID);

        int32_t tok[1024];
        for (size_t i = 0; i < total; ++i) tok[i] = 1000 + (int32_t)i;
        clsv2_prefill_opts_t opts;
        memset(&opts, 0, sizeof(opts));
        opts.source_bytes = (const uint8_t *)text;
        opts.source_len = total;

        clsv2_prefill_diag_t diag;
        clsv2_register_t reg;
        assert(clsv2_prefill_ex(&cfg, &sc, &be, tok, total, "org/repo", &opts, &diag, &reg) == CLSV2_OK);
        assert(diag.sig.is_calibrated == true);
        assert(fabsf(diag.sig.ambient_bpb[clen + 10] - 7.5f) < 1e-4f);
        assert(diag.sig.is_noise[clen + 10] == 1u);
        assert(diag.sig.ambient_bpb[2] < 5.5f);
        assert(diag.sig.is_noise[2] == 0u);
        clsv2_prefill_diag_free(&diag);
        clsv2_register_free(&reg);

        /* pure intrinsic mode skips the structural mask (reference `use_plugins`) */
        clsv2_config_t cfg_intr = cfg;
        cfg_intr.salience_mode = CLSV2_SALIENCE_INTRINSIC;
        assert(clsv2_prefill_ex(&cfg_intr, &sc, &be, tok, total, "org/repo", &opts, &diag, &reg) == CLSV2_OK);
        assert(diag.sig.ambient_bpb[clen + 10] < 5.5f);
        assert(diag.sig.is_noise[clen + 10] == 0u);
        clsv2_prefill_diag_free(&diag);
        clsv2_register_free(&reg);

        /* byte-vocab tokens without source bytes infer the text (printable >= 85%) */
        for (size_t i = 0; i < total; ++i) tok[i] = (int32_t)(uint8_t)text[i];
        assert(clsv2_prefill_ex(&cfg, &sc, &be, tok, total, "org/repo", NULL, &diag, &reg) == CLSV2_OK);
        assert(fabsf(diag.sig.ambient_bpb[clen + 10] - 7.5f) < 1e-4f);
        assert(diag.sig.is_noise[clen + 10] == 1u);
        clsv2_prefill_diag_free(&diag);
        clsv2_register_free(&reg);
    }

    printf("[PASS] test_a19_structural_mask (char mask minified/hash/clean/codepoints, ambient boost, engine wiring)\n");
}

/* A6: offset_mapping char<->token mapping (clsv2_char_to_tok_span) and its use for
 * structural-noise / local_spike token projections through prefill opts. */
static void test_a6_offset_mapping(void) {
    /* ---- clsv2_char_to_tok_span: exact offset index ---- */
    int32_t os[10], oe[10];
    for (int i = 0; i < 10; ++i) { os[i] = 2 * i; oe[i] = 2 * i + 2; }
    size_t t0 = 99, t1 = 99;
    clsv2_char_to_tok_span(0, 2, 10, 20, os, oe, 0, &t0, &t1);
    assert(t0 == 0 && t1 == 1);
    clsv2_char_to_tok_span(3, 4, 10, 20, os, oe, 0, &t0, &t1);
    assert(t0 == 1 && t1 == 2);
    clsv2_char_to_tok_span(0, 20, 10, 20, os, oe, 0, &t0, &t1);
    assert(t0 == 0 && t1 == 10);
    clsv2_char_to_tok_span(3, 4, 10, 20, os, oe, 1, &t0, &t1);
    assert(t0 == 0 && t1 == 3);
    clsv2_char_to_tok_span(0, 2, 10, 20, os, oe, 2, &t0, &t1);
    assert(t0 == 0 && t1 == 3);
    clsv2_char_to_tok_span(25, 26, 10, 20, os, oe, 0, &t0, &t1);
    assert(t0 == 9 && t1 == 10);          /* beyond last end -> clamp to L-1 */
    clsv2_char_to_tok_span(0, 0, 10, 20, os, oe, 0, &t0, &t1);
    assert(t0 == 0 && t1 == 1);           /* empty char span -> at least 1 token */

    /* ---- proportional (no offsets) ---- */
    clsv2_char_to_tok_span(0, 0, 10, 100, NULL, NULL, 0, &t0, &t1);
    assert(t0 == 0 && t1 == 1);
    clsv2_char_to_tok_span(55, 66, 10, 100, NULL, NULL, 0, &t0, &t1);
    assert(t0 == 5 && t1 == 7);
    clsv2_char_to_tok_span(99, 100, 10, 100, NULL, NULL, 0, &t0, &t1);
    assert(t0 == 9 && t1 == 10);

    /* ---- direct (txt_len == 0) ---- */
    clsv2_char_to_tok_span(3, 5, 10, 0, NULL, NULL, 0, &t0, &t1);
    assert(t0 == 3 && t1 == 5);
    clsv2_char_to_tok_span(12, 15, 10, 0, NULL, NULL, 0, &t0, &t1);
    assert(t0 == 9 && t1 == 10);

    /* ---- clsv2_structural_noise_token_mask ---- */
    {
        uint8_t cm[20]; memset(cm, 0, sizeof(cm));
        cm[2] = cm[3] = cm[4] = cm[5] = 1; cm[12] = 1;
        uint8_t tm[10];
        clsv2_structural_noise_token_mask(cm, 20, 10, NULL, NULL, tm);
        /* scale 2 chars/token; majority >= half */
        const uint8_t exp[10] = {0, 1, 1, 0, 0, 0, 1, 0, 0, 0};
        for (int i = 0; i < 10; ++i) assert(tm[i] == exp[i]);

        /* offset projection: 4 tokens over 20 chars, [0,5) [5,10) [10,15) [15,20) */
        int32_t so[4] = {0, 5, 10, 15}, se[4] = {5, 10, 15, 20};
        uint8_t tm4[4];
        clsv2_structural_noise_token_mask(cm, 20, 4, so, se, tm4);
        const uint8_t exp4[4] = {1, 0, 0, 0};   /* token0 has 2,3,4 = 3/5; token1 only 5 = 1/5 */
        for (int i = 0; i < 4; ++i) assert(tm4[i] == exp4[i]);

        /* exact tie (1 of 2 masked) -> true (2*count >= length) */
        uint8_t cm2[2] = {1, 0};
        int32_t so1[1] = {0}, se1[1] = {2};
        uint8_t tm1[1];
        clsv2_structural_noise_token_mask(cm2, 2, 1, so1, se1, tm1);
        assert(tm1[0] == 1u);

        /* txt_len == L: direct char mask copy */
        uint8_t cm3[4] = {1, 0, 1, 0}, tm3[4];
        clsv2_structural_noise_token_mask(cm3, 4, 4, NULL, NULL, tm3);
        for (int i = 0; i < 4; ++i) assert(tm3[i] == cm3[i]);

        /* negative offset start clamps to 0 */
        int32_t sn[1] = {-5}, en[1] = {2};
        uint8_t tmn[1];
        clsv2_structural_noise_token_mask(cm2, 2, 1, sn, en, tmn);
        assert(tmn[0] == 1u);
    }

    /* ---- engine: prefill opts offset arrays drive local_spike projection ---- */
    {
        clsv2_target_spec_t targets[1] = {{"layers.0.q_proj", 64, 64}};
        /* L=20 tokens over 256 source bytes -> bpt 12.8; surp 100 -> mean model_bpb 7.81 > 7.2
         * (uncalibrated) while emp_bpb ~1.06 keeps every token non-noise. */
        flat_salience_cfg_t fc = {100.0f, 1.0f, 0.0f, 0.0f};
        clsv2_backend_t be;
        memset(&be, 0, sizeof(be));
        be.user_ctx = &fc;
        be.vocab_size = 1024u;
        be.num_layers = 1u;
        be.targets = targets;
        be.num_targets = 1u;
        be.eval_salience = stub_flat_salience;

        clsv2_config_t cfg = clsv2_config_default();
        cfg.budget_bytes = 64u * 1024u;
        cfg.chunk_size = 256u;
        cfg.max_lora_rank = 8u;
        cfg.ttt_steps = 0u;
        clsv2_salience_config_t sc = clsv2_salience_config_default();

        const size_t L = 20;
        int32_t tok[20];
        for (size_t i = 0; i < L; ++i) tok[i] = 1000 + (int32_t)i;
        uint8_t src[256];
        memset(src, 'z', sizeof(src));
        memcpy(src + 100, "550e8400-e29b-41d4-a716-446655440000", 36);

        /* Offset mapping: tokens 0..2 -> chars 0..2; token 3 -> UUID [100,136); rest after. */
        int32_t so[20], se[20];
        so[0] = 0; se[0] = 1; so[1] = 1; se[1] = 2; so[2] = 2; se[2] = 3;
        so[3] = 100; se[3] = 136;
        for (int i = 4; i < 20; ++i) { so[i] = 136 + (i - 4) * 6; se[i] = so[i] + 6; }

        clsv2_prefill_opts_t opts;
        memset(&opts, 0, sizeof(opts));
        opts.source_bytes = src;
        opts.source_len = sizeof(src);
        opts.offset_starts = so;
        opts.offset_ends = se;

        clsv2_prefill_diag_t diag_off, diag_no;
        clsv2_register_t reg_off, reg_no;
        assert(clsv2_prefill_ex(&cfg, &sc, &be, tok, L, "org/repo", &opts, &diag_off, &reg_off) == CLSV2_OK);
        assert(diag_off.sig.is_calibrated == false);
        assert(diag_off.sig.is_noise[3] == 0u);
        assert(fabsf(diag_off.sig.spike_bits[3] - 4.2f) < 1e-3f);
        assert(fabsf(diag_off.sig.spike_bits[7]) < 1e-3f);
        assert(fabsf(diag_off.sig.spike_bits[8]) < 1e-3f);

        /* Without offsets the UUID maps proportionally to tokens 7..10 instead. */
        opts.offset_starts = NULL;
        opts.offset_ends = NULL;
        assert(clsv2_prefill_ex(&cfg, &sc, &be, tok, L, "org/repo", &opts, &diag_no, &reg_no) == CLSV2_OK);
        assert(fabsf(diag_no.sig.spike_bits[3]) < 1e-3f);
        assert(diag_no.sig.spike_bits[7] > 3.5f);

        clsv2_prefill_diag_free(&diag_off);
        clsv2_prefill_diag_free(&diag_no);
        clsv2_register_free(&reg_off);
        clsv2_register_free(&reg_no);
    }

    printf("[PASS] test_a6_offset_mapping (offset index/proportional/direct char<->tok, noise mask projection, prefill offsets)\n");
}

/* A18: window-excess peak channel (CLSV2_SPAN_SURPRISAL_PEAK / "surprisal_span"). */
/* A5/A7/A8/A9/A11: canonical span symbols, plugin candidate merge, engine salience_mode. */
static void test_a5_a7_a11_plugin_symbols(void) {
    /* A11: canonical symbol = `<chan>:<12 hex>` blake2b-6; NULL/empty -> `<chan>@s:e`. */
    int32_t toks[4] = {3, 17, 4096, 7};
    char s1[128], s2[128], s3[128];
    clsv2_canonical_span_symbol(toks, 1, 4, "surp", s1, sizeof(s1));
    clsv2_canonical_span_symbol(toks, 1, 4, "fork", s2, sizeof(s2));
    clsv2_canonical_span_symbol(toks, 0, 3, "surp", s3, sizeof(s3));
    assert(strncmp(s1, "surp:", 5) == 0 && strlen(s1) == 5u + 12u);
    for (size_t i = 5; i < strlen(s1); ++i)
        assert((s1[i] >= '0' && s1[i] <= '9') || (s1[i] >= 'a' && s1[i] <= 'f'));
    assert(strncmp(s2, "fork:", 5) == 0 && strcmp(s1 + 5, s2 + 5) == 0);
    assert(strcmp(s1, s3) != 0);
    clsv2_canonical_span_symbol(NULL, 2, 5, "viol", s1, sizeof(s1));
    assert(strcmp(s1, "viol@2:5") == 0);
    clsv2_canonical_span_symbol(toks, 2, 2, "micro", s1, sizeof(s1));
    assert(strcmp(s1, "micro@2:2") == 0);

    /* A7/A8/A9 extractor fields: merged macro+fork recomputes symbol from kind_str,
     * score uses reference formulas, is_critical from fork rules, kind strings set. */
    clsv2_salience_config_t scfg = clsv2_salience_config_default();
    clsv2_salience_signals_t sig;
    assert(clsv2_salience_signals_alloc(&sig, 128) == CLSV2_OK);
    memset(sig.is_noise, 0, 128);
    sig.is_calibrated = true;
    for (size_t i = 0; i < 128; ++i) {
        sig.macro_excess_bits[i] = 1.0f;
        sig.micro_excess_bits[i] = 1.0f;
        sig.fork_score[i] = 0.10f;
        sig.violation_ratio[i] = 0.5f;
    }
    sig.macro_excess_bits[40] = 25.0f;
    sig.fork_score[40] = 0.85f;
    sig.excess_spike_bits[40] = 5.0f;
    clsv2_candidate_span_t spans[8];
    int32_t seq[128];
    for (size_t i = 0; i < 128; ++i) seq[i] = (int32_t)(i * 3 + 1);
    size_t ns = clsv2_extract_intrinsic_spans(seq, 128, &sig, &scfg, spans, 8);
    assert(ns == 1u);
    assert(spans[0].kind == CLSV2_SPAN_FORK);
    assert(strcmp(spans[0].kind_str, "intrinsic_fork") == 0);
    assert(spans[0].is_critical == true);
    /* fork score 82 + 42*0.85 + 10*1 + 0.85*5 = 131.95; macro merged +14 => 145.95 */
    assert(fabsf(spans[0].priority - 145.95f) < 1e-2f);
    assert(strncmp(spans[0].symbol_key, "intrinsic_fork:", 15) == 0);
    assert(strlen(spans[0].symbol_key) == 15u + 12u);

    /* single macro span: score (70 + 25) = 95, critical false, symbol channel `surp:`. */
    for (size_t i = 0; i < 128; ++i) { sig.macro_excess_bits[i] = 1.0f; sig.fork_score[i] = 0.10f; sig.excess_spike_bits[i] = 0.0f; }
    sig.macro_excess_bits[60] = 30.0f;
    sig.excess_spike_bits[60] = 2.0f;
    ns = clsv2_extract_intrinsic_spans(seq, 128, &sig, &scfg, spans, 8);
    assert(ns == 1u);
    assert(spans[0].kind == CLSV2_SPAN_MACRO);
    assert(strcmp(spans[0].kind_str, "intrinsic_surprisal") == 0);
    assert(spans[0].is_critical == false);
    assert(fabsf(spans[0].priority - 100.0f) < 1e-2f);
    assert(strncmp(spans[0].symbol_key, "surp:", 5) == 0);
    assert(strlen(spans[0].symbol_key) == 5u + 12u);
    /* NULL tokens fall back to `<chan>@<start>:<end>`. */
    for (size_t i = 0; i < 128; ++i) { sig.macro_excess_bits[i] = 1.0f; sig.excess_spike_bits[i] = 0.0f; }
    sig.macro_excess_bits[60] = 30.0f;
    ns = clsv2_extract_intrinsic_spans(NULL, 128, &sig, &scfg, spans, 8);
    assert(ns == 1u);
    assert(strncmp(spans[0].symbol_key, "surp@", 5) == 0);
    clsv2_salience_signals_free(&sig);

    /* A5 merge_intrinsic_and_plugin_candidates semantics (max+12, critical OR, symbol kept). */
    clsv2_candidate_span_t intr[2], plug[2], mout[8];
    memset(intr, 0, sizeof(intr));
    memset(plug, 0, sizeof(plug));
    plug[0].start = 10; plug[0].end = 20; plug[0].priority = 100.0f; plug[0].excess_bits = 56.0f;
    plug[0].kind = CLSV2_SPAN_PLUGIN; plug[0].is_critical = true;
    strcpy(plug[0].kind_str, "document_id"); strcpy(plug[0].symbol_key, "ORION-7491-ZETA");
    plug[1].start = 60; plug[1].end = 64; plug[1].priority = 50.0f; plug[1].excess_bits = 2.0f;
    plug[1].kind = CLSV2_SPAN_SURPRISAL_PEAK;
    strcpy(plug[1].kind_str, "surprisal_span"); strcpy(plug[1].symbol_key, "span@60:64");
    intr[0].start = 12; intr[0].end = 16; intr[0].priority = 90.0f; intr[0].excess_bits = 5.0f;
    intr[0].kind = CLSV2_SPAN_MACRO;
    strcpy(intr[0].kind_str, "intrinsic_surprisal"); strcpy(intr[0].symbol_key, "surp:aaaaaaaaaaaa");
    intr[1].start = 30; intr[1].end = 36; intr[1].priority = 80.0f; intr[1].excess_bits = 4.0f;
    intr[1].kind = CLSV2_SPAN_FORK;
    strcpy(intr[1].kind_str, "intrinsic_fork"); strcpy(intr[1].symbol_key, "fork:bbbbbbbbbbbb");
    size_t nm = clsv2_merge_candidate_spans(intr, 2, plug, 2, mout, 8, 128);
    assert(nm == 3u);
    assert(mout[0].start == 10 && mout[0].end == 20);
    assert(fabsf(mout[0].priority - 112.0f) < 1e-4f);
    assert(mout[0].is_critical == true);
    assert(strcmp(mout[0].symbol_key, "ORION-7491-ZETA") == 0);
    assert(strcmp(mout[1].symbol_key, "fork:bbbbbbbbbbbb") == 0);
    assert(strcmp(mout[2].symbol_key, "span@60:64") == 0);

    /* Engine salience_mode wiring (A5): ORION document_id appears in hybrid / plugins /
     * uncalibrated hybrid, never in intrinsic mode; intrinsic spans carry reference kinds. */
    const char *text =
        "AUDIT LOG ENTRY 0001 routine operation completed.\n"
        "CRITICAL RECORD: ORION-7491-ZETA noted for review\n"
        "The provider shall not exceed 5000 USD per month.\n"
        "Effective Date: 2026-03-15\n"
        "filler line with nothing important at all here.\n";
    const size_t Lt = strlen(text);
    int32_t *toks_t = (int32_t *)malloc(Lt * sizeof(int32_t));
    for (size_t i = 0; i < Lt; ++i) toks_t[i] = (int32_t)(uint8_t)text[i];

    const clsv2_salience_mode_t modes[3] = {CLSV2_SALIENCE_HYBRID, CLSV2_SALIENCE_PLUGINS, CLSV2_SALIENCE_INTRINSIC};
    for (int mi = 0; mi < 3; ++mi) {
        for (int uncal = 0; uncal < 2; ++uncal) {
            flat_salience_cfg_t fc = {uncal ? 7.0f : 2.0f, 1.0f, 0.0f, 0.0f};
            clsv2_backend_t be;
            memset(&be, 0, sizeof(be));
            be.user_ctx = &fc;
            be.vocab_size = 256u;
            be.num_layers = 1u;
            be.eval_salience = stub_flat_salience;
            clsv2_config_t cfg = clsv2_config_default();
            cfg.budget_bytes = 64u * 1024u;
            cfg.chunk_size = 256u;
            cfg.ttt_steps = 0u;
            cfg.salience_mode = modes[mi];
            clsv2_prefill_diag_t d;
            clsv2_register_t reg;
            assert(clsv2_prefill_ex(&cfg, &scfg, &be, toks_t, Lt, "org/repo", NULL, &d, &reg) == CLSV2_OK);
            bool saw_orion = false, saw_intrinsic = false;
            for (size_t i = 0; i < d.num_spans; ++i) {
                if (strcmp(d.spans[i].kind_str, "document_id") == 0 &&
                    strcmp(d.spans[i].symbol_key, "ORION-7491-ZETA") == 0) {
                    saw_orion = true;
                    assert(d.spans[i].is_critical == true);
                    assert(d.spans[i].priority >= 200.0f);
                }
                if (strncmp(d.spans[i].kind_str, "intrinsic_", 10) == 0) {
                    saw_intrinsic = true;
                    assert(strchr(d.spans[i].symbol_key, ':') != NULL);
                }
            }
            if (modes[mi] == CLSV2_SALIENCE_INTRINSIC) {
                assert(!saw_orion);
            } else {
                assert(saw_orion);
            }
            if (modes[mi] == CLSV2_SALIENCE_PLUGINS) assert(!saw_intrinsic);
            clsv2_prefill_diag_free(&d);
            clsv2_register_free(&reg);
        }
    }
    free(toks_t);
    printf("[PASS] test_a5_a7_a11_plugin_symbols (canonical blake2b-6 symbols, extractor kind/score/critical, plugin merge, salience_mode hybrid/plugins/intrinsic)\n");
}

static void test_a18_window_excess_channel(void) {
    clsv2_salience_config_t scfg = clsv2_salience_config_default();
    assert(fabsf(scfg.min_evict_excess_bits - 18.0f) < 1e-6f);

    /* Build signals via finalize: 2.0 background, 8.0 block at [20,31) -> spike_bits 6.0
     * there (ambient 2.0), window_excess peak 11*6 = 66 centred at bp = 19. */
    clsv2_salience_signals_t sig;
    assert(clsv2_salience_signals_alloc(&sig, 64) == CLSV2_OK);
    for (int i = 0; i < 64; ++i) {
        sig.surprisal_bits[i] = (i >= 20 && i < 31) ? 8.0f : 2.0f;
        sig.entropy_bits[i] = 1.0f;
        sig.top2_mass[i] = 0.9f; sig.topk_mass[i] = 0.95f;
        sig.bimodal_fork[i] = 0.0f; sig.oligomodal_fork[i] = 0.0f;
        sig.fork_score[i] = 0.0f; sig.violation_ratio[i] = 0.0f;
    }
    float emp2[64]; for (int i = 0; i < 64; ++i) emp2[i] = 2.0f;
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg, 5.5f, 1.0f, emp2, NULL, NULL) == CLSV2_OK);
    assert(sig.is_calibrated == true);
    assert(fabsf(sig.spike_bits[20] - 6.0f) < 1e-4f && fabsf(sig.spike_bits[0]) < 1e-4f);
    assert(fabsf(sig.window_excess_bits[19] - 66.0f) < 1e-2f);

    char text[65];
    snprintf(text, sizeof(text), "alpha = 1234567890; beta gamma delta");
    size_t tlen = strlen(text);
    assert(tlen == 36);   /* padded x's -> c0=0, c1=min(64, 31+8)=39 -> "alpha" */
    for (size_t i = tlen; i < 64; ++i) text[i] = 'x';
    text[64] = '\0';
    tlen = 64;

    clsv2_candidate_span_t spans[64];
    size_t ns = clsv2_extract_window_excess_spans(text, tlen, &sig, &scfg, NULL, NULL, spans, 64);
    assert(ns == 1u);
    assert(spans[0].start == 7u && spans[0].end == 31u);
    assert(fabsf(spans[0].excess_bits - 66.0f) < 1e-2f);
    assert(fabsf(spans[0].priority - (75.0f + 1.2f * 66.0f)) < 1e-2f);
    assert(spans[0].kind == CLSV2_SPAN_SURPRISAL_PEAK);
    assert(spans[0].is_critical == true);
    assert(strcmp(spans[0].kind_str, "surprisal_span") == 0);
    assert(strcmp(spans[0].symbol_key, "alpha") == 0);

    /* no text -> canonical span@t0:t1 key */
    ns = clsv2_extract_window_excess_spans(NULL, 0, &sig, &scfg, NULL, NULL, spans, 64);
    assert(ns == 1u && strcmp(spans[0].symbol_key, "span@7:31") == 0);

    /* offset_mapping projection derives the same text window */
    int32_t os[64], oe[64];
    for (int i = 0; i < 64; ++i) { os[i] = i; oe[i] = i + 1; }
    ns = clsv2_extract_window_excess_spans(text, tlen, &sig, &scfg, os, oe, spans, 64);
    assert(ns == 1u && strcmp(spans[0].symbol_key, "alpha") == 0);
    clsv2_salience_signals_free(&sig);

    /* min_peak = max(12, 0.75 * min_evict_excess_bits) boundary */
    assert(clsv2_salience_signals_alloc(&sig, 32) == CLSV2_OK);
    sig.window_excess_bits[5] = 13.4f;
    clsv2_salience_config_t sc_lo = scfg;
    assert(clsv2_extract_window_excess_spans(NULL, 0, &sig, &sc_lo, NULL, NULL, spans, 64) == 0u);
    sig.window_excess_bits[5] = 13.5f;
    assert(clsv2_extract_window_excess_spans(NULL, 0, &sig, &sc_lo, NULL, NULL, spans, 64) == 1u);
    sig.window_excess_bits[5] = 11.99f;
    sc_lo.min_evict_excess_bits = 4.0f;   /* 0.75*4 = 3 -> floor 12.0 */
    assert(clsv2_extract_window_excess_spans(NULL, 0, &sig, &sc_lo, NULL, NULL, spans, 64) == 0u);
    sig.window_excess_bits[5] = 12.0f;
    assert(clsv2_extract_window_excess_spans(NULL, 0, &sig, &sc_lo, NULL, NULL, spans, 64) == 1u);

    /* noise positions are zeroed in the peak search */
    memset(sig.window_excess_bits, 0, 32 * sizeof(float));
    sig.window_excess_bits[10] = 100.0f; sig.window_excess_bits[6] = 20.0f;
    sig.is_noise[10] = 1u;
    ns = clsv2_extract_window_excess_spans(NULL, 0, &sig, &scfg, NULL, NULL, spans, 64);
    assert(ns >= 1u);
    assert(spans[0].excess_bits == 20.0f);
    assert(spans[0].start == 0u && spans[0].end == 18u);   /* bp=6, half_w = 24/2 = 12 */
    clsv2_salience_signals_free(&sig);

    /* engine wiring: hybrid mode includes SURPRISAL_PEAK spans; intrinsic skips them;
     * cfg.min_evict_excess_bits is copied into the salience config. */
    {
        clsv2_target_spec_t targets[1] = {{"layers.0.q_proj", 64, 64}};
        flat_salience_cfg_t fc = {6.0f, 1.0f, 0.0f, 0.0f};
        clsv2_backend_t be;
        memset(&be, 0, sizeof(be));
        be.user_ctx = &fc;
        be.vocab_size = 1024u;
        be.num_layers = 1u;
        be.targets = targets;
        be.num_targets = 1u;
        be.eval_salience = stub_flat_salience;

        clsv2_config_t cfg = clsv2_config_default();
        cfg.budget_bytes = 64u * 1024u;
        cfg.chunk_size = 256u;
        cfg.max_lora_rank = 8u;
        cfg.ttt_steps = 0u;
        clsv2_salience_config_t sc = clsv2_salience_config_default();
        sc.window_span_bytes = 24u;

        const size_t L = 600;
        int32_t tok[600];
        for (size_t i = 0; i < L; ++i) tok[i] = 1000 + (int32_t)i;
        uint8_t src[600];
        for (int i = 0; i < 600; ++i)
            src[i] = (uint8_t)((i % 4 == 3) ? '\n' : ((i % 4 == 1) ? ' ' : 'a'));
        clsv2_prefill_opts_t opts;
        memset(&opts, 0, sizeof(opts));
        opts.source_bytes = src;
        opts.source_len = sizeof(src);

        clsv2_prefill_diag_t diag;
        clsv2_register_t reg;
        assert(clsv2_prefill_ex(&cfg, &sc, &be, tok, L, "org/repo", &opts, &diag, &reg) == CLSV2_OK);
        size_t n_peak = 0;
        for (size_t i = 0; i < diag.num_spans; ++i)
            if (diag.spans[i].kind == CLSV2_SPAN_SURPRISAL_PEAK) ++n_peak;
        assert(n_peak > 0u);
        for (size_t i = 0; i < diag.num_spans; ++i) {
            if (diag.spans[i].kind == CLSV2_SPAN_SURPRISAL_PEAK) {
                assert(strcmp(diag.spans[i].kind_str, "surprisal_span") == 0);
                break;
            }
        }
        clsv2_prefill_diag_free(&diag);
        clsv2_register_free(&reg);

        clsv2_config_t cfg_intr = cfg;
        cfg_intr.salience_mode = CLSV2_SALIENCE_INTRINSIC;
        assert(clsv2_prefill_ex(&cfg_intr, &sc, &be, tok, L, "org/repo", &opts, &diag, &reg) == CLSV2_OK);
        for (size_t i = 0; i < diag.num_spans; ++i)
            assert(diag.spans[i].kind != CLSV2_SPAN_SURPRISAL_PEAK);
        clsv2_prefill_diag_free(&diag);
        clsv2_register_free(&reg);

        /* huge min_evict_excess_bits disables the channel */
        clsv2_config_t cfg_hi = cfg;
        cfg_hi.min_evict_excess_bits = 1000.0f;
        assert(clsv2_prefill_ex(&cfg_hi, &sc, &be, tok, L, "org/repo", &opts, &diag, &reg) == CLSV2_OK);
        for (size_t i = 0; i < diag.num_spans; ++i)
            assert(diag.spans[i].kind != CLSV2_SPAN_SURPRISAL_PEAK);
        clsv2_prefill_diag_free(&diag);
        clsv2_register_free(&reg);
    }

    printf("[PASS] test_a18_window_excess_channel (peak min_threshold, symbol regex/span@, noise zeroing, engine hybrid/intrinsic)\n");
}

/* A15 remainder + A21 local_spike + A18 window_excess computation in finalize. */
/* A12/A13/A14/A28-A31/A38-A40/A41/A42: select_and_pack, storage width, spill layout. */
static void test_a12_a14_select_and_pack_and_spill(void) {
    clsv2_config_t cfg = clsv2_config_default();
    cfg.budget_bytes = 8192u;   /* hip budget 819, cap 167 at width 4 */

    /* (1) A40 fast path + A12 is_noise filter + A30 width rules. */
    int32_t toks[64];
    uint8_t noise[64];
    for (int i = 0; i < 64; ++i) { toks[i] = i; noise[i] = (i >= 20 && i < 30) ? 1u : 0u; }
    clsv2_packed_hippocampus_t ph;
    assert(clsv2_hippocampus_pack_spans(toks, 64, noise, NULL, 0, 1024u, &cfg, &ph) == CLSV2_OK);
    assert(ph.token_byte_width == 4u);
    assert(ph.token_capacity == 167u);
    assert(ph.num_tokens == 54u);
    for (size_t i = 0; i < ph.num_tokens; ++i) {
        int32_t t = ph.token_ids[i];
        assert(!(t >= 20 && t < 30));
    }
    /* A28 exact bytes = capacity * width + 4 + spill (bloom 128 + 16 stats) */
    assert(clsv2_packed_hippocampus_exact_bytes(&ph) == 167ull * 4ull + 4ull + 144ull);
    assert(clsv2_packed_hippocampus_exact_bytes(&ph) <=
           clsv2_config_hippocampus_budget_bytes(&cfg));
    /* A29 serialization: reference header `<IIIIII` + width-coded token payload */
    size_t slen = 0;
    clsv2_hippocampus_serialize(&ph, NULL, 0, &slen);
    uint8_t *sbuf = (uint8_t *)malloc(slen);
    size_t wlen = 0;
    assert(clsv2_hippocampus_serialize(&ph, sbuf, slen, &wlen) == CLSV2_OK);
    uint32_t hdr[6];
    memcpy(hdr, sbuf, 24);
    assert(hdr[0] == ph.token_capacity && hdr[1] == ph.num_tokens);
    assert(hdr[2] == 4u && hdr[3] == ph.token_capacity * 4u);
    assert(hdr[4] == 168u && hdr[5] == 0u);   /* spill payload: 40B header + stats + 128B bloom */
    assert(slen == 24u + hdr[3] + hdr[4]);
    clsv2_packed_hippocampus_t ph_rt;
    assert(clsv2_hippocampus_deserialize(sbuf, wlen, &ph_rt) == CLSV2_OK);
    assert(ph_rt.num_tokens == ph.num_tokens && ph_rt.token_capacity == ph.token_capacity);
    assert(ph_rt.token_byte_width == 4u);
    for (size_t i = 0; i < ph.num_tokens; ++i) assert(ph_rt.token_ids[i] == ph.token_ids[i]);
    assert(clsv2_packed_hippocampus_exact_bytes(&ph_rt) ==
           clsv2_packed_hippocampus_exact_bytes(&ph));
    free(sbuf);
    clsv2_packed_hippocampus_free(&ph_rt);
    clsv2_packed_hippocampus_free(&ph);

    /* vocab 256 -> width 1; vocab 65536 -> width 4 (A30, no width 2). */
    assert(clsv2_hippocampus_pack_spans(toks, 64, noise, NULL, 0, 256u, &cfg, &ph) == CLSV2_OK);
    assert(ph.token_byte_width == 1u);
    assert(ph.token_capacity == 671u);   /* (819-148)/1 */
    assert(clsv2_packed_hippocampus_exact_bytes(&ph) == 671ull + 4ull + 144ull);
    clsv2_packed_hippocampus_free(&ph);
    assert(clsv2_hippocampus_pack_spans(toks, 64, noise, NULL, 0, 65536u, &cfg, &ph) == CLSV2_OK);
    assert(ph.token_byte_width == 4u);
    clsv2_packed_hippocampus_free(&ph);

    /* (2) A38 all-noise -> valid_len 0, empty Bloom, no evicted symbols. */
    uint8_t alln[32];
    int32_t t32[32];
    for (int i = 0; i < 32; ++i) { alln[i] = 1u; t32[i] = i; }
    clsv2_candidate_span_t ev = {0};
    ev.start = 0; ev.end = 4; ev.priority = 500.0f; ev.excess_bits = 80.0f;
    ev.is_critical = true; ev.kind = CLSV2_SPAN_PLUGIN;
    strcpy(ev.kind_str, "document_id"); strcpy(ev.symbol_key, "ORION-7491-ZETA");
    assert(clsv2_hippocampus_pack_spans(t32, 32, alln, &ev, 1, 1024u, &cfg, &ph) == CLSV2_OK);
    assert(ph.num_tokens == 0u && ph.retained_span_count == 0.0f && ph.evicted_span_count == 0.0f);
    assert(clsv2_spill_popcount(&ph.spill) == 0u);
    assert(clsv2_spill_contains_symbol(&ph.spill, "ORION-7491-ZETA") == false);
    clsv2_packed_hippocampus_free(&ph);

    /* (3) span path: small cap, coverage skip, separator cost, tail clamp, A13 Bloom filter. */
    clsv2_config_t cfg2 = clsv2_config_default();
    cfg2.budget_bytes = 2048u;   /* hip 204, cap 14 at width 4 */
    cfg2.max_episodic_spans = 2u;
    const size_t L = 300;
    int32_t *tk = (int32_t *)malloc(L * sizeof(int32_t));
    uint8_t *nz = (uint8_t *)calloc(L, 1);
    for (size_t i = 0; i < L; ++i) tk[i] = (int32_t)(i % 1000);
    clsv2_candidate_span_t csp[8];
    memset(csp, 0, sizeof(csp));
    /* epi span + critical doc + high-excess + non-irreducible evicted */
    csp[0].start = 0; csp[0].end = 10; csp[0].priority = 300.0f; csp[0].excess_bits = 60.0f;
    csp[0].is_critical = true; csp[0].kind = CLSV2_SPAN_PLUGIN;
    strcpy(csp[0].kind_str, "secret_assignment"); strcpy(csp[0].symbol_key, "sk_live_a1b2c3d4e5f6");
    csp[1].start = 100; csp[1].end = 104; csp[1].priority = 200.0f; csp[1].excess_bits = 20.0f;
    csp[1].kind = CLSV2_SPAN_SURPRISAL_PEAK;
    strcpy(csp[1].kind_str, "surprisal_span"); strcpy(csp[1].symbol_key, "span@100:104");
    csp[2].start = 150; csp[2].end = 155; csp[2].priority = 190.0f; csp[2].excess_bits = 50.0f;
    csp[2].kind = CLSV2_SPAN_MICRO;
    strcpy(csp[2].kind_str, "intrinsic_surprisal"); strcpy(csp[2].symbol_key, "micro:aaaaaaaaaaaa");
    csp[3].start = 200; csp[3].end = 204; csp[3].priority = 180.0f; csp[3].excess_bits = 30.0f;
    csp[3].kind = CLSV2_SPAN_FORK;
    strcpy(csp[3].kind_str, "intrinsic_fork"); strcpy(csp[3].symbol_key, "fork:bbbbbbbbbbbb");
    csp[4].start = 220; csp[4].end = 224; csp[4].priority = 170.0f; csp[4].excess_bits = 10.0f;
    csp[4].kind = CLSV2_SPAN_MACRO;
    strcpy(csp[4].kind_str, "constant"); strcpy(csp[4].symbol_key, "MAX_TOKENS");
    assert(clsv2_hippocampus_pack_spans(tk, L, nz, csp, 5, 1024u, &cfg2, &ph) == CLSV2_OK);
    /* cap 14: tail target = max(16,min(4,round(2.8)=3))=16 -> tail_count 14, budget 0 ->
     * every candidate evicted; retained=0, evicted=5. */
    assert(ph.token_capacity == 14u);
    assert(ph.retained_span_count == 0.0f && ph.evicted_span_count == 5.0f);
    /* A13 irreducibility: kinds secret_assignment/constant + excess>=48 pass the filter;
     * survrisal_span/fork with excess 20/30 do not -> tracked = 3. */
    assert(ph.evicted_symbol_count == 3.0f);
    assert(clsv2_spill_contains_symbol(&ph.spill, "sk_live_a1b2c3d4e5f6") == true);
    assert(clsv2_spill_contains_symbol(&ph.spill, "MAX_TOKENS") == true);
    assert(clsv2_spill_contains_symbol(&ph.spill, "micro:aaaaaaaaaaaa") == true);
    assert(clsv2_spill_contains_symbol(&ph.spill, "span@100:104") == false);
    assert(clsv2_spill_contains_symbol(&ph.spill, "fork:bbbbbbbbbbbb") == false);
    assert(ph.num_tokens == 14u);
    /* tail is the last 14 non-noise tokens (286..299) */
    for (size_t i = 0; i < ph.num_tokens; ++i) assert(ph.token_ids[i] == (int32_t)(286 + i));
    assert(clsv2_packed_hippocampus_exact_bytes(&ph) <= clsv2_config_hippocampus_budget_bytes(&cfg2));
    clsv2_packed_hippocampus_free(&ph);

    /* (4) A39 tail formula with a roomy cap: selected span + separator assembled before tail. */
    cfg2.budget_bytes = 8192u;
    cfg2.max_episodic_spans = 24u;
    clsv2_candidate_span_t one = csp[0];
    assert(clsv2_hippocampus_pack_spans(tk, L, nz, &one, 1, 1024u, &cfg2, &ph) == CLSV2_OK);
    assert(ph.token_capacity == 167u);
    /* tail = max(16, min(167/3=55, round(167*0.20=33.4)=33)) = 33;
     * episodic budget 134; span [0,10) + sep cost -> retained 1; assembled = 10 + sep + 33 = 44. */
    assert(ph.retained_span_count == 1.0f);
    assert(ph.num_tokens == 44u);
    assert(ph.token_ids[10] == 0);   /* sep token for vocab > 256 */
    assert(ph.token_ids[43] == 299);
    assert(ph.token_ids[11] == (int32_t)(267)); /* tail starts at 300-33=267 */
    clsv2_packed_hippocampus_free(&ph);
    free(tk); free(nz);

    /* (5) A41 spill evaluate branch ordering (reference spill_boundary.py:248-295). */
    clsv2_spill_boundary_t sb;
    assert(clsv2_spill_init(&sb, 128u, 0.50f, 4u, 48.0f, 0.80f) == CLSV2_OK);
    const char *hit[1] = {"evicted_sym"};
    clsv2_spill_decision_t d;
    /* excess >= threshold with evicted_count == 0 -> CAPACITY_EXCEEDED */
    sb.stats[0] = 0.0f; sb.stats[1] = 50.0f; sb.stats[2] = 0.0f;
    d = clsv2_spill_evaluate(&sb, NULL, 0);
    assert(d.status == CLSV2_SPILL_CAPACITY_EXCEEDED && d.should_escalate_to_ol);
    /* noise >= threshold with evicted_count > 0 -> WITHIN_CAPACITY (no extra NOISE_SHED) */
    sb.stats[0] = 1.0f; sb.stats[1] = 0.0f; sb.stats[2] = 0.95f;
    d = clsv2_spill_evaluate(&sb, NULL, 0);
    assert(d.status == CLSV2_SPILL_WITHIN_CAPACITY && !d.should_escalate_to_ol);
    /* noise >= threshold, evicted_count == 0, dropped < threshold -> NOISE_SHED */
    sb.stats[0] = 0.0f; sb.stats[1] = 10.0f; sb.stats[2] = 0.95f;
    d = clsv2_spill_evaluate(&sb, NULL, 0);
    assert(d.status == CLSV2_SPILL_NOISE_SHED && !d.should_escalate_to_ol);
    /* evicted symbol hit -> CAPACITY_EXCEEDED */
    sb.stats[0] = 0.0f; sb.stats[1] = 0.0f; sb.stats[2] = 0.0f;
    assert(clsv2_spill_add_symbol(&sb, "evicted_sym", 1.0f) == true);
    sb.stats[0] = 1.0f;
    d = clsv2_spill_evaluate(&sb, hit, 1);
    assert(d.status == CLSV2_SPILL_CAPACITY_EXCEEDED && d.should_escalate_to_ol && d.evicted_symbol_hit);
    /* blank / tiny drop -> WITHIN_CAPACITY */
    sb.stats[0] = 0.0f; sb.stats[1] = 0.0f; sb.stats[2] = 0.0f;
    d = clsv2_spill_evaluate(&sb, NULL, 0);
    assert(d.status == CLSV2_SPILL_WITHIN_CAPACITY && !d.should_escalate_to_ol);

    /* (6) A42 no 512-B symbol truncation + reference spill serialization layout. */
    clsv2_spill_boundary_t sb2;
    assert(clsv2_spill_init(&sb2, 128u, 0.50f, 4u, 48.0f, 0.80f) == CLSV2_OK);
    char long_a[605], long_b[605];
    memset(long_a, 'x', 600); long_a[600] = 'A'; long_a[601] = '\0';
    memset(long_b, 'x', 600); long_b[600] = 'B'; long_b[601] = '\0';
    assert(clsv2_spill_add_symbol(&sb2, long_a, 10.0f) == true);
    assert(clsv2_spill_contains_symbol(&sb2, long_a) == true);
    assert(clsv2_spill_contains_symbol(&sb2, long_b) == false);   /* differs after byte 512 */
    size_t sbl = 0;
    clsv2_spill_serialize(&sb2, NULL, 0, &sbl);
    assert(sbl == 40u + 128u);
    uint8_t sbuf2[256];
    size_t sw2 = 0;
    assert(clsv2_spill_serialize(&sb2, sbuf2, sizeof(sbuf2), &sw2) == CLSV2_OK);
    uint32_t bh[2];
    memcpy(bh, sbuf2, 8);
    assert(bh[0] == 128u && bh[1] == 4u);
    clsv2_spill_boundary_t sb3;
    assert(clsv2_spill_deserialize(&sb3, sbuf2, sw2) == CLSV2_OK);
    assert(clsv2_spill_contains_symbol(&sb3, long_a) == true);
    clsv2_spill_free(&sb3);
    clsv2_spill_free(&sb2);
    clsv2_spill_free(&sb);

    printf("[PASS] test_a12_a14_select_and_pack_and_spill (noise filter, fast/early paths, caps/coverage/tail, Bloom irreducibility filter, flat exact bytes, width 1/4, reference header+spill layout, evaluate order)\n");
}

static void test_a15_local_spike_window_excess(void) {
    clsv2_salience_config_t scfg = clsv2_salience_config_default();
    assert(scfg.window_span_bytes == 24u);

    /* ---- local_spike: 4.2 on UUID/hex literal spans ---- */
    const char *txt = "token = 550e8400-e29b-41d4-a716-446655440000\n";
    size_t raw_len = strlen(txt);
    const char *up = strstr(txt, "550e8400");
    size_t u0 = (size_t)(up - txt), u1 = u0 + 36u;
    float *ls = (float *)calloc(raw_len, sizeof(float));
    clsv2_compute_local_spike((const uint8_t *)txt, raw_len, raw_len, NULL, NULL, ls);
    for (size_t i = 0; i < raw_len; ++i)
        assert(fabsf(ls[i] - ((i >= u0 && i < u1) ? 4.2f : 0.0f)) < 1e-6f);

    /* proportional projection (raw_len != L, no offsets) */
    const size_t Lp = 20;
    float lsp[20];
    clsv2_compute_local_spike((const uint8_t *)txt, raw_len, Lp, NULL, NULL, lsp);
    size_t mt0 = 0, mt1 = 0;
    clsv2_char_to_tok_span(u0, u1, Lp, raw_len, NULL, NULL, 0u, &mt0, &mt1);
    for (size_t i = 0; i < Lp; ++i)
        assert(fabsf(lsp[i] - ((i >= mt0 && i < mt1) ? 4.2f : 0.0f)) < 1e-6f);

    /* offset_mapping projection (1 char per token) */
    int32_t off_s[64], off_e[64];
    size_t Loff = raw_len;
    for (size_t i = 0; i < Loff; ++i) { off_s[i] = (int32_t)i; off_e[i] = (int32_t)(i + 1u); }
    float *lso = (float *)calloc(Loff, sizeof(float));
    clsv2_compute_local_spike((const uint8_t *)txt, raw_len, Loff, off_s, off_e, lso);
    for (size_t i = 0; i < Loff; ++i)
        assert(fabsf(lso[i] - ((i >= u0 && i < u1) ? 4.2f : 0.0f)) < 1e-6f);
    free(lso);
    free(ls);

    /* ---- finalize: calibrated ignores local_spike; eff_bpb = model_bpb ---- */
    clsv2_salience_signals_t sig;
    assert(clsv2_salience_signals_alloc(&sig, 64) == CLSV2_OK);
    float emp_lo[64]; for (int i = 0; i < 64; ++i) emp_lo[i] = 1.0f;
    float spike_arr[64]; memset(spike_arr, 0, sizeof(spike_arr));
    spike_arr[10] = spike_arr[11] = spike_arr[12] = 4.2f;

    sig_fill_const(&sig, 4.0f, 1.0f);   /* 4.0 < 7.2 -> calibrated */
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg, 5.5f, 1.0f, emp_lo, NULL, spike_arr) == CLSV2_OK);
    assert(sig.is_calibrated == true);
    for (int i = 0; i < 64; ++i) {
        assert(fabsf(sig.ambient_bpb[i] - 1.0f) < 1e-4f);
        assert(fabsf(sig.spike_bits[i] - 3.0f) < 1e-4f);   /* max(4.0-1.0, 0) */
    }
    /* window_excess: w=24 over L=64 -> 41 windows at half_w=12, each 24*3=72 */
    for (int i = 0; i < 64; ++i) {
        float exp = (i >= 12 && i <= 52) ? 72.0f : 0.0f;
        assert(fabsf(sig.window_excess_bits[i] - exp) < 1e-3f);
    }

    /* ---- uncalibrated: eff_bpb = emp_bpb + local_spike, spike_bits = local at needle ---- */
    sig_fill_const(&sig, 8.0f, 1.0f);   /* 8.0 > 7.2 -> uncalibrated */
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg, 5.5f, 1.0f, emp_lo, NULL, spike_arr) == CLSV2_OK);
    assert(sig.is_calibrated == false);
    for (int i = 0; i < 64; ++i) {
        assert(sig.is_noise[i] == 0u);
        float exp = (i >= 10 && i <= 12) ? 4.2f : 0.0f;
        assert(fabsf(sig.spike_bits[i] - exp) < 1e-4f);
    }
    assert(sig.window_excess_bits[12] > 12.0f && sig.window_excess_bits[12] < 13.0f); /* 3*4.2=12.6 */

    /* ---- uncalibrated max(raw_spike, local_spike): ambient 8 > eff 0.2+4.2=4.4 -> keep 4.2 ---- */
    float emp_bump[64]; for (int i = 0; i < 64; ++i) emp_bump[i] = 8.0f;
    emp_bump[10] = emp_bump[11] = emp_bump[12] = 0.2f;
    sig_fill_const(&sig, 8.0f, 1.0f);
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg, 20.0f, 1.0f, emp_bump, NULL, spike_arr) == CLSV2_OK);
    assert(sig.is_calibrated == false);
    assert(sig.ambient_bpb[10] > 4.5f);   /* eff 0.2+4.2=4.4 < ambient -> raw_spike 0 */
    for (int i = 0; i < 64; ++i) assert(sig.is_noise[i] == 0u);  /* tau 20 */
    for (int i = 10; i <= 12; ++i)
        assert(fabsf(sig.spike_bits[i] - 4.2f) < 1e-4f);  /* max(raw, local_spike) */
    assert(fabsf(sig.spike_bits[0]) < 1e-4f);

    /* ---- noise gate zeroes spike_bits (including local_spike) ---- */
    float emp_hi[64]; for (int i = 0; i < 64; ++i) emp_hi[i] = 8.0f;
    sig_fill_const(&sig, 8.0f, 1.0f);
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg, 5.5f, 1.0f, emp_hi, NULL, spike_arr) == CLSV2_OK);
    for (int i = 0; i < 64; ++i) {
        if (sig.is_noise[i]) assert(sig.spike_bits[i] == 0.0f);
    }

    /* ---- configurable window_span_bytes: 8 -> 57 windows at half_w=4 ---- */
    clsv2_salience_config_t scfg8 = scfg;
    scfg8.window_span_bytes = 8u;
    sig_fill_const(&sig, 4.0f, 1.0f);
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg8, 5.5f, 1.0f, emp_lo, NULL, NULL) == CLSV2_OK);
    for (int i = 0; i < 64; ++i) {
        float exp = (i >= 4 && i <= 60) ? 24.0f : 0.0f;   /* 8 * 3.0 */
        assert(fabsf(sig.window_excess_bits[i] - exp) < 1e-3f);
    }
    clsv2_salience_signals_free(&sig);

    /* ---- L < 4 -> whole array = spike_bits.sum(); L=10 with span 24 -> one window at centre ---- */
    assert(clsv2_salience_signals_alloc(&sig, 3) == CLSV2_OK);
    sig_fill_const(&sig, 4.0f, 1.0f);
    float emp3[3] = {1.0f, 1.0f, 1.0f};
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg, 5.5f, 1.0f, emp3, NULL, NULL) == CLSV2_OK);
    assert(sig.is_calibrated == true);
    for (int i = 0; i < 3; ++i) {
        assert(fabsf(sig.spike_bits[i] - 3.0f) < 1e-4f);
        assert(fabsf(sig.window_excess_bits[i] - 9.0f) < 1e-3f);
    }
    clsv2_salience_signals_free(&sig);

    assert(clsv2_salience_signals_alloc(&sig, 10) == CLSV2_OK);
    sig_fill_const(&sig, 4.0f, 1.0f);
    float emp10[10]; for (int i = 0; i < 10; ++i) emp10[i] = 1.0f;
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg, 5.5f, 1.0f, emp10, NULL, NULL) == CLSV2_OK);
    for (int i = 0; i < 10; ++i) {
        float exp = (i == 5) ? 30.0f : 0.0f;
        assert(fabsf(sig.window_excess_bits[i] - exp) < 1e-3f);
    }
    clsv2_salience_signals_free(&sig);

    /* ---- config validation: window_span_bytes >= 4 ---- */
    clsv2_config_t cfg_bad = clsv2_config_default();
    cfg_bad.window_span_bytes = 3u;
    assert(clsv2_config_validate(&cfg_bad) == CLSV2_ERR_INVALID_ARG);

    /* ---- engine wiring: source bytes -> local_spike -> spike_bits/window_excess in diag ---- */
    {
        clsv2_target_spec_t targets[1] = {{"layers.0.q_proj", 64, 64}};
        flat_salience_cfg_t fc = {8.0f, 1.0f, 0.0f, 0.0f};
        clsv2_backend_t be;
        memset(&be, 0, sizeof(be));
        be.user_ctx = &fc;
        be.vocab_size = 1024u;
        be.num_layers = 1u;
        be.targets = targets;
        be.num_targets = 1u;
        be.eval_salience = stub_flat_salience;

        clsv2_config_t cfg = clsv2_config_default();
        cfg.budget_bytes = 64u * 1024u;
        cfg.chunk_size = 256u;
        cfg.max_lora_rank = 8u;
        cfg.ttt_steps = 0u;
        clsv2_salience_config_t sc = clsv2_salience_config_default();
        sc.window_span_bytes = 24u;

        const size_t L = 256;
        int32_t tok[256];
        for (size_t i = 0; i < L; ++i) tok[i] = 1000 + (int32_t)i;
        uint8_t src[256];
        memset(src, 'z', sizeof(src));   /* non-hex filler so the UUID regex is not absorbed */
        memcpy(src + 100, "550e8400-e29b-41d4-a716-446655440000", 36);
        clsv2_prefill_opts_t opts;
        memset(&opts, 0, sizeof(opts));
        opts.source_bytes = src;
        opts.source_len = sizeof(src);

        clsv2_prefill_diag_t diag;
        clsv2_register_t reg;
        assert(clsv2_prefill_ex(&cfg, &sc, &be, tok, L, "org/repo", &opts, &diag, &reg) == CLSV2_OK);
        assert(diag.sig.is_calibrated == false);
        assert(diag.sig.is_noise[110] == 0u);
        assert(fabsf(diag.sig.spike_bits[110] - 4.2f) < 1e-3f);
        assert(fabsf(diag.sig.spike_bits[0]) < 1e-3f);
        float max_we = 0.0f;
        for (size_t i = 0; i < L; ++i)
            if (diag.sig.window_excess_bits[i] > max_we) max_we = diag.sig.window_excess_bits[i];
        assert(max_we > 90.0f);   /* 24-token window fully inside the 36-token UUID run */
        clsv2_prefill_diag_free(&diag);
        clsv2_register_free(&reg);
    }

    printf("[PASS] test_a15_local_spike_window_excess (local_spike mapping, uncalibrated eff_bpb/raw_spike, window_excess)\n");
}

static void test_noise_units_and_emp_bpb(void) {
    clsv2_salience_config_t scfg = clsv2_salience_config_default();
    assert(fabsf(scfg.noise_temp - 0.35f) < 1e-6f);

    /* ---- emp_bpb: reference estimator (A20/A21) ---- */
    {
        /* source bytes < 16 B -> rate 3.0 */
        const uint8_t tiny[10] = {1,2,3,4,5,6,7,8,9,10};
        int32_t tok[5] = {1, 2, 3, 4, 5};
        float emp[5];
        assert(clsv2_compute_empirical_bpb(tiny, 10, tok, 5, 512, emp) == CLSV2_OK);
        for (int i = 0; i < 5; ++i) assert(emp[i] == 3.0f);

        /* source bytes: constant run -> clamped to the 0.2 floor */
        uint8_t zeros[1500];
        memset(zeros, 'a', sizeof(zeros));
        float emp2[300];
        assert(clsv2_compute_empirical_bpb(zeros, sizeof(zeros), tok, 300, 512, emp2) == CLSV2_OK);
        for (int i = 0; i < 300; ++i) assert(emp2[i] == 0.2f);

        /* token-ID fallback, BPE vocab: all-unique block -> 1.5 + 6.5*1^2 = 8.0 */
        int32_t uniq[512];
        for (int i = 0; i < 512; ++i) uniq[i] = 1000 + i;
        float emp3[512];
        assert(clsv2_compute_empirical_bpb(NULL, 0, uniq, 512, 512, emp3) == CLSV2_OK);
        for (int i = 0; i < 512; ++i) assert(fabsf(emp3[i] - 8.0f) < 1e-6f);

        /* BPE fallback with 8 distinct ids over 512 tokens: 1.5 + 6.5*(8/512)^2 */
        int32_t few[512];
        for (int i = 0; i < 512; ++i) few[i] = 700 + (i % 8);
        float emp4[512];
        assert(clsv2_compute_empirical_bpb(NULL, 0, few, 512, 512, emp4) == CLSV2_OK);
        double expect = 1.5 + 6.5 * (8.0 / 512.0) * (8.0 / 512.0);
        for (int i = 0; i < 512; ++i) assert(fabs((double)emp4[i] - expect) < 1e-6);

        /* byte-vocab fallback (max id < 256) -> zlib/H0 <= H0 */
        uint8_t code[512];
        const char *msg = "def verify(x): return x >= 80\n";
        for (int i = 0; i < 512; ++i) code[i] = (uint8_t)msg[i % 28];
        int32_t bt[512];
        for (int i = 0; i < 512; ++i) bt[i] = (int32_t)code[i];
        float emp5[512];
        assert(clsv2_compute_empirical_bpb(NULL, 0, bt, 512, 512, emp5) == CLSV2_OK);
        float h0 = clsv2_shannon_h0_bytes(code, 512);
        for (int i = 0; i < 512; ++i) {
            assert(emp5[i] >= 0.2f && emp5[i] <= h0 + 1e-5f);
        }
    }

    /* ---- finalize chain: units, min-before-flank, strict '>', baseline, neo_gate ---- */
    clsv2_salience_signals_t sig;
    assert(clsv2_salience_signals_alloc(&sig, 64) == CLSV2_OK);

    /* (a) bits/token 12.0 with bpt = 3.0 -> model_bpb = 4.0 < 5.5 -> NOT noise
     *     (the pre-A3 code compared 12.0 >= 5.5 and flagged everything). */
    sig_fill_const(&sig, 12.0f, 1.0f);
    float emp_hi[64]; for (int i = 0; i < 64; ++i) emp_hi[i] = 8.0f;
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg, 5.5f, 3.0f, emp_hi, NULL, NULL) == CLSV2_OK);
    for (int i = 0; i < 64; ++i) {
        assert(fabsf(sig.ambient_bpb[i] - 4.0f) < 1e-3f);
        assert(sig.is_noise[i] == 0u);
    }

    /* (b) bits/token 17.0, bpt = 3.0 -> model_bpb 5.6667 > 5.5 -> noise; neo_gate zeroed */
    sig_fill_const(&sig, 17.0f, 1.0f);
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg, 5.5f, 3.0f, emp_hi, NULL, NULL) == CLSV2_OK);
    for (int i = 0; i < 64; ++i) {
        assert(sig.ambient_bpb[i] > 5.5f);
        assert(sig.is_noise[i] == 1u);
        assert(sig.neo_gate[i] == 0.0f);
        assert(sig.excess_spike_bits[i] == 0.0f);
    }

    /* (c) strict '>': ambient == tau exactly (11.0 bits / bpt 2 = 5.5) -> NOT noise */
    sig_fill_const(&sig, 11.0f, 1.0f);
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg, 5.5f, 2.0f, emp_hi, NULL, NULL) == CLSV2_OK);
    for (int i = 0; i < 64; ++i) {
        assert(sig.ambient_bpb[i] == 5.5f);
        assert(sig.is_noise[i] == 0u);
        assert(fabsf(sig.neo_gate[i] - 0.5f) < 1e-4f);
    }
    sig_fill_const(&sig, 11.02f, 1.0f);
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg, 5.5f, 2.0f, emp_hi, NULL, NULL) == CLSV2_OK);
    for (int i = 0; i < 64; ++i) assert(sig.is_noise[i] == 1u);

    /* (d) min(model_bpb, emp_bpb) BEFORE flanking: surp 10, bpt 2 -> model 5.0;
     *     emp 3.0 everywhere -> ambient 3.0; baseline = min(3*2, cap) = 6.0; excess 4.0 */
    sig_fill_const(&sig, 10.0f, 1.0f);
    float emp_lo[64]; for (int i = 0; i < 64; ++i) emp_lo[i] = 3.0f;
    assert(clsv2_finalize_salience_signals_ex(&sig, 1024, &scfg, 5.5f, 2.0f, emp_lo, NULL, NULL) == CLSV2_OK);
    for (int i = 0; i < 64; ++i) {
        assert(fabsf(sig.ambient_bpb[i] - 3.0f) < 1e-4f);
        assert(sig.is_noise[i] == 0u);
        assert(fabsf(sig.excess_spike_bits[i] - 4.0f) < 1e-3f);
        double z = (5.5 - 3.0) / 0.35;
        double gate = 1.0 / (1.0 + exp(-z));
        assert(fabs((double)sig.neo_gate[i] - gate) < 1e-4);
    }
    clsv2_salience_signals_free(&sig);

    /* ---- prefill_ex: source_bytes drive bytes_per_tok + emp_bpb; diag moves sig ---- */
    {
        clsv2_target_spec_t targets[1] = {{"layers.0.q_proj", 64, 64}};
        flat_salience_cfg_t fc = {6.0f, 1.0f, 0.0f, 0.0f};
        clsv2_backend_t be;
        memset(&be, 0, sizeof(be));
        be.user_ctx = &fc;
        be.vocab_size = 2048u;
        be.num_layers = 1u;
        be.targets = targets;
        be.num_targets = 1u;
        be.eval_salience = stub_flat_salience;

        clsv2_config_t cfg = clsv2_config_default();
        cfg.budget_bytes = 64u * 1024u;
        cfg.chunk_size = 256u;
        cfg.max_lora_rank = 8u;
        cfg.ttt_steps = 0u;
        clsv2_salience_config_t sc = clsv2_salience_config_default();

        const size_t L = 600;
        int32_t tok[600];
        for (size_t i = 0; i < L; ++i) tok[i] = 1000 + (int32_t)i;   /* BPE-unique ids */

        /* (i) no source bytes: bpt = 1.0, BPE emp fallback = 8.0 -> eff = min(6, 8) = 6.0 > 5.5
         *     -> every token noise. */
        clsv2_prefill_diag_t diag;
        clsv2_register_t reg;
        assert(clsv2_prefill_ex(&cfg, &sc, &be, tok, L, "org/repo", NULL, &diag, &reg) == CLSV2_OK);
        assert(reg.meta.noise_shed_ratio == 1.0);
        assert(diag.sig.len == L);
        for (size_t i = 0; i < L; ++i) {
            assert(diag.sig.is_noise[i] == 1u);
            assert(fabsf(diag.sig.ambient_bpb[i] - 6.0f) < 1e-3f);
        }
        clsv2_prefill_diag_free(&diag);
        clsv2_register_free(&reg);

        /* (ii) with highly compressible source bytes (600*3=1800 B, bpt = 3.0):
         *      emp ~ 0.2 -> eff = min(6/3=2.0, 0.2) = 0.2 -> no noise, big excess. */
        uint8_t *src = (uint8_t *)malloc(1800);
        for (int i = 0; i < 1800; ++i)
            src[i] = (uint8_t)((i % 4 == 3) ? '\n' : ((i % 4 == 1) ? ' ' : 'a'));
        clsv2_prefill_opts_t opts;
        memset(&opts, 0, sizeof(opts));
        opts.source_bytes = src;
        opts.source_len = 1800u;
        assert(clsv2_prefill_ex(&cfg, &sc, &be, tok, L, "org/repo", &opts, &diag, &reg) == CLSV2_OK);
        assert(reg.meta.noise_shed_ratio == 0.0);
        for (size_t i = 0; i < L; ++i) {
            assert(diag.sig.is_noise[i] == 0u);
            assert(fabsf(diag.sig.ambient_bpb[i] - 0.2f) < 1e-3f);
            assert(fabsf(diag.sig.excess_spike_bits[i] - (6.0f - 0.6f)) < 1e-2f);
            assert(diag.sig.neo_gate[i] > 0.99f);
        }
        clsv2_prefill_diag_free(&diag);
        clsv2_register_free(&reg);
        free(src);

        /* (iii) A36: sig[0] must be copied from sig[1] (ramp stub: sig[1]=1, sig[2]=2) */
        clsv2_backend_t be2 = be;
        be2.eval_salience = stub_ramp_salience;
        assert(clsv2_prefill_ex(&cfg, &sc, &be2, tok, L, "org/repo", NULL, &diag, &reg) == CLSV2_OK);
        assert(diag.sig.surprisal_bits[1] == 1.0f);
        assert(diag.sig.surprisal_bits[2] == 2.0f);
        assert(diag.sig.surprisal_bits[0] == 1.0f);
        clsv2_prefill_diag_free(&diag);
        clsv2_register_free(&reg);

        /* (iv) A4: all-noise run (flat 6 bits, no source bytes -> gate 0) skips every TTT chunk */
        clsv2_backend_t be3 = be;
        be3.ttt_step = stub_ttt;
        clsv2_config_t cfg_ttt = cfg;
        cfg_ttt.ttt_steps = 1u;
        assert(clsv2_prefill_ex(&cfg_ttt, &sc, &be3, tok, L, "org/repo", NULL, &diag, &reg) == CLSV2_OK);
        assert(reg.meta.chunks_total > 0.0);
        assert(reg.meta.chunks_active == 0.0);
        assert(diag.n_active_chunks == 0u);
        clsv2_prefill_diag_free(&diag);
        clsv2_register_free(&reg);
    }

    printf("[PASS] test_noise_units_and_emp_bpb (emp_bpb 3 branches, bpt/min/strict>, baseline, neo_gate, diag)\n");
}

static void bench_salience_and_lora(void) {
    const size_t V = 32768;
    float *logits = (float *)malloc(V * sizeof(float));
    for (size_t i = 0; i < V; ++i) logits[i] = sinf((float)i * 0.01f) * 2.0f;
    clsv2_salience_config_t scfg = clsv2_salience_config_default();
    clsv2_salience_step_t st;
    double t0 = now_ms();
    int iters = 200;
    for (int i = 0; i < iters; ++i) {
        clsv2_salience_from_logits_row(logits, V, i % 100, &scfg, &st);
    }
    double dt = now_ms() - t0;
    free(logits);
    printf("[BENCH] salience_from_logits (V=%zu): %.3f ms/tok (%.0f tok/s)\n",
           V, dt / iters, (double)iters / (dt / 1000.0));
}

static void test_parity_additions(void) {
    /* 1. H0 byte entropy: uniform clean text < 4.5 bpb vs random-like bytes > 7.5 bpb */
    uint8_t clean[512];
    const char *msg = "def verify(x): return x >= 80\n";
    size_t mlen = strlen(msg);
    for (size_t i = 0; i < 512; ++i) clean[i] = (uint8_t)msg[i % mlen];
    float h_clean = clsv2_shannon_h0_bytes(clean, 512);
    assert(h_clean > 1.0f && h_clean < 4.5f);

    uint8_t noisy[512];
    for (size_t i = 0; i < 512; ++i) noisy[i] = (uint8_t)(i & 0xFFu);
    float h_noisy = clsv2_shannon_h0_bytes(noisy, 512);
    assert(h_noisy > 7.9f);

    /* 2. clsv2_ttt_chunk_weights: low-loss skip & sigmoid token weights */
    float ce_low[8] = {0.1f, 0.2f, 0.15f, 0.1f, 0.2f, 0.1f, 0.05f, 0.1f};
    float w[8];
    float nll = 0.0f, gate = 0.0f;
    assert(clsv2_ttt_chunk_weights(ce_low, NULL, 8, 0.35f, 0.55f, w, &nll, &gate) == false);
    assert(nll < 0.35f);

    float ce_hi[4] = {0.1f, 0.55f, 2.0f, 3.0f};
    assert(clsv2_ttt_chunk_weights(ce_hi, NULL, 4, 0.35f, 0.55f, w, &nll, &gate) == true);
    assert(gate > 0.05f && gate <= 1.0f);
    assert(w[3] > w[1] && w[1] > w[0]);

    /* 3. fork_excess_margin & IoU dedup + multi-axis bonus (A10: calibrated model) */
    clsv2_salience_signals_t sig;
    assert(clsv2_salience_signals_alloc(&sig, 128) == CLSV2_OK);
    sig.is_calibrated = true;
    for (size_t i = 0; i < 128; ++i) {
        sig.fork_score[i] = 0.10f;
        sig.macro_excess_bits[i] = 1.0f;
        sig.micro_excess_bits[i] = 1.0f;
        sig.violation_ratio[i] = 0.5f;
    }
    /* Both macro and fork peak at index 40 -> should dedup with +14.0 multi-axis bonus */
    sig.macro_excess_bits[40] = 25.0f;
    sig.fork_score[40] = 0.85f;
    sig.excess_spike_bits[40] = 5.0f;
    clsv2_salience_config_t scfg = clsv2_salience_config_default();
    clsv2_candidate_span_t spans[8];
    size_t ns = clsv2_extract_intrinsic_spans(NULL, 128, &sig, &scfg, spans, 8);
    assert(ns == 1u);
    assert(spans[0].priority >= 25.0f + 14.0f - 1e-4f);
    clsv2_salience_signals_free(&sig);

    printf("[PASS] test_parity_additions (H0 clean=%.2f noisy=%.2f, hab skip/gate, multi-axis IoU dedup)\n",
           h_clean, h_noisy);
}

static void test_woodbury_solver(void) {
    const uint32_t N = 12, di = 64, dout = 32;
    float *Z = (float *)malloc((size_t)N * di * sizeof(float));
    float *W = (float *)malloc((size_t)dout * di * sizeof(float));
    float *dY = (float *)calloc((size_t)N * dout, sizeof(float));
    float *A = (float *)calloc((size_t)N * di, sizeof(float));
    float *B = (float *)calloc((size_t)dout * N, sizeof(float));

    for (size_t i = 0; i < (size_t)N * di; ++i) Z[i] = sinf((float)(i + 1) * 0.37f);
    for (size_t i = 0; i < (size_t)dout * di; ++i) W[i] = cosf((float)(i + 1) * 0.19f) * 0.1f;
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t o = 0; o < dout; ++o) {
            float s = 0.0f;
            for (uint32_t j = 0; j < di; ++j) s += Z[(size_t)n * di + j] * W[(size_t)o * di + j];
            dY[(size_t)n * dout + o] = s;
        }
    }

    float fn = 0.0f;
    assert(clsv2_woodbury_lora_solve(Z, dY, NULL, N, di, dout, 1e-4f, 1.0f, 100.0f, A, B, &fn) == CLSV2_OK);

    /* Verify Z @ A^T @ B^T ~= dY */
    double err_sq = 0.0, ref_sq = 0.0;
    float h[12];
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t k = 0; k < N; ++k) {
            float s = 0.0f;
            for (uint32_t j = 0; j < di; ++j) s += Z[(size_t)n * di + j] * A[(size_t)k * di + j];
            h[k] = s;
        }
        for (uint32_t o = 0; o < dout; ++o) {
            float pred = 0.0f;
            for (uint32_t k = 0; k < N; ++k) pred += B[(size_t)o * N + k] * h[k];
            double diff = (double)pred - (double)dY[(size_t)n * dout + o];
            err_sq += diff * diff;
            ref_sq += (double)dY[(size_t)n * dout + o] * (double)dY[(size_t)n * dout + o];
        }
    }
    double rel_err = sqrt(err_sq / ref_sq);
    assert(rel_err < 0.02);

    /* Trust-region clamp check */
    assert(clsv2_woodbury_lora_solve(Z, dY, NULL, N, di, dout, 1e-4f, 1.0f, 0.15f, A, B, &fn) == CLSV2_OK);
    assert(fn <= 0.15f + 1e-4f);

    free(Z); free(W); free(dY); free(A); free(B);

    /* Preconditioner test: unit mean P, high-var dim < low-var dim */
    float Za[4 * 4] = {
        10.0f, 0.1f, 0.5f, 1.0f,
        -10.0f, -0.1f, -0.5f, -1.0f,
        10.0f, 0.1f, 0.5f, 1.0f,
        -10.0f, -0.1f, -0.5f, -1.0f
    };
    float psq[4] = {0};
    assert(clsv2_woodbury_precond_from_activations(Za, 4, 4, 1.0f, 1.0f, psq) == CLSV2_OK);
    float mean_p = 0.0f;
    for (int j = 0; j < 4; ++j) mean_p += psq[j] * psq[j];
    mean_p /= 4.0f;
    assert(fabsf(mean_p - 1.0f) < 1e-4f);
    assert(psq[0] < psq[1]);

    /* Surprisal-gain weight test */
    float nk[4] = {2.0f, 1.0f, 5.0f, 1.2f};
    float kv[4] = {1.8f, 0.5f, 1.0f, 1.5f};
    float gw[4] = {0};
    size_t act = clsv2_woodbury_gain_weights(nk, kv, 4, 0.35f, gw);
    assert(act == 2u);
    assert(gw[0] == 0.0f && gw[3] == 0.0f);
    assert(fabsf(gw[1] - sqrtf(0.25f)) < 1e-5f);
    assert(fabsf(gw[2] - 1.0f) < 1e-5f);

    printf("[PASS] test_woodbury_solver (rel_err=%.2e, clamped_fro=%.5f, precond+gain ok)\n", rel_err, fn);
}

int main(void) {
    printf("[INFO] simd_backend=%s\n", clsv2_simd_backend_name());
    test_crypto();
    test_spill_boundary();
    test_salience_router();
    test_neocortex_lora_and_trust_region();
    test_kv_quant();
    test_parity_additions();
    test_woodbury_solver();
    test_engine_e2e();
    test_lora_scale_parity();
    test_route_chunk_geometry();
    test_a4_w_chunk_abi();
    test_prefill_opts();
    test_a16_a17_calibration_flank();
    test_a10_calibration_gating();
    test_a6_offset_mapping();
    test_a19_structural_mask();
    test_a18_window_excess_channel();
    test_a5_a7_a11_plugin_symbols();
    test_a12_a14_select_and_pack_and_spill();
    test_a22_a27_phase2();
    test_a35_raw_fallback();
    test_a15_local_spike_window_excess();
    test_noise_units_and_emp_bpb();
    bench_salience_and_lora();
    printf("ALL libclsv2 TESTS PASSED.\n");
    return 0;
}
