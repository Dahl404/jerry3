/* The only Jerry-3 translation unit that includes llama.h / ggml-backend.h / j3_hooks.h.
 * Boundary per D2: everything model-specific stays in the vendored fork; Jerry-3
 * talks to it through the public llama.h / ggml-backend.h API (and the J3 C hook
 * API in j3_hooks.h) only, and reads model facts (routed-expert geometry) from the GGUF. */

#define _POSIX_C_SOURCE 200809L

#include "llm_jerry.h"
#include "cls_bridge.h"
#include "emotion.h"
#include "homeostat.h"
#include "memory.h"
#include "util.h"

#include "llama.h"
#include "ggml-backend.h"
#include "j3_hooks.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static struct llama_sampler * jerry_sampler_chain(void);

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1e3 + (double) ts.tv_nsec / 1e6;
}

static void setenv_default(const char * name, const char * value) {
    if (!getenv(name)) {
        setenv(name, value, 1);
    }
}

int jerry_llm_list_devices(void) {
    llama_backend_init();

    const size_t n_dev = ggml_backend_dev_count();
    printf("devices=%zu\n", n_dev);
    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        printf("%zu %s (%s) type=%d\n", i,
               ggml_backend_dev_name(dev),
               ggml_backend_dev_description(dev),
               (int) ggml_backend_dev_type(dev));
    }
    ggml_backend_dev_t htp0 = ggml_backend_dev_by_name("HTP0");
    printf("HTP0=%s\n", htp0 ? "found" : "missing");

    llama_backend_free();
    return htp0 ? 0 : 2;
}

/* ---- W9/G4 J3 steering + capture ---------------------------------------- */

/* Tokenize prompt (add_special + parse_special); returns >0 and a malloc'd array
 * in *out_toks, 0 for an empty prompt, <0 on failure (-1 = OOM). */
static int tokenize_alloc(const struct llama_vocab * vocab, const char * prompt,
                          bool add_special, llama_token ** out_toks) {
    *out_toks = NULL;
    int32_t cap = 256;
    llama_token * toks = (llama_token *) malloc((size_t) cap * sizeof(*toks));
    if (!toks) {
        return -1;
    }
    int32_t n = llama_tokenize(vocab, prompt, (int32_t) strlen(prompt), toks, cap,
                               add_special, true);
    if (n < 0) {
        cap = -n;
        llama_token * bigger = (llama_token *) realloc(toks, (size_t) cap * sizeof(*toks));
        if (!bigger) {
            free(toks);
            return -1;
        }
        toks = bigger;
        n = llama_tokenize(vocab, prompt, (int32_t) strlen(prompt), toks, cap,
                           add_special, true);
    }
    if (n <= 0) {
        free(toks);
        return n;
    }
    *out_toks = toks;
    return n;
}

static const char * j3_status_name(int rc) {
    switch (rc) {
        case J3_OK:              return "ok";
        case J3_ERR_INVALID:     return "invalid";
        case J3_ERR_UNSUPPORTED: return "unsupported";
        case J3_ERR_SHAPE:       return "shape";
        case J3_ERR_NOMEM:       return "nomem";
        default:                 return "unknown";
    }
}

static const char * steer_mode_name(enum j3_steer_mode mode) {
    switch (mode) {
        case J3_STEER_ADD:    return "add";
        case J3_STEER_SUB:    return "sub";
        case J3_STEER_ABLATE: return "ablate";
        default:              return "?";
    }
}

static int read_u32(FILE * f, uint32_t * out) {
    return fread(out, sizeof(uint32_t), 1, f) == 1 ? 0 : -1;
}

static int vector_shape_ok(uint32_t nl, uint32_t ne) {
    if (nl == 0 || ne == 0 || nl > 4096 || ne > 65536) {
        return 0;
    }
    return (uint64_t) nl * (uint64_t) ne <= (uint64_t) 64 * 1024 * 1024;
}

/* Load a direction matrix (n_layers x n_embd floats, row-major) from:
 *   JR3VEC1 : magic "JR3VEC1\0", u32 n_layers, u32 n_embd, f32 data[n_layers*n_embd]
 *   JR3CAP1 : capture file; header u32 n_layer, u32 n_embd, u32 n_cap, u32 layers[n_cap],
 *             f32 means[n_cap][n_embd]; expanded to a full n_layer x n_embd matrix
 *             (rows not in the capture layer list stay zero)
 *   QMAPVEC1: legacy state-vector file (W3 §5): magic "QMAPVEC1", u32 n_layers, u32 n_embd,
 *             two leading f32 matrices skipped, third f32 matrix = directions.
 *   JR3ROL1 : direction file (W5 §3.2): magic "JR3ROL1\0", u32 n_stored, u32 n_embd,
 *             u32 first_layer, u32 flags (bit0 = rows are unit-RMS), f32
 *             diff[n_stored][n_embd]; expanded to a full n_layer x n_embd matrix
 *             (rows outside [first_layer, first_layer+n_stored-1] stay zero).
 * model_n_layer is the loaded model's layer count (used to size the JR3ROL1 matrix).
 * out_lo/out_hi receive the file's stored layer band when the format carries one
 * (JR3ROL1), else -1. Returns NULL on error (message printed). */
static float * load_steer_vectors(const char * path, int32_t model_n_layer,
                                  int32_t * out_nl, int32_t * out_ne,
                                  int32_t * out_lo, int32_t * out_hi) {
    *out_lo = -1;
    *out_hi = -1;
    FILE * f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "jerry3: cannot open steer vector file %s: %s\n", path, strerror(errno));
        return NULL;
    }
    char magic[8];
    if (fread(magic, 1, 8, f) != 8) {
        fprintf(stderr, "jerry3: %s: truncated header\n", path);
        fclose(f);
        return NULL;
    }

    uint32_t nl = 0, ne = 0;
    float * data = NULL;
    uint32_t * layers = NULL;
    uint32_t n_cap = 0;

    if (memcmp(magic, "JR3VEC1", 7) == 0 && magic[7] == '\0') {
        if (read_u32(f, &nl) != 0 || read_u32(f, &ne) != 0 || !vector_shape_ok(nl, ne)) {
            fprintf(stderr, "jerry3: %s: bad JR3VEC1 header\n", path);
            fclose(f);
            return NULL;
        }
        const size_t n = (size_t) nl * (size_t) ne;
        data = (float *) malloc(n * sizeof(float));
        if (!data || fread(data, sizeof(float), n, f) != n) {
            fprintf(stderr, "jerry3: %s: truncated JR3VEC1 data\n", path);
            free(data);
            fclose(f);
            return NULL;
        }
    } else if (memcmp(magic, "JR3CAP1", 7) == 0 && magic[7] == '\0') {
        uint32_t n_layer = 0;
        if (read_u32(f, &n_layer) != 0 || read_u32(f, &ne) != 0 || read_u32(f, &n_cap) != 0 ||
            !vector_shape_ok(n_layer, ne) || n_cap == 0 || n_cap > n_layer) {
            fprintf(stderr, "jerry3: %s: bad JR3CAP1 header\n", path);
            fclose(f);
            return NULL;
        }
        nl = n_layer;
        const size_t total = (size_t) nl * (size_t) ne;
        data = (float *) calloc(total, sizeof(float));
        layers = (uint32_t *) malloc((size_t) n_cap * sizeof(uint32_t));
        if (!data || !layers) {
            fprintf(stderr, "jerry3: out of memory loading %s\n", path);
            free(data);
            free(layers);
            fclose(f);
            return NULL;
        }
        int bad = 0;
        for (uint32_t k = 0; k < n_cap; ++k) {
            if (read_u32(f, &layers[k]) != 0 || layers[k] >= nl) {
                fprintf(stderr, "jerry3: %s: bad capture layer list\n", path);
                bad = 1;
                break;
            }
        }
        for (uint32_t k = 0; !bad && k < n_cap; ++k) {
            float * dst = data + (size_t) layers[k] * (size_t) ne;
            if (fread(dst, sizeof(float), ne, f) != ne) {
                fprintf(stderr, "jerry3: %s: truncated JR3CAP1 data\n", path);
                bad = 1;
            }
        }
        free(layers);
        if (bad) {
            free(data);
            fclose(f);
            return NULL;
        }
    } else if (memcmp(magic, "QMAPVEC1", 8) == 0) {
        if (read_u32(f, &nl) != 0 || read_u32(f, &ne) != 0 || !vector_shape_ok(nl, ne)) {
            fprintf(stderr, "jerry3: %s: bad QMAPVEC1 header (shape mismatch)\n", path);
            fclose(f);
            return NULL;
        }
        const size_t n = (size_t) nl * (size_t) ne;
        if (fseek(f, (long) (2 * n * sizeof(float)), SEEK_CUR) != 0) {
            fprintf(stderr, "jerry3: %s: truncated QMAPVEC1 data\n", path);
            fclose(f);
            return NULL;
        }
        data = (float *) malloc(n * sizeof(float));
        if (!data || fread(data, sizeof(float), n, f) != n) {
            fprintf(stderr, "jerry3: %s: truncated QMAPVEC1 diff\n", path);
            free(data);
            fclose(f);
            return NULL;
        }
    } else if (memcmp(magic, "JR3ROL1", 7) == 0 && magic[7] == '\0') {
        uint32_t n_stored = 0, first_layer = 0, flags = 0;
        if (read_u32(f, &n_stored) != 0 || read_u32(f, &ne) != 0 ||
            read_u32(f, &first_layer) != 0 || read_u32(f, &flags) != 0 ||
            !vector_shape_ok(n_stored, ne) || (flags & ~1u) != 0 ||
            first_layer > 4096 || n_stored > (uint32_t) 4096 - first_layer) {
            fprintf(stderr, "jerry3: %s: bad JR3ROL1 header\n", path);
            fclose(f);
            return NULL;
        }
        const uint32_t last_layer = first_layer + n_stored - 1;
        nl = (model_n_layer > 0 && (uint32_t) model_n_layer > last_layer)
            ? (uint32_t) model_n_layer : last_layer + 1;
        if (!vector_shape_ok(nl, ne)) {
            fprintf(stderr, "jerry3: %s: bad JR3ROL1 shape (n_stored=%u n_embd=%u)\n",
                    path, (unsigned) n_stored, (unsigned) ne);
            fclose(f);
            return NULL;
        }
        data = (float *) calloc((size_t) nl * (size_t) ne, sizeof(float));
        if (!data ||
            fread(data + (size_t) first_layer * (size_t) ne, sizeof(float),
                  (size_t) n_stored * (size_t) ne, f) != (size_t) n_stored * (size_t) ne) {
            fprintf(stderr, "jerry3: %s: truncated JR3ROL1 data\n", path);
            free(data);
            fclose(f);
            return NULL;
        }
        *out_lo = (int32_t) first_layer;
        *out_hi = (int32_t) last_layer;
    } else {
        fprintf(stderr, "jerry3: %s: unrecognized vector file magic\n", path);
        fclose(f);
        return NULL;
    }

    fclose(f);
    *out_nl = (int32_t) nl;
    *out_ne = (int32_t) ne;
    return data;
}

/* Install J3 steering for opts->steer_vec_path (no-op when not set). */
static int apply_steering(struct llama_context * ctx, const struct jerry_llm_options * opts) {
    if (!opts->steer_vec_path || !*opts->steer_vec_path) {
        return 0;
    }
    const int32_t n_layer = j3_hooks_n_layer(ctx);
    const int32_t n_embd  = j3_hooks_n_embd(ctx);
    if (n_layer <= 0 || n_embd <= 0) {
        fprintf(stderr, "jerry3: J3 hooks unavailable in this context\n");
        return 1;
    }

    int32_t nl = 0, ne = 0, hint_lo = -1, hint_hi = -1;
    float * vec = load_steer_vectors(opts->steer_vec_path, n_layer, &nl, &ne,
                                     &hint_lo, &hint_hi);
    if (!vec) {
        return 1;
    }
    if (ne != n_embd) {
        fprintf(stderr, "jerry3: steer vector n_embd=%d does not match model n_embd=%d: %s\n",
                (int) ne, (int) n_embd, opts->steer_vec_path);
        free(vec);
        return 1;
    }

    int32_t lo = opts->steer_layers_lo < 0 ? (hint_lo >= 0 ? hint_lo : 1) : opts->steer_layers_lo;
    int32_t hi = opts->steer_layers_hi < 0 ? (hint_hi >= 0 ? hint_hi : n_layer - 1)
                                           : opts->steer_layers_hi;
    if (lo > hi || hi >= n_layer) {
        fprintf(stderr, "jerry3: invalid steer layer band %d:%d (model n_layer=%d)\n",
                (int) lo, (int) hi, (int) n_layer);
        free(vec);
        return 1;
    }

    const enum j3_steer_mode mode = (enum j3_steer_mode) opts->steer_mode;
    const int rc = j3_steer_set(ctx, lo, hi, vec, nl, ne, opts->steer_amp, mode);
    free(vec);
    if (rc != J3_OK) {
        fprintf(stderr,
                "jerry3: j3_steer_set failed rc=%d (%s) band=%d:%d amp=%.4f mode=%s vec_layers=%d\n",
                rc, j3_status_name(rc), (int) lo, (int) hi, (double) opts->steer_amp,
                steer_mode_name(mode), (int) nl);
        return 1;
    }
    fprintf(stderr,
            "jerry3: J3 steer: file=%s band=%d:%d amp=%.4f mode=%s vec_layers=%d n_embd=%d\n",
            opts->steer_vec_path, (int) lo, (int) hi, (double) opts->steer_amp,
            steer_mode_name(mode), (int) nl, (int) ne);
    return 0;
}

/* Decode \\n, \\t and \\\\ escapes in a prompt-file line, in place; plain text with
 * no backslash is unchanged. Lets a multi-line prompt (e.g. a rendered chat
 * prompt) live on one line of a --capture-prompts file. */
static void decode_prompt_escapes(char * s) {
    char * out = s;
    for (const char * in = s; *in != '\0'; ++in) {
        if (*in == '\\' && in[1] != '\0') {
            const char c = in[1];
            if (c == 'n' || c == 't' || c == '\\') {
                *out++ = (c == 'n') ? '\n' : (c == 't') ? '\t' : '\\';
                ++in;
                continue;
            }
        }
        *out++ = *in;
    }
    *out = '\0';
}


/* Chunked prefill: llama_decode asserts n_tokens <= cparams.n_batch
 * (llama-context.cpp:1900 GGML_ASSERT(n_tokens_all <= cparams.n_batch)), so a prompt longer
 * than n_batch must be fed in pieces. Logits are requested only for the final token of the
 * final chunk. Decoding generated tokens afterwards still uses llama_batch_get_one(&id, 1).
 * should_stop (nullable) is polled between chunks so a long prefill can be
 * abandoned at a chunk boundary; DECODE_PROMPT_CANCELLED is returned then. */
#define DECODE_PROMPT_CANCELLED (-99)

static int decode_prompt_chunked_ex(struct llama_context * ctx, const llama_token * toks,
                                    int32_t n_prompt, int32_t pos_offset,
                                    bool (*should_stop)(void *), void * ud) {
    const int32_t n_batch = (int32_t) llama_n_batch(ctx);
    if (n_batch <= 0) {
        return -1;
    }
    for (int32_t off = 0; off < n_prompt; off += n_batch) {
        if (should_stop && should_stop(ud)) {
            return DECODE_PROMPT_CANCELLED;
        }
        int32_t n = n_prompt - off;
        if (n > n_batch) {
            n = n_batch;
        }
        llama_batch b = llama_batch_init(n, 0, 1);
        if (!b.token || !b.pos || !b.n_seq_id || !b.seq_id || !b.logits) {
            llama_batch_free(b);
            return -1;
        }
        b.n_tokens = n;
        for (int32_t i = 0; i < n; ++i) {
            b.token[i] = toks[off + i];
            b.pos[i] = pos_offset + off + i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = (off + i == n_prompt - 1) ? 1 : 0;
        }
        const int rc = llama_decode(ctx, b);
        llama_batch_free(b);
        if (rc != 0) {
            return rc;
        }
    }
    return 0;
}

static int decode_prompt_chunked(struct llama_context * ctx, const llama_token * toks,
                                 int32_t n_prompt, int32_t pos_offset) {
    return decode_prompt_chunked_ex(ctx, toks, n_prompt, pos_offset, NULL, NULL);
}

/* Clear KV/state, evaluate one prompt, accumulate last-token residuals per layer. */
static int capture_one_prompt(struct llama_context * ctx, const struct llama_vocab * vocab,
                              const char * prompt, int32_t lo, int32_t hi, int32_t n_embd,
                              double * sums, float * tmp) {
    llama_token * toks = NULL;
    const int n_prompt = tokenize_alloc(vocab, prompt, true, &toks);
    if (n_prompt <= 0) {
        fprintf(stderr, "jerry3: capture: tokenize failed (rc=%d)\n", n_prompt);
        free(toks);
        return 1;
    }
    if ((uint32_t) n_prompt >= llama_n_ctx(ctx)) {
        fprintf(stderr, "jerry3: capture: prompt (%d tokens) does not fit in n_ctx=%u\n",
                n_prompt, (unsigned) llama_n_ctx(ctx));
        free(toks);
        return 1;
    }
    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_clear(mem, true);
    const int drc = decode_prompt_chunked(ctx, toks, n_prompt, 0);
    if (drc != 0) {
        fprintf(stderr, "jerry3: capture: llama_decode failed on prompt (rc=%d)\n", drc);
        free(toks);
        return 1;
    }
    for (int32_t L = lo; L <= hi; ++L) {
        const int frc = j3_capture_fetch(ctx, L, tmp, (size_t) n_embd);
        if (frc != J3_OK) {
            fprintf(stderr, "jerry3: capture: j3_capture_fetch layer %d failed rc=%d (%s)\n",
                    (int) L, frc, j3_status_name(frc));
            free(toks);
            return 1;
        }
        double * s = sums + (size_t) (L - lo) * (size_t) n_embd;
        for (int32_t i = 0; i < n_embd; ++i) {
            s[i] += (double) tmp[i];
        }
    }
    free(toks);
    return 0;
}

/* Prompt-only capture mode (JR3CAP1 output, see llm_jerry.h). */
static int run_capture(struct llama_context * ctx, const struct llama_vocab * vocab,
                       const struct jerry_llm_options * opts) {
    const int32_t n_layer = j3_hooks_n_layer(ctx);
    const int32_t n_embd  = j3_hooks_n_embd(ctx);
    const int32_t lo = opts->capture_layers_lo < 0 ? 0 : opts->capture_layers_lo;
    const int32_t hi = opts->capture_layers_hi < 0 ? n_layer - 1 : opts->capture_layers_hi;
    if (n_layer <= 0 || n_embd <= 0 || lo < 0 || lo > hi || hi >= n_layer) {
        fprintf(stderr, "jerry3: capture: invalid layer band %d:%d (model n_layer=%d)\n",
                (int) lo, (int) hi, (int) n_layer);
        return 1;
    }
    const int32_t n_cap = hi - lo + 1;

    double * sums = (double *) calloc((size_t) n_cap * (size_t) n_embd, sizeof(double));
    float * tmp = (float *) malloc((size_t) n_embd * sizeof(float));
    if (!sums || !tmp) {
        fprintf(stderr, "jerry3: out of memory\n");
        free(sums);
        free(tmp);
        return 1;
    }

    int rc = j3_capture_start(ctx, lo, hi);
    if (rc != J3_OK) {
        fprintf(stderr, "jerry3: j3_capture_start failed rc=%d (%s) band=%d:%d\n",
                rc, j3_status_name(rc), (int) lo, (int) hi);
        free(sums);
        free(tmp);
        return 1;
    }
    fprintf(stderr, "jerry3: J3 capture: band=%d:%d n_layer=%d n_embd=%d support=%d\n",
            (int) lo, (int) hi, (int) n_layer, (int) n_embd, j3_hooks_support(ctx));

    int n_prompts = 0;
    int fail = 0;

    if (opts->capture_prompts_path && *opts->capture_prompts_path) {
        FILE * pf = fopen(opts->capture_prompts_path, "rb");
        if (!pf) {
            fprintf(stderr, "jerry3: cannot open prompt file %s: %s\n",
                    opts->capture_prompts_path, strerror(errno));
            fail = 1;
        } else {
            char * line = NULL;
            size_t linecap = 0;
            ssize_t len = 0;
            while (!fail && (len = getline(&line, &linecap, pf)) != -1) {
                while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) {
                    line[--len] = '\0';
                }
                if (len == 0) {
                    continue;
                }
                decode_prompt_escapes(line);
                if (capture_one_prompt(ctx, vocab, line, lo, hi, n_embd, sums, tmp) != 0) {
                    fail = 1;
                    break;
                }
                ++n_prompts;
            }
            free(line);
            fclose(pf);
        }
    } else {
        const char * prompt = (opts->prompt && *opts->prompt) ? opts->prompt : "";
        if (capture_one_prompt(ctx, vocab, prompt, lo, hi, n_embd, sums, tmp) != 0) {
            fail = 1;
        } else {
            n_prompts = 1;
        }
    }

    if (fail || n_prompts == 0) {
        if (!fail) {
            fprintf(stderr, "jerry3: capture: prompt set is empty\n");
        }
        j3_capture_stop(ctx);
        free(sums);
        free(tmp);
        return 1;
    }

    FILE * of = fopen(opts->capture_path, "wb");
    if (!of) {
        fprintf(stderr, "jerry3: cannot write capture file %s: %s\n",
                opts->capture_path, strerror(errno));
        j3_capture_stop(ctx);
        free(sums);
        free(tmp);
        return 1;
    }

    static const char cap_magic[8] = {'J', 'R', '3', 'C', 'A', 'P', '1', '\0'};
    const uint32_t hdr[3] = {(uint32_t) n_layer, (uint32_t) n_embd, (uint32_t) n_cap};
    int werr = 0;
    if (fwrite(cap_magic, 1, 8, of) != 8 || fwrite(hdr, sizeof(uint32_t), 3, of) != 3) {
        werr = 1;
    }
    for (int32_t L = lo; !werr && L <= hi; ++L) {
        const uint32_t u = (uint32_t) L;
        if (fwrite(&u, sizeof(uint32_t), 1, of) != 1) {
            werr = 1;
        }
    }

    float * mean_row = (float *) malloc((size_t) n_embd * sizeof(float));
    if (!mean_row) {
        werr = 1;
    }
    for (int32_t k = 0; !werr && k < n_cap; ++k) {
        const double * s = sums + (size_t) k * (size_t) n_embd;
        double sq = 0.0, mx = 0.0;
        int n_bad = 0;
        for (int32_t i = 0; i < n_embd; ++i) {
            const double v = s[i] / (double) n_prompts;
            const float fv = (float) v;
            mean_row[i] = fv;
            if (!isfinite(fv)) {
                ++n_bad;
            }
            sq += v * v;
            const double av = fabs(v);
            if (av > mx) {
                mx = av;
            }
        }
        if (fwrite(mean_row, sizeof(float), (size_t) n_embd, of) != (size_t) n_embd) {
            werr = 1;
            break;
        }
        fprintf(stderr, "jerry3: capture: layer=%d rms=%.6f max_abs=%.6f nonfinite=%d\n",
                (int) (lo + k), sqrt(sq / (double) n_embd), mx, n_bad);
    }
    free(mean_row);
    if (fclose(of) != 0) {
        werr = 1;
    }
    j3_capture_stop(ctx);

    free(sums);
    free(tmp);
    if (werr) {
        fprintf(stderr, "jerry3: failed writing capture file %s\n", opts->capture_path);
        return 1;
    }
    fprintf(stderr,
            "jerry3: capture: wrote %s prompts=%d layers=%d:%d n_layer=%d n_embd=%d\n",
            opts->capture_path, n_prompts, (int) lo, (int) hi, (int) n_layer, (int) n_embd);
    return 0;
}

/* Shared model + context creation for the raw PoC generator and the persistent
 * agent session. Returns 0 and fills out_model/out_ctx/out_load_ms on success
 * (out_accel, when non-NULL, reports whether the model runs on the accelerator).
 * tap_ud: optional llama_clsv2_tap_ctx handle (W26 gputtt); when non-NULL the
 * context is created with cb_eval = jerry_cls_tap_cb so the gputtt pass can tap
 * per-layer activations. */
static int load_model_and_ctx(const struct jerry_llm_options * opts,
                              struct llama_model ** out_model,
                              struct llama_context ** out_ctx,
                              double * out_load_ms,
                              bool * out_accel,
                              void * tap_ud) {
    *out_model = NULL;
    *out_ctx = NULL;
    *out_load_ms = 0.0;
    if (out_accel) *out_accel = false;

    /* Fork runtime tuning; the LES slot engine reads these lazily, so setenv works.
     * Values match the working MiniCPM5 launch in run-npu.sh unless the caller exported
     * its own. */
    if (opts->npu_libs_dir && *opts->npu_libs_dir) {
        setenv_default("GGML_HEXAGON_LIBHTP_DIR", opts->npu_libs_dir);
    }
    setenv_default("LLAMA_MOE_IO_THREADS", "6");
    setenv_default("LLAMA_MOE_DIRECT_IO", "1");

    llama_backend_init();

    /* Device selection: try the requested accelerator device, else degrade to CPU. */
    const char * want = (opts->device_name && *opts->device_name) ? opts->device_name : "HTP0";
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(want);
    ggml_backend_dev_t cpu = ggml_backend_dev_by_name("CPU");
    if (!dev) {
        fprintf(stderr, "jerry3: device '%s' not available, falling back to CPU\n", want);
        dev = cpu;
    }

    bool on_accel = dev != NULL && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU;
    ggml_backend_dev_t devs[2] = { dev, NULL };

    struct llama_model_params mp = llama_model_default_params();
    if (dev) {
        mp.devices = devs;
        mp.n_gpu_layers = on_accel ? 99 : 0;
        fprintf(stderr, "jerry3: device=%s (%s) n_gpu_layers=%d\n",
                ggml_backend_dev_name(dev), ggml_backend_dev_description(dev),
                (int) mp.n_gpu_layers);
    } else {
        fprintf(stderr, "jerry3: no backend device enumerated; using llama default selection\n");
    }

    /* Routed-expert geometry comes from the GGUF, not from Jerry-3 constants. */
    struct llama_moe_experts_geometry geom;
    memset(&geom, 0, sizeof(geom));
    const bool has_experts = llama_moe_experts_geometry_from_file(opts->model_path, &geom);
    if (has_experts) {
        const int32_t bank = opts->moe_slot_bank < 0 ? geom.n_expert : opts->moe_slot_bank;
        fprintf(stderr,
                "jerry3: GGUF routed experts: layers=%d experts=%d used=%d bytes_per_slot=%zu"
                " -> moe_slot_bank=%d moe_decode_window=%d moe_prefetch_k=%d moe_prefill_resident=%d\n",
                (int) geom.n_layer, (int) geom.n_expert, (int) geom.n_expert_used,
                geom.bytes_per_slot, (int) bank, (int) opts->moe_decode_window,
                (int) opts->moe_prefetch_k, (int) opts->moe_prefill_resident);
        mp.moe_slot_bank = bank;
        mp.moe_decode_window = opts->moe_decode_window;
        mp.moe_prefetch_k = opts->moe_prefetch_k;
        /* auto (<0): promote as many prefill experts as the decode window allows
         * (the model clamps to moe_decode_window()). 0 = off, >0 = explicit. */
        mp.moe_prefill_resident = opts->moe_prefill_resident < 0 ? 4096 : opts->moe_prefill_resident;
    }

    const double t_load0 = now_ms();
    struct llama_model * model = llama_model_load_from_file(opts->model_path, mp);
    if (!model && on_accel && cpu) {
        /* Model-generic degrade: retry on CPU if the accelerator load fails. */
        fprintf(stderr, "jerry3: load on %s failed, retrying on CPU\n", ggml_backend_dev_name(dev));
        ggml_backend_dev_t cpu_devs[2] = { cpu, NULL };
        mp.devices = cpu_devs;
        mp.n_gpu_layers = 0;
        dev = cpu;
        on_accel = false;
        model = llama_model_load_from_file(opts->model_path, mp);
    }
    if (!model) {
        fprintf(stderr, "jerry3: llama_model_load_from_file failed: %s\n", opts->model_path);
        llama_backend_free();
        return 1;
    }
    *out_load_ms = now_ms() - t_load0;

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = opts->n_ctx;
    /* Prefill batch geometry: defaults n_batch=2048/n_ubatch=512. Env-tunable
     * for HTP experiments (larger ubatch = fewer, wider prefill graphs; watch
     * DMA/graph memory). Values are clamped by llama to n_ctx/n_batch. */
    {
        const char * eb = getenv("JERRY3_N_BATCH");
        const char * eu = getenv("JERRY3_N_UBATCH");
        if (eb && *eb) { const long v = strtol(eb, NULL, 10); if (v >= 32) cp.n_batch = (uint32_t) v; }
        if (eu && *eu) { const long v = strtol(eu, NULL, 10); if (v >= 32) cp.n_ubatch = (uint32_t) v; }
    }
    /* Sequence 0 is generation (CLS prefix + prompt KV reuse). CLS scratch
     * decodes (ingest salience/hidden-mean, neo_gate, GPU-TTT forward) run on
     * sequence 1 so they cannot clear/overwrite generation KV. kv_unified
     * keeps n_ctx_seq == n_ctx (shared cell pool, no halved context); the
     * +256 cells reserve room for one 256-token CLS scratch chunk alongside
     * a full generation sequence. */
    cp.n_ctx = opts->n_ctx + 256;
    cp.n_seq_max = 2;
    cp.kv_unified = true;
    { const char * e = getenv("JERRY3_N_SEQ_MAX"); if (e && *e) cp.n_seq_max = (uint32_t) atoi(e); }
    { const char * e = getenv("JERRY3_KV_UNIFIED"); if (e && *e) cp.kv_unified = atoi(e) != 0; }
    cp.n_threads = opts->threads;
    cp.n_threads_batch = opts->threads;
    cp.no_perf = false;
    if (tap_ud) {
        /* W26 gputtt: per-layer activation tap (llama_clsv2_tap_cb is a no-op
         * while no gputtt pass is running). */
        cp.cb_eval = jerry_cls_tap_cb;
        cp.cb_eval_user_data = tap_ud;
    }
    if (on_accel) {
        /* HTP path settings proven in W1: flash attention + q8_0 KV cache. */
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        { const char * fa_env = getenv("JERRY3_FA");
          if (fa_env && *fa_env) {
              if (strcmp(fa_env, "0") == 0) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
              else if (strcmp(fa_env, "auto") == 0) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
          } }
        /* Main KV Q8_0: Q4_0 KV aborts in HTP graph sched (measured
         * Dec 29, ggml_backend_sched_split_graph). JERRY3_KV_TYPE=q4_0
         * remains for experiment; f16 overrides. */
        cp.type_k = GGML_TYPE_Q8_0;
        cp.type_v = GGML_TYPE_Q8_0;
        const char * kv_env = getenv("JERRY3_KV_TYPE");
        const bool kv_env_set = kv_env && *kv_env;
        if (kv_env_set && strcmp(kv_env, "q4_0") == 0) {
            cp.type_k = GGML_TYPE_Q4_0;
            cp.type_v = GGML_TYPE_Q4_0;
        } else if (kv_env_set && strcmp(kv_env, "f16") == 0) {
            cp.type_k = GGML_TYPE_F16;
            cp.type_v = GGML_TYPE_F16;
        }
        /* cross-KV auto KV type (no explicit JERRY3_KV_TYPE): F16 selects the fast
         * HMX FP16 flash-attention path (tools/fa_bench: 0.96 us/row/token vs 2.39
         * for Q8 HMX W8A8 at the same rows) but doubles KV memory. Use F16 when
         * the planned main attention slice (cells + main window rows) fits the
         * fixed Termux budget alongside the decode cache; else Q8. */
        if (!kv_env_set) {
            const char * ec = getenv("JERRY3_CROSSKV");
            const bool crosskv_on = false; (void)ec;
            if (crosskv_on) {
                int32_t budget_mib = 3072;
                const char * eb = getenv("JERRY3_TERMUX_BUDGET_MIB");
                if (eb && *eb) { long v = strtol(eb, NULL, 10); if (v >= 1024) budget_mib = (int32_t) v; }
                int32_t main_window = 8192;
                const char * mw = getenv("JERRY3_CROSSKV_MAIN_WINDOW");
                if (mw && *mw) { long v = strtol(mw, NULL, 10); if (v >= 1024) main_window = (int32_t) v; }
                const int64_t cells = (int64_t) opts->n_ctx + 256;
                const int64_t fixed_mib = 1249; /* trunk 940 + compute 277 + CLS 32 */
                const int64_t cache_mib = 1114; /* 16+16 decode slots */
                const int64_t f16_mib = ((cells + main_window) * 28672) / (1024 * 1024);
                const int64_t q8_mib  = ((cells + main_window) * 14784) / (1024 * 1024);
                if (f16_mib + fixed_mib + cache_mib <= budget_mib) {
                    cp.type_k = GGML_TYPE_F16;
                    cp.type_v = GGML_TYPE_F16;
                    fprintf(stderr, "jerry3: crosskv kv type=f16 (slice=%d rows=%lld kv=%lld MiB, budget=%d MiB)\n",
                            main_window, (long long) (cells + main_window), (long long) f16_mib, budget_mib);
                } else {
                    fprintf(stderr, "jerry3: crosskv kv type=q8_0 (f16=%lld MiB > %d MiB budget with slice=%d, q8=%lld MiB)\n",
                            (long long) f16_mib, budget_mib, main_window, (long long) q8_mib);
                }
            }
        }
    }

    const double t_ctx0 = now_ms();
    struct llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "jerry3: llama_init_from_model failed\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    fprintf(stderr,
            "jerry3: context ready: n_ctx=%u (+256 cls scratch) main_kv_mib_est=%.1f n_seq_max=2 kv_unified=1 n_batch=%u n_ubatch=%u n_threads=%d flash_attn=%s kv=%s/%s init_ms=%.1f\n",
            (unsigned) opts->n_ctx, (double) (opts->n_ctx + 256) * (cp.type_k==GGML_TYPE_Q4_0?7.875:cp.type_k==GGML_TYPE_Q8_0?14.875:28.0) / 1024.0,
            (unsigned) cp.n_batch, (unsigned) cp.n_ubatch,
            (int) opts->threads,
            llama_flash_attn_type_name(cp.flash_attn_type),
            ggml_type_name(cp.type_k), ggml_type_name(cp.type_v),
            now_ms() - t_ctx0);
    fprintf(stderr, "jerry3: J3 hooks: support=%d (bit0 capture, bit1 steer) n_layer=%d n_embd=%d\n",
            j3_hooks_support(ctx), j3_hooks_n_layer(ctx), j3_hooks_n_embd(ctx));

    /* W9/G4: install steering before the first decode (no-op when not requested). */
    if (apply_steering(ctx, opts) != 0) {
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    *out_model = model;
    *out_ctx = ctx;
    if (out_accel) *out_accel = on_accel;
    return 0;
}

int jerry_llm_generate(const struct jerry_llm_options * opts, struct jerry_llm_result * out) {
    if (!opts || !opts->model_path || !out) {
        return 1;
    }
    memset(out, 0, sizeof(*out));

    struct llama_model * model = NULL;
    struct llama_context * ctx = NULL;
    double t_load_ms = 0.0;
    if (load_model_and_ctx(opts, &model, &ctx, &t_load_ms, NULL, NULL) != 0) {
        return 1;
    }
    out->t_load_ms = t_load_ms;
    const struct llama_vocab * vocab = llama_model_get_vocab(model);

    /* W9/G4: capture mode runs prompt-only eval and exits without generating. */
    if (opts->capture_path && *opts->capture_path) {
        const int crc = run_capture(ctx, vocab, opts);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return crc;
    }

    const char * prompt = (opts->prompt && *opts->prompt) ? opts->prompt : "";

    int32_t cap = 256;
    llama_token * toks = (llama_token *) malloc((size_t) cap * sizeof(*toks));
    if (!toks) {
        fprintf(stderr, "jerry3: out of memory\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    int32_t n_prompt = llama_tokenize(vocab, prompt, (int32_t) strlen(prompt),
                                      toks, cap, true, true);
    if (n_prompt < 0) {
        cap = -n_prompt;
        llama_token * bigger = (llama_token *) realloc(toks, (size_t) cap * sizeof(*toks));
        if (!bigger) {
            fprintf(stderr, "jerry3: out of memory\n");
            free(toks);
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        toks = bigger;
        n_prompt = llama_tokenize(vocab, prompt, (int32_t) strlen(prompt),
                                  toks, cap, true, true);
    }
    if (n_prompt <= 0) {
        fprintf(stderr, "jerry3: tokenize failed for prompt (rc=%d)\n", (int) n_prompt);
        free(toks);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    if ((uint32_t) n_prompt >= opts->n_ctx) {
        fprintf(stderr, "jerry3: prompt (%d tokens) does not fit in n_ctx=%u\n",
                (int) n_prompt, (unsigned) opts->n_ctx);
        free(toks);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    const int32_t room = (int32_t) (opts->n_ctx - (uint32_t) n_prompt);
    int32_t n_predict = opts->n_predict > 0 ? opts->n_predict : room;
    if (n_predict > room) {
        fprintf(stderr, "jerry3: n_predict=%d clamped to %d (n_ctx=%u, prompt=%d)\n",
                (int) n_predict, (int) room, (unsigned) opts->n_ctx, (int) n_prompt);
        n_predict = room;
    }

    struct llama_sampler * smpl = jerry_sampler_chain();

    int rc = 0;
    llama_token * gen_ids = NULL;

    const double t_prefill0 = now_ms();
    llama_batch batch;
    if (decode_prompt_chunked(ctx, toks, n_prompt, 0) != 0) {
        fprintf(stderr, "jerry3: llama_decode failed on the prompt batch\n");
        rc = 1;
        goto cleanup;
    }
    out->t_prefill_ms = now_ms() - t_prefill0;
    out->n_prompt_tokens = n_prompt;

    if (n_predict > 0) {
        gen_ids = (llama_token *) malloc((size_t) n_predict * sizeof(*gen_ids));
        if (!gen_ids) {
            fprintf(stderr, "jerry3: out of memory\n");
            rc = 1;
            goto cleanup;
        }
    }

    {
        int32_t generated = 0;
        double t_decode = 0.0;
        while (generated < n_predict) {
            llama_token id = llama_sampler_sample(smpl, ctx, -1);
            if (llama_vocab_is_eog(vocab, id)) {
                break;
            }
            if (gen_ids) {
                gen_ids[generated] = id;
            }
            char piece[256];
            const int32_t plen = llama_token_to_piece(vocab, id, piece,
                                                      (int32_t) sizeof(piece), 0, false);
            if (plen > 0) {
                fwrite(piece, 1, (size_t) plen, stdout);
                fflush(stdout);
            }
            ++generated;

            const double td0 = now_ms();
            batch = llama_batch_get_one(&id, 1);
            if (llama_decode(ctx, batch) != 0) {
                fprintf(stderr, "\njerry3: llama_decode failed at generated token %d\n",
                        (int) generated);
                rc = 1;
                break;
            }
            t_decode += now_ms() - td0;
        }
        out->n_generated = generated;
        out->t_decode_ms = t_decode;
    }

    printf("\n");

    if (gen_ids && out->n_generated > 0) {
        fprintf(stderr, "jerry3: generated tokens:");
        for (int32_t i = 0; i < out->n_generated; ++i) {
            fprintf(stderr, " %d", (int) gen_ids[i]);
        }
        fprintf(stderr, "\n");
    }

    fprintf(stderr, "jerry3: timings: prompt_tokens=%d generated=%d load_ms=%.1f prefill_ms=%.1f decode_ms=%.1f",
            (int) out->n_prompt_tokens, (int) out->n_generated,
            out->t_load_ms, out->t_prefill_ms, out->t_decode_ms);
    if (out->n_generated > 0 && out->t_decode_ms > 0.0) {
        fprintf(stderr, " decode_ms_per_tok=%.2f decode_tok_s=%.2f",
                out->t_decode_ms / (double) out->n_generated,
                (double) out->n_generated * 1000.0 / out->t_decode_ms);
    }
    fprintf(stderr, "\n");

    /* llama's own perf counters (prompt eval / eval timings, graphs reused). */
    llama_perf_context_print(ctx);

cleanup:
    free(gen_ids);
    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    free(toks);
    return rc;
}

/* ------------------------------------------------------------------ */
/* Persistent session (W10 agent harness)                              */
/* ------------------------------------------------------------------ */

struct jerry_llm_session {
    struct llama_model * model;
    struct llama_context * ctx;
    const struct llama_vocab * vocab;
    struct llama_sampler * smpl;
    uint32_t n_ctx;
    int32_t default_n_predict;

    /* W16 session-level steering (installed in place for later turns) */
    bool steer_installed;
    bool steer_pending;       /* deferred until the emotion baseline is captured */
    float * steer_mat;        /* full n_layer x n_embd matrix (owned)          */
    int32_t steer_nl, steer_ne, steer_lo, steer_hi;
    float steer_amp;
    char steer_path[512];

    /* W16 live emotion probe */
    bool probe_on;
    j3_emotion_set_t emo;
    float * snap;             /* [band_layers][n_embd] per-layer snapshot      */
    float * snap_base;        /* [band_layers][n_embd] neutral baseline        */
    float * delta_buf;        /* [band_layers][n_embd] fetch/score scratch     */
    uint8_t * snap_have;      /* [band_layers] 1 once the layer was initialized */
    float * probe_row;        /* [n_embd] single-layer fetch buffer            */
    bool baseline_ready;
    int probe_stride;
    int probe_tick;
    double probe_last_emit_ms;
    float last_scores[J3_EMOTION_MAX_STATES];
    int last_n_states;
    int last_top_idx[J3_EMOTION_TOP];
    char last_top_text[192];
    bool last_dirty;

    /* W20 affect homeostat (docs/ARCHITECTURE.md) */
    bool hs_on;
    j3_homeostat_t hs;
    float * hs_mat;           /* full n_layer x n_embd composite direction (owned) */
    int32_t hs_nl, hs_ne;
    int32_t hs_band_lo, hs_band_hi, hs_band_layers;
    bool hs_steer_installed;  /* homeostat installed the J3 steer nodes            */
    bool hs_have_dir;         /* a nonzero composite direction is installed        */
    uint32_t hs_dir_nz;       /* sign-pattern signature: states with |w| > 1e-6    */
    uint32_t hs_dir_neg;      /* sign-pattern signature: states with w < 0         */
    float hs_gain_installed;  /* gain currently written to the graph               */
    float hs_last_gain;       /* last tick's requested gain (0 = no correction)    */
    int hs_n_active;
    char hs_active_names[96];
    FILE * probe_log;         /* optional calibration JSONL probe-score log        */

    /* W26 CLS-v2 bridge: heap-owned llama_clsv2_bridge over s->model/s->ctx
     * (NULL until jerry_llm_session_cls_bridge_open succeeds). */
    void * cls_bridge;
    /* W26 stage 3 (JERRY3_CLS_GPUTTT=1): cb_eval tap ctx + attached LoRA. */
    void * cls_tap;
    void * cls_lora;
    /* W30/W34: register neocortex LoRA (multi-target) attached alongside cls_lora.
     * reg_lora_state: -1 = unset, 0 = none (logged), 1 = attached. */
    void * reg_lora;
    int reg_lora_state;
    /* W34: materialized hippocampus KV prefix (positions 0..cls_prefix_len-1)
     * under the currently attached adapters. cls_prefix_gen is bumped on every
     * adapter (re)attach so a cached prefix is recomputed under new weights. */
    int32_t cls_prefix_len;    /* reserved prefix slot: prompt starts here, fixed
                                * for the session once materialized (see cls_prefix) */
    int32_t cls_prefix_toks_len; /* hippo tokens actually materialized in [0,len) */
    int32_t * cls_prefix_toks; /* tokens of the materialized prefix (for delta check) */
    uint64_t cls_prefix_version;
    uint64_t cls_prefix_gen;
    uint64_t cls_prefix_gen_done;
    bool cls_prefix_valid;
    /* Prompt KV reuse: tokens currently in KV after the CLS prefix
     * (last prompt + decoded generation), valid only under the adapter
     * generation and prefix length they were decoded with. Any adapter
     * re-attach bumps cls_prefix_gen and thereby invalidates reuse,
     * because KV computed under old adapters is not valid under new ones. */
    int32_t * kv_toks;
    int32_t kv_n;
    int32_t kv_prefix_len;
    uint64_t kv_gen;
    bool kv_valid;
    char model_path[1024];
};

static int session_apply_loras(struct jerry_llm_session * s);

/* Reserved CLS prefix slot pad fill.
 *
 * llama KV positions must be consecutive: a batch starting at Y requires
 * seq pos_max == Y-1. The reserved slot [0, cls_prefix_len) is larger than
 * the hippo tokens in it (slot rounded up to 512, hippo e.g. 29), so the
 * gap [hippo_len, slot) MUST be materialized too, otherwise the prompt
 * batch at pos=slot fails ("inconsistent sequence positions: X=28 Y=512").
 * Decode pad tokens through the gap: positions 0..slot-1 all exist, the
 * prompt starts consecutively at slot, and in-place hippo updates rewrite
 * [common, slot) as new-suffix + pads, preserving prompt KV at >= slot.
 * Pads attend the hippo and are attended by the prompt (attention-sink /
 * separator semantics); pad token preferred, eos/bos/0 fallbacks for
 * vocabs without a pad id. */
static llama_token cls_prefix_pad_token(struct jerry_llm_session * s) {
    llama_token t = llama_vocab_pad(s->vocab);
    if (t < 0) t = llama_vocab_eos(s->vocab);
    if (t < 0) t = llama_vocab_bos(s->vocab);
    if (t < 0) t = 0;
    return t;
}

/* Decode tokens[0..n) at positions [start, start+n), then pad tokens
 * through [start+n, slot_end). One chunked decode, so materialize and
 * in-place update each stay a single prefill pass over the slot range. */
static int decode_cls_prefix_slot(struct jerry_llm_session * s,
                                  const int32_t * tokens, int32_t n,
                                  int32_t start, int32_t slot_end) {
    const int32_t total = slot_end - start;
    if (total <= 0) {
        return 0;
    }
    if (n < 0 || n > total || (n > 0 && !tokens)) {
        return -1;
    }
    llama_token * buf = (llama_token *) malloc((size_t) total * sizeof(*buf));
    if (!buf) {
        return -1;
    }
    if (n > 0) {
        memcpy(buf, tokens, (size_t) n * sizeof(*buf));
    }
    const llama_token pad = cls_prefix_pad_token(s);
    for (int32_t i = n; i < total; ++i) {
        buf[i] = pad;
    }
    const int rc = decode_prompt_chunked(s->ctx, buf, total, start);
    free(buf);
    return rc;
}

/* W26: env flag helper ("1", "on", "true" / "0", "off", "false"). */
static bool env_flag_on(const char * name) {
    const char * v = getenv(name);
    if (!v || !*v) {
        return false;
    }
    return !(v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
}

/* W26 gputtt config knobs (CLI defaults: layers 0-27, rank 8, lr 3e-4). */
#define J3_CLS_GPUTTT_DEFAULT_LAYER_LO 0
#define J3_CLS_GPUTTT_DEFAULT_LAYER_HI 27
#define J3_CLS_GPUTTT_DEFAULT_RANK 8
#define J3_CLS_GPUTTT_DEFAULT_LR 3e-4f

int jerry_llm_session_open(const struct jerry_llm_options * opts,
                           struct jerry_llm_session ** out) {
    if (out) {
        *out = NULL;
    }
    if (!opts || !opts->model_path || !out) {
        return 1;
    }
    struct llama_model * model = NULL;
    struct llama_context * ctx = NULL;
    double load_ms = 0.0;
    /* W26 gputtt: install the cb_eval tap before context creation when asked
     * for (JERRY3_CLS_GPUTTT=1); otherwise the context has no tap and
     * jerry_llm_session_cls_gputtt() is a no-op. */
    void * tap = NULL;
    {
        /* W34: neocortex TTT tap is on by default (reference CLS-v2); opt out
         * with JERRY3_CLS_GPUTTT=0. */
        const char * gv = getenv("JERRY3_CLS_GPUTTT");
        const bool tap_on = (!gv || !*gv) ? true : env_flag_on("JERRY3_CLS_GPUTTT");
        if (tap_on) {
            tap = jerry_cls_tap_create();
            if (tap) {
                fprintf(stderr, "jerry3: cls gputtt: enabled (cb_eval tap installed at context creation)\n");
            } else {
                fprintf(stderr, "jerry3: cls gputtt: tap allocation failed; disabled\n");
            }
        } else {
            fprintf(stderr, "jerry3: cls gputtt: disabled (JERRY3_CLS_GPUTTT=0)\n");
        }
    }
    if (load_model_and_ctx(opts, &model, &ctx, &load_ms, NULL, tap) != 0) {
        jerry_cls_tap_destroy(tap);
        return 1;
    }
    fprintf(stderr, "jerry3: session model loaded in %.1f ms\n", load_ms);

    struct llama_sampler * smpl = jerry_sampler_chain();
    if (!smpl) {
        fprintf(stderr, "jerry3: llama_sampler_chain_init failed\n");
        jerry_cls_tap_destroy(tap);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    struct jerry_llm_session * s = (struct jerry_llm_session *) calloc(1, sizeof(*s));
    if (!s) {
        llama_sampler_free(smpl);
        jerry_cls_tap_destroy(tap);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    s->model = model;
    s->ctx = ctx;
    s->vocab = llama_model_get_vocab(model);
    s->smpl = smpl;
    s->n_ctx = opts->n_ctx;
    s->default_n_predict = opts->n_predict;
    s->cls_tap = tap;
    s->reg_lora_state = -1;
    snprintf(s->model_path, sizeof(s->model_path), "%s", opts->model_path);
    *out = s;
    return 0;
}

struct llama_model * jerry_llm_session_model(struct jerry_llm_session * s) {
    return s ? s->model : NULL;
}

void jerry_llm_session_close(struct jerry_llm_session * s) {
    if (!s) {
        return;
    }
    if (s->hs_on) {
        jerry_llm_session_homeostat_disable(s);
    }
    if (s->probe_log) {
        fclose(s->probe_log);
        s->probe_log = NULL;
    }
    if (s->probe_on) {
        j3_capture_stop(s->ctx);
    }
    free(s->snap);
    free(s->snap_base);
    free(s->delta_buf);
    free(s->snap_have);
    free(s->probe_row);
    j3_emotion_set_free(&s->emo);
    free(s->steer_mat);
    free(s->kv_toks);
    free(s->cls_prefix_toks);
    llama_sampler_free(s->smpl);
    if (s->cls_lora || s->reg_lora) {
        jerry_cls_lora_set(s->ctx, NULL, NULL, 0);
    }
    if (s->cls_lora) {
        jerry_cls_lora_free(s->cls_lora);
        s->cls_lora = NULL;
    }
    if (s->reg_lora) {
        jerry_cls_lora_free(s->reg_lora);
        s->reg_lora = NULL;
    }
    if (s->cls_tap) {
        jerry_cls_tap_destroy(s->cls_tap);
        s->cls_tap = NULL;
    }
    jerry_llm_session_cls_bridge_close(s);
    llama_free(s->ctx);
    llama_model_free(s->model);
    llama_backend_free();
    free(s);
}

/* ---- W16 session steering ---------------------------------------------- */

static int session_install_steer(struct jerry_llm_session * s) {
    if (!s || !s->steer_mat) {
        return J3_ERR_INVALID;
    }
    const enum j3_steer_mode mode = J3_STEER_ADD;
    const int rc = j3_steer_set(s->ctx, s->steer_lo, s->steer_hi, s->steer_mat,
                                s->steer_nl, s->steer_ne, s->steer_amp, mode);
    if (rc != J3_OK) {
        fprintf(stderr,
                "jerry3: j3_steer_set failed rc=%d (%s) band=%d:%d amp=%.4f mode=%s vec_layers=%d\n",
                rc, j3_status_name(rc), (int) s->steer_lo, (int) s->steer_hi,
                (double) s->steer_amp, steer_mode_name(mode), (int) s->steer_nl);
        return rc;
    }
    s->steer_installed = true;
    s->steer_pending = false;
    fprintf(stderr,
            "jerry3: J3 steer: file=%s band=%d:%d amp=%.4f mode=%s vec_layers=%d n_embd=%d\n",
            s->steer_path, (int) s->steer_lo, (int) s->steer_hi,
            (double) s->steer_amp, steer_mode_name(mode), (int) s->steer_nl, (int) s->steer_ne);
    return J3_OK;
}

int jerry_llm_session_set_steer(struct jerry_llm_session * s, const char * vec_path, float amp) {
    if (!s || !s->ctx || !vec_path || !*vec_path) {
        return 1;
    }
    if (s->hs_on) {
        fprintf(stderr, "jerry3: J3 steer: refused (affect homeostat owns session steering)\n");
        return 1;
    }
    if (!isfinite(amp) || amp < 0.0f) {
        fprintf(stderr, "jerry3: invalid steer amp (must be finite and >= 0)\n");
        return 1;
    }
    const int32_t n_layer = j3_hooks_n_layer(s->ctx);
    const int32_t n_embd = j3_hooks_n_embd(s->ctx);
    if (n_layer <= 0 || n_embd <= 0) {
        fprintf(stderr, "jerry3: J3 hooks unavailable in this context\n");
        return 1;
    }
    int32_t nl = 0, ne = 0, hint_lo = -1, hint_hi = -1;
    float * vec = load_steer_vectors(vec_path, n_layer, &nl, &ne, &hint_lo, &hint_hi);
    if (!vec) {
        return 1;
    }
    if (ne != n_embd) {
        fprintf(stderr, "jerry3: steer vector n_embd=%d does not match model n_embd=%d: %s\n",
                (int) ne, (int) n_embd, vec_path);
        free(vec);
        return 1;
    }
    const int32_t lo = hint_lo >= 0 ? hint_lo : 1;
    const int32_t hi = hint_hi >= 0 ? hint_hi : n_layer - 1;
    if (lo < 0 || lo > hi || hi >= n_layer) {
        fprintf(stderr, "jerry3: invalid steer layer band %d:%d (model n_layer=%d)\n",
                (int) lo, (int) hi, (int) n_layer);
        free(vec);
        return 1;
    }
    free(s->steer_mat);
    s->steer_mat = vec;
    s->steer_nl = nl;
    s->steer_ne = ne;
    s->steer_lo = lo;
    s->steer_hi = hi;
    s->steer_amp = amp;
    snprintf(s->steer_path, sizeof(s->steer_path), "%s", vec_path);
    s->steer_installed = false;
    if (s->probe_on && !s->baseline_ready) {
        /* Baseline must be captured with steering off (docs/ARCHITECTURE.md); hold the
         * direction until the first prefill has produced snap_base, then install
         * it for the generated tokens. */
        s->steer_pending = true;
        fprintf(stderr,
                "jerry3: J3 steer: file=%s band=%d:%d amp=%.4f mode=add (deferred until emotion baseline)\n",
                vec_path, (int) lo, (int) hi, (double) amp);
        return 0;
    }
    s->steer_pending = false;
    if (session_install_steer(s) != J3_OK) {
        j3_steer_clear(s->ctx);
        free(s->steer_mat);
        s->steer_mat = NULL;
        return 1;
    }
    return 0;
}

int jerry_llm_session_clear_steer(struct jerry_llm_session * s) {
    if (!s || !s->ctx) {
        return 1;
    }
    free(s->steer_mat);
    s->steer_mat = NULL;
    s->steer_pending = false;
    s->steer_installed = false;
    const int rc = j3_steer_clear(s->ctx);
    if (rc != J3_OK) {
        fprintf(stderr, "jerry3: j3_steer_clear failed rc=%d (%s)\n", rc, j3_status_name(rc));
        return 1;
    }
    fprintf(stderr, "jerry3: J3 steer: cleared\n");
    return 0;
}

/* ---- W20 affect homeostat (docs/ARCHITECTURE.md) -------------------------------- */

static void hs_set_active_names(struct jerry_llm_session * s, const float * w, int n) {
    s->hs_active_names[0] = '\0';
    size_t pos = 0;
    for (int e = 0; e < n; ++e) {
        if (!(fabsf(w[e]) > 1e-6f)) {
            continue;
        }
        const char * nm = s->emo.names[e];
        const size_t l = strlen(nm);
        if (l == 0) {
            continue;
        }
        if (pos > 0 && pos + 1 < sizeof(s->hs_active_names)) {
            s->hs_active_names[pos++] = ',';
        }
        if (pos + l >= sizeof(s->hs_active_names)) {
            break;
        }
        memcpy(s->hs_active_names + pos, nm, l);
        pos += l;
    }
    s->hs_active_names[pos] = '\0';
}

static void homeostat_feed(struct jerry_llm_session * s) {
    if (!s->hs_on || s->last_n_states <= 0) {
        return;
    }
    const int n = s->hs.cfg.n_states;
    if (n <= 0 || n > J3_HS_MAX_STATES) {
        return;
    }

    float w[J3_HS_MAX_STATES];
    float g = 0.0f;
    int na = 0;
    const int act = j3_homeostat_step(&s->hs, s->last_scores, w, &g, &na);
    s->hs_last_gain = act ? g : 0.0f;
    s->hs_n_active = na;
    hs_set_active_names(s, w, n);

    if (!act) {
        if (s->hs_gain_installed != 0.0f) {
            const int rc = j3_steer_set_gain(s->ctx, 0.0f);
            if (rc == J3_OK) {
                s->hs_gain_installed = 0.0f;
            } else {
                fprintf(stderr, "jerry3: homeostat: j3_steer_set_gain(0) failed rc=%d (%s)\n",
                        rc, j3_status_name(rc));
            }
        }
        return;
    }

    /* Sign pattern = which states contribute and with which sign; the composite
     * direction only needs rebuilding when the pattern changes or every
     * cfg.update_every ticks (magnitude changes ride on the gain). */
    uint32_t nz_mask = 0, neg_mask = 0;
    for (int e = 0; e < n && e < 32; ++e) {
        if (!(fabsf(w[e]) > 1e-6f)) {
            continue;
        }
        nz_mask |= (uint32_t) 1u << e;
        if (w[e] < 0.0f) {
            neg_mask |= (uint32_t) 1u << e;
        }
    }
    const int update_every = s->hs.cfg.update_every > 0 ? s->hs.cfg.update_every : 1;
    const bool sig_changed = (nz_mask != s->hs_dir_nz) || (neg_mask != s->hs_dir_neg);
    const bool due = (s->hs.tick % (long) update_every) == 0;
    if (!s->hs_have_dir || sig_changed || due) {
        memset(s->hs_mat, 0, (size_t) s->hs_nl * (size_t) s->hs_ne * sizeof(float));
        const int nb = s->hs_band_layers;
        for (int e = 0; e < n; ++e) {
            if (!(fabsf(w[e]) > 1e-6f)) {
                continue;
            }
            const float * db = s->emo.dirs + ((size_t) e * (size_t) nb) * (size_t) s->hs_ne;
            for (int k = 0; k < nb; ++k) {
                float * row = s->hs_mat + (size_t) (s->hs_band_lo + k) * (size_t) s->hs_ne;
                const float * drow = db + (size_t) k * (size_t) s->hs_ne;
                for (int i = 0; i < s->hs_ne; ++i) {
                    row[i] += w[e] * drow[i];
                }
            }
        }
        /* Same band/mode/amp as enable: in-place direction update, no rebuild. */
        const int rc = j3_steer_set(s->ctx, s->hs_band_lo, s->hs_band_hi, s->hs_mat,
                                    s->hs_nl, s->hs_ne, s->hs.cfg.amp_max, J3_STEER_ADD);
        if (rc == J3_OK) {
            s->hs_have_dir = true;
            s->hs_dir_nz = nz_mask;
            s->hs_dir_neg = neg_mask;
        } else {
            fprintf(stderr, "jerry3: homeostat: j3_steer_set failed rc=%d (%s)\n",
                    rc, j3_status_name(rc));
        }
    }

    if (fabsf(g - s->hs_gain_installed) > 1e-4f) {
        const int rc = j3_steer_set_gain(s->ctx, g);
        if (rc == J3_OK) {
            s->hs_gain_installed = g;
        } else {
            fprintf(stderr, "jerry3: homeostat: j3_steer_set_gain(%.4f) failed rc=%d (%s)\n",
                    (double) g, rc, j3_status_name(rc));
        }
    }
}

int jerry_llm_session_homeostat_enable(struct jerry_llm_session * s, const char * config_path) {
    if (!s || !s->ctx) {
        return -1;
    }
    if (!s->probe_on) {
        fprintf(stderr, "jerry3: homeostat requires the emotion probe\n");
        return -1;
    }
    if (s->hs_on) {
        return 0;
    }
    const int n_states = s->emo.n_states;
    if (n_states <= 0 || n_states > J3_HS_MAX_STATES) {
        fprintf(stderr, "jerry3: homeostat disabled: invalid emotion state count %d\n", n_states);
        return -1;
    }
    const char * names[J3_HS_MAX_STATES];
    for (int i = 0; i < n_states; ++i) {
        names[i] = s->emo.names[i];
    }
    char path[1200];
    if (config_path && *config_path) {
        snprintf(path, sizeof(path), "%s", config_path);
    } else {
        snprintf(path, sizeof(path), "%s/homeostat.json", s->emo.dir);
    }
    j3_homeostat_cfg_t cfg;
    char err[512];
    err[0] = '\0';
    if (j3_homeostat_cfg_load(&cfg, path, n_states, names, err, sizeof(err)) != 0) {
        fprintf(stderr, "jerry3: homeostat disabled: %s\n", err[0] ? err : "config load failed");
        return -1;
    }
    if (!(cfg.amp_max > 0.0f)) {
        fprintf(stderr, "jerry3: homeostat disabled: amp_max must be > 0 (got %.4f)\n",
                (double) cfg.amp_max);
        return -1;
    }
    const int32_t n_layers = j3_hooks_n_layer(s->ctx);
    const int32_t n_embd = j3_hooks_n_embd(s->ctx);
    if (n_layers <= 0 || n_embd <= 0) {
        fprintf(stderr, "jerry3: homeostat disabled: J3 hooks unavailable\n");
        return -1;
    }
    float * mat = (float *) calloc((size_t) n_layers * (size_t) n_embd, sizeof(float));
    if (!mat) {
        fprintf(stderr, "jerry3: homeostat disabled: out of memory\n");
        return -1;
    }
    /* Install the steer nodes now with a zero direction and gain 0: the graph
     * keeps the nodes for the session, and x + 0 == x so the baseline capture is
     * identical to steering-off (docs/ARCHITECTURE.md). */
    int rc = j3_steer_set(s->ctx, s->emo.band_lo, s->emo.band_hi, mat,
                          n_layers, n_embd, cfg.amp_max, J3_STEER_ADD);
    if (rc != J3_OK) {
        fprintf(stderr, "jerry3: homeostat disabled: j3_steer_set rc=%d (%s) band=%d:%d\n",
                rc, j3_status_name(rc), (int) s->emo.band_lo, (int) s->emo.band_hi);
        free(mat);
        return -1;
    }
    rc = j3_steer_set_gain(s->ctx, 0.0f);
    if (rc != J3_OK) {
        fprintf(stderr, "jerry3: homeostat disabled: j3_steer_set_gain(0) rc=%d (%s)\n",
                rc, j3_status_name(rc));
        j3_steer_clear(s->ctx);
        free(mat);
        return -1;
    }
    j3_homeostat_init(&s->hs, &cfg);
    s->hs_mat = mat;
    s->hs_nl = n_layers;
    s->hs_ne = n_embd;
    s->hs_band_lo = s->emo.band_lo;
    s->hs_band_hi = s->emo.band_hi;
    s->hs_band_layers = s->emo.band_layers;
    s->hs_steer_installed = true;
    s->hs_have_dir = false;
    s->hs_dir_nz = 0;
    s->hs_dir_neg = 0;
    s->hs_gain_installed = 0.0f;
    s->hs_last_gain = 0.0f;
    s->hs_n_active = 0;
    s->hs_active_names[0] = '\0';
    s->hs_on = true;
    fprintf(stderr,
            "jerry3: homeostat: enabled dir=%s states=%d band=%d:%d amp_max=%.2f band_k=%.1f spike_k=%.1f restore_k=%.1f\n",
            path, n_states, (int) s->emo.band_lo, (int) s->emo.band_hi,
            (double) cfg.amp_max, (double) cfg.band_k, (double) cfg.spike_k,
            (double) cfg.restore_k);
    return 0;
}

void jerry_llm_session_homeostat_disable(struct jerry_llm_session * s) {
    if (!s || !s->hs_on) {
        return;
    }
    if (s->ctx && s->hs_steer_installed) {
        j3_steer_set_gain(s->ctx, 0.0f);
        const int rc = j3_steer_clear(s->ctx);
        if (rc != J3_OK) {
            fprintf(stderr, "jerry3: homeostat: j3_steer_clear failed rc=%d (%s)\n",
                    rc, j3_status_name(rc));
        }
    }
    free(s->hs_mat);
    s->hs_mat = NULL;
    s->hs_steer_installed = false;
    s->hs_have_dir = false;
    s->hs_dir_nz = 0;
    s->hs_dir_neg = 0;
    s->hs_gain_installed = 0.0f;
    s->hs_last_gain = 0.0f;
    s->hs_n_active = 0;
    s->hs_active_names[0] = '\0';
    s->hs_on = false;
    j3_homeostat_reset(&s->hs);
    fprintf(stderr, "jerry3: homeostat: disabled\n");
}

int jerry_llm_session_set_probe_log(struct jerry_llm_session * s, const char * path) {
    if (!s) {
        return 1;
    }
    if (s->probe_log) {
        fclose(s->probe_log);
        s->probe_log = NULL;
    }
    if (!path || !*path) {
        return 0;
    }
    FILE * f = fopen(path, "w");
    if (!f) {
        fprintf(stderr, "jerry3: cannot open emotion probe log '%s': %s\n",
                path, strerror(errno));
        return 1;
    }
    s->probe_log = f;
    fprintf(stderr, "jerry3: emotion probe log: %s\n", path);
    return 0;
}

/* ---- W16 live emotion probe -------------------------------------------- */

static void probe_free_buffers(struct jerry_llm_session * s) {
    free(s->snap);
    free(s->snap_base);
    free(s->delta_buf);
    free(s->snap_have);
    free(s->probe_row);
    s->snap = NULL;
    s->snap_base = NULL;
    s->delta_buf = NULL;
    s->snap_have = NULL;
    s->probe_row = NULL;
}

int jerry_llm_session_emotion_enable(struct jerry_llm_session * s, const char * dir,
                                     int band_lo, int band_hi, int stride) {
    if (!s || !s->ctx) {
        return -1;
    }
    if (s->probe_on) {
        jerry_llm_session_emotion_disable(s);
    }
    const int n_layer = j3_hooks_n_layer(s->ctx);
    const int n_embd = j3_hooks_n_embd(s->ctx);
    if (n_layer <= 0 || n_embd <= 0) {
        fprintf(stderr, "jerry3: emotion probe disabled: J3 hooks unavailable\n");
        return -1;
    }
    char err[512];
    err[0] = '\0';
    if (j3_emotion_set_load(&s->emo, dir, band_lo, band_hi, n_layer, n_embd,
                            err, sizeof(err)) != 0) {
        fprintf(stderr, "jerry3: emotion probe disabled: %s\n", err[0] ? err : "load failed");
        return -1;
    }
    const int rc = j3_capture_start(s->ctx, s->emo.band_lo, s->emo.band_hi);
    /* Emotion capture/steering are decode-only: no 19-layer readbacks, no
     * set_output pinning, no steering nodes during prefill chunks. */
    if (rc == J3_OK) {
        j3_capture_set_decode_only(s->ctx, 1);
    }
    if (rc != J3_OK) {
        fprintf(stderr, "jerry3: emotion probe disabled: j3_capture_start rc=%d (%s) band=%d:%d\n",
                rc, j3_status_name(rc), (int) s->emo.band_lo, (int) s->emo.band_hi);
        j3_emotion_set_free(&s->emo);
        return -1;
    }
    const size_t band_size = (size_t) s->emo.band_layers * (size_t) n_embd;
    s->snap = (float *) calloc(band_size, sizeof(float));
    s->snap_base = (float *) calloc(band_size, sizeof(float));
    s->delta_buf = (float *) calloc(band_size, sizeof(float));
    s->snap_have = (uint8_t *) calloc((size_t) s->emo.band_layers, 1);
    s->probe_row = (float *) calloc((size_t) n_embd, sizeof(float));
    if (!s->snap || !s->snap_base || !s->delta_buf || !s->snap_have || !s->probe_row) {
        fprintf(stderr, "jerry3: emotion probe disabled: out of memory\n");
        j3_capture_stop(s->ctx);
        probe_free_buffers(s);
        j3_emotion_set_free(&s->emo);
        return -1;
    }
    s->probe_on = true;
    s->baseline_ready = false;
    s->probe_stride = stride > 0 ? stride : 1;
    s->probe_tick = 0;
    s->probe_last_emit_ms = 0.0;
    s->last_n_states = 0;
    s->last_dirty = false;
    fprintf(stderr,
            "jerry3: emotion probe: states=%d band=%d:%d n_embd=%d stride=%d dir=%s capture=started\n",
            s->emo.n_states, (int) s->emo.band_lo, (int) s->emo.band_hi, n_embd,
            s->probe_stride, s->emo.dir);
    return s->emo.n_states;
}

void jerry_llm_session_emotion_disable(struct jerry_llm_session * s) {
    if (!s) {
        return;
    }
    if (s->hs_on) {
        jerry_llm_session_homeostat_disable(s);
    }
    if (s->probe_on && s->ctx) {
        j3_capture_set_decode_only(s->ctx, 0);
        j3_capture_stop(s->ctx);
    }
    probe_free_buffers(s);
    j3_emotion_set_free(&s->emo);
    s->probe_on = false;
    s->baseline_ready = false;
    s->last_n_states = 0;
    s->last_dirty = false;
    if (s->steer_pending && s->steer_mat && s->ctx) {
        /* No baseline will be captured now; apply the held direction. */
        session_install_steer(s);
    }
}

int jerry_llm_session_emotion_states(const struct jerry_llm_session * s) {
    return (s && s->probe_on) ? s->emo.n_states : 0;
}

static void probe_emit(struct jerry_llm_session * s, const struct jerry_llm_gen_params * gp,
                       bool force) {
    if (!s->probe_on || !gp->on_emotion || s->last_n_states <= 0) {
        return;
    }
    const double now = now_ms();
    if (!force && now - s->probe_last_emit_ms < 120.0) {
        return;
    }
    jerry_llm_emotion_event_t ev;
    memset(&ev, 0, sizeof(ev));
    ev.n_states = s->last_n_states;
    for (int i = 0; i < ev.n_states && i < 32; ++i) {
        ev.names[i] = s->emo.names[i];
        ev.scores[i] = s->last_scores[i];
    }
    ev.n_top = ev.n_states >= J3_EMOTION_TOP ? J3_EMOTION_TOP : ev.n_states;
    for (int i = 0; i < ev.n_top; ++i) {
        ev.top_idx[i] = s->last_top_idx[i];
    }
    snprintf(ev.top_text, sizeof(ev.top_text), "%s", s->last_top_text);
    ev.baseline_ready = s->baseline_ready;
    ev.hs_on = s->hs_on;
    ev.hs_gain = s->hs_last_gain;
    ev.hs_active = s->hs_n_active;
    snprintf(ev.hs_active_names, sizeof(ev.hs_active_names), "%s", s->hs_active_names);
    s->probe_last_emit_ms = now;
    s->last_dirty = false;
    gp->on_emotion(&ev, gp->ud);
}

static void probe_after_eval(struct jerry_llm_session * s, const struct jerry_llm_gen_params * gp) {
    if (!s->probe_on) {
        return;
    }
    const int ne = s->emo.n_embd;
    const int nb = s->emo.band_layers;
    for (int k = 0; k < nb; ++k) {
        const int rc = j3_capture_fetch(s->ctx, s->emo.band_lo + k, s->probe_row, (size_t) ne);
        if (rc != J3_OK) {
            fprintf(stderr,
                    "jerry3: emotion probe disabled: j3_capture_fetch layer %d failed rc=%d (%s)\n",
                    s->emo.band_lo + k, rc, j3_status_name(rc));
            jerry_llm_session_emotion_disable(s);
            return;
        }
        memcpy(s->delta_buf + (size_t) k * (size_t) ne, s->probe_row,
               (size_t) ne * sizeof(float));
    }
    const size_t band_size = (size_t) nb * (size_t) ne;
    if (!s->baseline_ready) {
        memcpy(s->snap_base, s->delta_buf, band_size * sizeof(float));
        memcpy(s->snap, s->delta_buf, band_size * sizeof(float));
        memset(s->snap_have, 1, (size_t) nb);
        s->baseline_ready = true;
        fprintf(stderr, "jerry3: emotion probe: baseline captured (%d layers, steering off)\n", nb);
        if (s->steer_pending && s->steer_mat) {
            session_install_steer(s);
        }
        return;
    }
    for (int k = 0; k < nb; ++k) {
        float * row = s->delta_buf + (size_t) k * (size_t) ne;
        float * sn = s->snap + (size_t) k * (size_t) ne;
        const float * base = s->snap_base + (size_t) k * (size_t) ne;
        if (!s->snap_have[k]) {
            memcpy(sn, row, (size_t) ne * sizeof(float));
            s->snap_have[k] = 1;
        } else {
            for (int i = 0; i < ne; ++i) {
                sn[i] = 0.85f * sn[i] + 0.15f * row[i];
            }
        }
        for (int i = 0; i < ne; ++i) {
            row[i] = sn[i] - base[i];
        }
    }
    if (j3_emotion_score(&s->emo, s->delta_buf, s->last_scores) != 0) {
        return;
    }
    s->last_n_states = s->emo.n_states;
    j3_emotion_top_text(&s->emo, s->last_scores, J3_EMOTION_TOP,
                        s->last_top_text, sizeof(s->last_top_text), s->last_top_idx);
    homeostat_feed(s);
    if (s->probe_log) {
        fprintf(s->probe_log, "{\"tick\":%d,\"scores\":[", s->probe_tick);
        for (int e = 0; e < s->last_n_states; ++e) {
            fprintf(s->probe_log, "%s%.6f", e ? "," : "", (double) s->last_scores[e]);
        }
        if (s->hs_on) {
            fprintf(s->probe_log, "],\"z\":[");
            for (int e = 0; e < s->last_n_states; ++e) {
                fprintf(s->probe_log, "%s%.3f", e ? "," : "", (double) s->hs.z[e]);
            }
            fprintf(s->probe_log, "],\"zs\":[");
            for (int e = 0; e < s->last_n_states; ++e) {
                fprintf(s->probe_log, "%s%.3f", e ? "," : "", (double) s->hs.zs[e]);
            }
            fprintf(s->probe_log, "],\"active\":\"%s\",\"gain\":%.4f}\n",
                    s->hs_active_names, (double) s->hs_last_gain);
        } else {
            fprintf(s->probe_log, "]}\n");
        }
        fflush(s->probe_log);
    }
    s->last_dirty = true;
    probe_emit(s, gp, false);
}


/* Sampling chain: MiniCPM5 preferred config (OpenBMB, thinking mode):
 * temperature=1.0, top_p=0.95, min_p=0.0, repetition_penalty=1.05.
 * Env overrides: JERRY3_TEMP (0 = greedy, for A/B diagnosis only),
 * JERRY3_TOP_P, JERRY3_REPEAT_PENALTY, JERRY3_SEED. */
static float jerry_env_f(const char * name, float dflt) {
    const char * v = getenv(name);
    if (!v || !*v) return dflt;
    char * end = NULL;
    const float f = strtof(v, &end);
    return (end && end != v) ? f : dflt;
}

static struct llama_sampler * jerry_sampler_chain(void) {
    struct llama_sampler_chain_params sp = llama_sampler_chain_default_params();
    struct llama_sampler * chain = llama_sampler_chain_init(sp);
    if (!chain) return NULL;
    const float temp = jerry_env_f("JERRY3_TEMP", 1.0f);
    if (temp <= 0.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
        return chain;
    }
    const float top_p = jerry_env_f("JERRY3_TOP_P", 0.95f);
    const float rep   = jerry_env_f("JERRY3_REPEAT_PENALTY", 1.05f);
    const char * seed_env = getenv("JERRY3_SEED");
    const uint32_t seed = seed_env ? (uint32_t) strtoul(seed_env, NULL, 10)
                                   : (uint32_t) (time(NULL) ^ (getpid() << 16));
    if (rep != 1.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_penalties(256, rep, 0.0f, 0.0f));
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(top_p, 1));
    }
    /* min_p intentionally 0 (OpenBMB: llama.cpp default 0.05 prunes the
     * tokens that break repetition loops on MiniCPM5) — omit the sampler. */
    llama_sampler_chain_add(chain, llama_sampler_init_temp(temp));
    llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));
    return chain;
}

/* W15: build the per-generation sampler chain. Without a grammar we reuse the
 * session's sampling chain. With a grammar we place the grammar
 * sampler first, mirroring common/sampling.cpp. */
static struct llama_sampler * session_build_sampler(struct jerry_llm_session * s,
                                                    const struct jerry_llm_gen_params * gp,
                                                    bool * own) {
    *own = false;
    if (!gp->grammar || !gp->grammar[0]) {
        return s->smpl;
    }
    struct llama_sampler * gram = NULL;
    if (gp->grammar_lazy) {
        gram = llama_sampler_init_grammar_lazy_patterns(
            s->vocab, gp->grammar, "root",
            gp->trigger_patterns, gp->n_trigger_patterns,
            (const llama_token *) gp->trigger_tokens, gp->n_trigger_tokens);
    } else {
        gram = llama_sampler_init_grammar(s->vocab, gp->grammar, "root");
    }
    if (!gram) {
        return NULL;
    }
    struct llama_sampler_chain_params sp = llama_sampler_chain_default_params();
    struct llama_sampler * chain = llama_sampler_chain_init(sp);
    if (!chain) {
        llama_sampler_free(gram);
        return NULL;
    }
    llama_sampler_chain_add(chain, gram);
    struct llama_sampler * tail = jerry_sampler_chain();
    if (!tail) {
        llama_sampler_free(chain);
        return NULL;
    }
    llama_sampler_chain_add(chain, tail);
    *own = true;
    return chain;
}

/* Grammar-constrained decoding logs one LLAMA_LOG_DEBUG line per token while the
 * lazy grammar waits for its trigger; filter DEBUG during constrained steps so the
 * agent CLI/UI stderr stays readable (WARN/INFO/ERROR still go to stderr). */
static void session_log_filter(enum ggml_log_level level, const char * text, void * user_data) {
    (void) user_data;
    if (level == GGML_LOG_LEVEL_DEBUG && text &&
        strstr(text, "Grammar still awaiting trigger") != NULL) {
        return;
    }
    if (text) {
        fputs(text, stderr);
        fflush(stderr);
    }
}

static size_t find_sub(const char * hay, size_t hlen, const char * needle, size_t nlen) {
    if (nlen == 0 || hlen < nlen) {
        return (size_t) -1;
    }
    for (size_t i = 0; i + nlen <= hlen; ++i) {
        if (hay[i] == needle[0] && memcmp(hay + i, needle, nlen) == 0) {
            return i;
        }
    }
    return (size_t) -1;
}

int jerry_llm_session_generate(struct jerry_llm_session * s,
                               const struct jerry_llm_gen_params * gp,
                               struct jerry_llm_gen_result * res) {
    if (!s || !gp || !res || !gp->prompt) {
        return 1;
    }
    memset(res, 0, sizeof(*res));
    if (errno) {
        errno = 0;
    }

    const char * prompt = gp->prompt;
    const int32_t plen = (int32_t) strlen(prompt);
    int32_t cap = 256;
    llama_token * toks = (llama_token *) malloc((size_t) cap * sizeof(*toks));
    if (!toks) {
        fprintf(stderr, "jerry3: out of memory\n");
        return 1;
    }
    int32_t n_prompt = llama_tokenize(s->vocab, prompt, plen, toks, cap,
                                      gp->add_special, true);
    if (n_prompt < 0) {
        cap = -n_prompt;
        llama_token * bigger = (llama_token *) realloc(toks, (size_t) cap * sizeof(*toks));
        if (!bigger) {
            free(toks);
            fprintf(stderr, "jerry3: out of memory\n");
            return 1;
        }
        toks = bigger;
        n_prompt = llama_tokenize(s->vocab, prompt, plen, toks, cap,
                                  gp->add_special, true);
    }
    if (n_prompt <= 0) {
        fprintf(stderr, "jerry3: session tokenize failed (rc=%d)\n", (int) n_prompt);
        free(toks);
        return 1;
    }
    int32_t prefix = s->cls_prefix_valid ? s->cls_prefix_len : 0;
    const int use_crosskv = 0; /* cross-KV stripped Dec 29: native Q8 KV */
    /* cross-KV right-aligned hippo layout: prompt positions start at pos_base
     * (independent of the per-turn hippocampus length), so the prompt prefix KV
     * survives hippocampus changes across turns. */
    const int32_t xpos_base = 0; (void)use_crosskv;
    if (!use_crosskv && prefix > 0 && s->cls_prefix_toks &&
        (int32_t) llama_memory_seq_pos_max(llama_get_memory(s->ctx), 0) < prefix - 1) {
        llama_memory_seq_rm(llama_get_memory(s->ctx), 0, 0, -1);
        if (decode_cls_prefix_slot(s, s->cls_prefix_toks,
                                   s->cls_prefix_toks_len, 0, prefix) != 0) {
            fprintf(stderr, "jerry3: cls prefix on-demand materialize failed\n");
            free(toks); return 1;
        }
        s->kv_valid = false; s->kv_n = 0;
    }
    if (use_crosskv) prefix = s->cls_prefix_toks ? s->cls_prefix_toks_len : 0; /* reader encodes hippo prefix; no separate materialize, no duplication */
    /* Crosskv: the logical prompt is the rolling active window (reader
     * KV), not main KV cells. Main KV is capped at hippo budget + decode
     * reserve; crosskv rolls/evicts so retained positions fit the cells
     * and leaves decode room. Native path still bounded by n_ctx. */
    int32_t logical_limit = (int32_t) s->n_ctx;
    if (use_crosskv) {
        logical_limit = 131072;
        const char * ew = getenv("JERRY3_CROSSKV_WINDOW");
        if (ew && *ew) { long v = strtol(ew, NULL, 10); if (v >= 32) logical_limit = (int32_t) v; }
    }
    if ((use_crosskv ? 0 : prefix) + n_prompt >= logical_limit) {
        fprintf(stderr, "jerry3: session prompt (%d tokens)%s%d prefix) does not fit in %s=%d\n",
                (int) n_prompt, prefix > 0 ? " (+" : " (", (int) prefix,
                use_crosskv ? "crosskv_window" : "n_ctx", (int) logical_limit);
        free(toks);
        return 1;
    }

    int32_t n_predict = gp->n_predict > 0 ? gp->n_predict : s->default_n_predict;

    const bool filter_debug_log = (gp->grammar && gp->grammar[0]);
    ggml_log_callback prev_log_cb = NULL;
    void * prev_log_ud = NULL;
    if (filter_debug_log) {
        llama_log_get(&prev_log_cb, &prev_log_ud);
        llama_log_set(session_log_filter, NULL);
    }

    bool own_smpl = false;
    struct llama_sampler * smpl = session_build_sampler(s, gp, &own_smpl);
    if (!smpl) {
        fprintf(stderr, "jerry3: failed to initialise grammar sampler\n");
        free(toks);
        if (filter_debug_log) {
            llama_log_set(prev_log_cb, prev_log_ud);
        }
        return 1;
    }

    /* Prompt KV reuse: longest common prefix with the sequence already in
     * KV (previous prompt + generation), when adapters and CLS prefix are
     * unchanged. Chat turns append to history, so this typically reuses
     * system+tools+history and prefills only the new turn. Keep at least
     * the last prompt token to decode so logits are fresh. */
    int32_t reuse = 0;
    if (s->kv_valid && s->kv_gen == s->cls_prefix_gen &&
        (use_crosskv || s->kv_prefix_len == prefix) && s->kv_toks && n_prompt > 1) {
        const int32_t lim = s->kv_n < n_prompt ? s->kv_n : n_prompt;
        while (reuse < lim && s->kv_toks[reuse] == toks[reuse]) {
            reuse++;
        }
        if (reuse >= n_prompt) {
            reuse = n_prompt - 1;
        }
    }
    /* Position bookkeeping guard: cached prefix+reuse is only valid if seq 0
     * actually ends at prefix+reuse-1. CLS scratch decodes now run on seq 1,
     * but if anything ever clobbers seq 0 again, rebuild prefix+prompt from
     * scratch instead of feeding a batch at a non-consecutive position
     * (llama_decode hard-fails: "inconsistent sequence positions"). */
    if (reuse > 0) {
        const int32_t pos_max = (int32_t) llama_memory_seq_pos_max(
            llama_get_memory(s->ctx), 0);
        const int32_t exp_pos = (use_crosskv ? xpos_base : prefix) + reuse - 1;
        if (pos_max < exp_pos) {
            fprintf(stderr,
                    "jerry3: kv cache inconsistent (seq0 pos_max=%d, expected >= %d); "
                    "rebuilding prefix+prompt\n",
                    (int) pos_max, (int) exp_pos);
            llama_memory_seq_rm(llama_get_memory(s->ctx), 0, 0, -1);
            if (prefix > 0 && !s->cls_prefix_toks) {
                s->cls_prefix_valid = false;
                prefix = 0;
            }
            if (prefix > 0 &&
                decode_cls_prefix_slot(s, s->cls_prefix_toks,
                                       s->cls_prefix_toks_len, 0,
                                       prefix) != 0) {
                fprintf(stderr, "jerry3: cls prefix rebuild failed\n");
                free(toks);
                if (own_smpl) llama_sampler_free(smpl);
                if (filter_debug_log) llama_log_set(prev_log_cb, prev_log_ud);
                return 1;
            }
            reuse = 0;
        }
    }
    if (use_crosskv) {
        /* crosskv trims/reuses seq 0 itself (cached hippo+window prefix) */
    } else if (prefix > 0 || reuse > 0) {
        llama_memory_seq_rm(llama_get_memory(s->ctx), 0,
                            (llama_pos) (prefix + reuse), -1);
    } else {
        llama_memory_seq_rm(llama_get_memory(s->ctx), 0, 0, -1);
    }
    llama_sampler_reset(smpl);

    const double t_prefill0 = now_ms();
    const int kv_trusted = (s->kv_valid && s->kv_gen == s->cls_prefix_gen &&
                            (use_crosskv || s->kv_prefix_len == prefix) && reuse > 0) ? 1 : 0;
    const int prc = decode_prompt_chunked_ex(s->ctx, toks + reuse, n_prompt - reuse,
                                             prefix + reuse, gp->should_stop, gp->ud);
    if (prc == DECODE_PROMPT_CANCELLED) {
        /* Stopped mid-prefill: the KV holds only part of the prompt, so the
         * reuse record is dropped (next turn re-prefills). */
        fprintf(stderr, "jerry3: generation cancelled during prompt processing\n");
        s->kv_valid = false;
        s->kv_n = 0;
        res->cancelled = true;
        res->n_prompt_tokens = n_prompt;
        res->n_generated = 0;
        res->t_prefill_ms = now_ms() - t_prefill0;
        free(toks);
        if (own_smpl) {
            llama_sampler_free(smpl);
        }
        if (filter_debug_log) {
            llama_log_set(prev_log_cb, prev_log_ud);
        }
        return 0;
    }
    if (prc != 0) {
        fprintf(stderr, "jerry3: session decode failed on prompt batch\n");
        free(toks);
        if (own_smpl) {
            llama_sampler_free(smpl);
        }
        if (filter_debug_log) {
            llama_log_set(prev_log_cb, prev_log_ud);
        }
        return 1;
    }
    llama_batch batch;
    /* Decode room: native path is bounded by n_ctx; cross-KV keeps only the
     * native positions in main KV cells (hippocampus + salience spans), so
     * generated tokens are decoded natively into whatever cells remain. */
    int32_t room = (int32_t) (s->n_ctx - (uint32_t) (prefix + n_prompt));
    if (n_predict <= 0 || n_predict > room) {
        n_predict = room; /* unlimited = until EOG/stop or context full */
    }
    res->t_prefill_ms = now_ms() - t_prefill0;
    res->n_prompt_tokens = n_prompt;
    fprintf(stderr,
            "jerry3: prefill: prompt=%d reuse=%d prefilled=%d prefix=%d hippo=%d kv_n=%d decode_room=%d ms=%.1f pp_tok_s=%.1f\n",
            (int) n_prompt, (int) reuse, (int) (n_prompt - reuse), (int) prefix,
            (int) s->cls_prefix_toks_len, (int) s->kv_n, (int) room,
            res->t_prefill_ms,
            res->t_prefill_ms > 0.0 ? (double) (n_prompt - reuse) * 1000.0 / res->t_prefill_ms : 0.0);

    /* No emotion probe during/after prefill (capture is decode-only).
     * The neutral baseline is captured on the first decoded token instead
     * of the last prompt token; steering stays pending until then. */

    size_t max_stop_len = 0;
    if (gp->stops) {
        for (size_t i = 0; gp->stops[i]; ++i) {
            const size_t l = strlen(gp->stops[i]);
            if (l > max_stop_len) max_stop_len = l;
        }
    }

    j3_buf_t hold;
    j3_buf_init(&hold);
    bool stop_hit = false;
    int32_t generated = 0;
    int32_t * gen_ids = NULL;
    int32_t gen_cap = 0;
    double t_decode = 0.0;
    int rc = 0;
    /* Decode-free probe (env JERRY3_DECODE_PROBE=1, default off): per-token
     * sample / decode-return / llama_synchronize split + process CPU time,
     * flushed per token. Measures true completion vs async return and CPU
     * headroom available to inflight KV translation workers. */
    const int dprobe = getenv("JERRY3_DECODE_PROBE") && getenv("JERRY3_DECODE_PROBE")[0] == '1';
    FILE * dprobe_f = NULL; double dprobe_prev = 0.0;
    struct rusage dprobe_ru0; memset(&dprobe_ru0, 0, sizeof(dprobe_ru0));
    if (dprobe) {
        const char * dp = getenv("JERRY3_DECODE_PROBE_LOG");
        dprobe_f = dp && dp[0] ? fopen(dp, "a") : stderr;
        if (!dprobe_f) dprobe_f = stderr;
        getrusage(RUSAGE_SELF, &dprobe_ru0);
        fprintf(dprobe_f, "dprobe begin n_prompt=%d n_predict=%d\n", (int) n_prompt, (int) n_predict);
        fflush(dprobe_f);
    }

    while (generated < n_predict) {
        /* Esc = stop everything: the cancel poll sits at the token boundary,
         * before the next sample/decode, so the stop is immediate once the
         * in-flight decode returns. */
        if (gp->should_stop && gp->should_stop(gp->ud)) {
            fprintf(stderr, "jerry3: generation cancelled after %d tokens\n",
                    (int) generated);
            res->cancelled = true;
            break;
        }
        const double dprobe_t0 = dprobe ? now_ms() : 0.0;
        llama_token id = llama_sampler_sample(smpl, s->ctx, -1);
        const double dprobe_t1 = dprobe ? now_ms() : 0.0;
        if (llama_vocab_is_eog(s->vocab, id)) {
            break;
        }
        char piece[1024];
        /* special=true reconstructs control tokens such as <function, <param,
         * </think>, <|im_end|> in MiniCPM5's vocab (needed for tool-call parsing and
         * stop detection). Raw PoC generation keeps special=false above. */
        const int32_t n = llama_token_to_piece(s->vocab, id, piece,
                                               (int32_t) sizeof(piece), 0, true);
        generated++;
        if (n > 0) {
            if (j3_buf_append(&hold, piece, (size_t) n) != 0) {
                fprintf(stderr, "jerry3: out of memory\n");
                rc = 1;
                break;
            }
            size_t best = (size_t) -1;
            if (gp->stops) {
                for (size_t i = 0; gp->stops[i]; ++i) {
                    const char * st = gp->stops[i];
                    const size_t sl = strlen(st);
                    if (sl == 0 || hold.len < sl) continue;
                    const size_t p = find_sub(hold.data, hold.len, st, sl);
                    if (p != (size_t) -1 && (best == (size_t) -1 || p < best)) {
                        best = p;
                    }
                }
            }
            if (best != (size_t) -1) {
                if (best > 0 && gp->on_piece) {
                    gp->on_piece(hold.data, (int32_t) best, gp->ud);
                }
                stop_hit = true;
                hold.len = 0;
                if (hold.data) hold.data[0] = '\0';
            } else if (max_stop_len > 1) {
                size_t keep = 0;
                if (gp->stops) {
                    for (size_t i = 0; gp->stops[i]; ++i) {
                        const char * st = gp->stops[i];
                        const size_t sl = strlen(st);
                        if (sl <= 1) continue;
                        const size_t lim = (sl - 1 < hold.len) ? sl - 1 : hold.len;
                        for (size_t k = lim; k > keep; --k) {
                            if (memcmp(hold.data + hold.len - k, st, k) == 0) {
                                keep = k;
                                break;
                            }
                        }
                    }
                }
                if (hold.len > keep) {
                    const size_t emit = hold.len - keep;
                    if (gp->on_piece) {
                        gp->on_piece(hold.data, (int32_t) emit, gp->ud);
                    }
                    memmove(hold.data, hold.data + emit, hold.len - emit);
                    hold.len -= emit;
                    hold.data[hold.len] = '\0';
                }
            } else {
                if (gp->on_piece) {
                    gp->on_piece(hold.data, (int32_t) hold.len, gp->ud);
                }
                hold.len = 0;
                if (hold.data) hold.data[0] = '\0';
            }
        }
        if (stop_hit) {
            break;
        }

        if (generated > gen_cap) {
            const int32_t ncap = gen_cap ? gen_cap * 2 : 256;
            int32_t * nb = (int32_t *) realloc(gen_ids, (size_t) ncap * sizeof(*nb));
            if (nb) {
                gen_ids = nb;
                gen_cap = ncap;
            }
        }
        if (gen_ids && generated <= gen_cap) {
            gen_ids[generated - 1] = id;
        }
        const double td0 = now_ms();
        batch = llama_batch_get_one(&id, 1);
        if (llama_decode(s->ctx, batch) != 0) {
            fprintf(stderr, "\njerry3: session decode failed at generated token %d\n",
                    (int) generated);
            rc = 1;
            break;
        }
        t_decode += now_ms() - td0;
        if (dprobe) {
            const double dprobe_t2 = now_ms();
            llama_synchronize(s->ctx);
            const double dprobe_t3 = now_ms();
            fprintf(dprobe_f,
                "dprobe tok=%d period_ms=%.2f sample_ms=%.2f decode_ret_ms=%.2f sync_ms=%.2f\n",
                (int) generated,
                dprobe_prev > 0.0 ? dprobe_t0 - dprobe_prev : 0.0,
                dprobe_t1 - dprobe_t0, dprobe_t2 - td0, dprobe_t3 - dprobe_t2);
            fflush(dprobe_f);
            dprobe_prev = dprobe_t0;
        }

        /* W16: after this token's decode, fetch the band residuals and score the
         * 24 emotion states (delta = snap - snap_base); stride skips tokens. */
        if (s->probe_on) {
            s->probe_tick++;
            if (!s->baseline_ready || s->probe_stride <= 1 ||
                (s->probe_tick % s->probe_stride) == 0) {
                probe_after_eval(s, gp);
            }
        }
    }

    if (dprobe) {
        struct rusage ru1; getrusage(RUSAGE_SELF, &ru1);
        const double cpu_ms =
            (ru1.ru_utime.tv_sec - dprobe_ru0.ru_utime.tv_sec) * 1e3 +
            (ru1.ru_utime.tv_usec - dprobe_ru0.ru_utime.tv_usec) / 1e3 +
            (ru1.ru_stime.tv_sec - dprobe_ru0.ru_stime.tv_sec) * 1e3 +
            (ru1.ru_stime.tv_usec - dprobe_ru0.ru_stime.tv_usec) / 1e3;
        fprintf(dprobe_f, "dprobe end generated=%d decode_ms=%.1f cpu_ms=%.1f cpu_per_tok_ms=%.2f\n",
                (int) generated, t_decode, cpu_ms,
                generated > 0 ? cpu_ms / generated : 0.0);
        fflush(dprobe_f);
        if (dprobe_f != stderr) fclose(dprobe_f);
    }
    if (s->probe_on && s->last_dirty) {
        probe_emit(s, gp, true);
    }
    /* A cancelled generation drops its withheld tail (it is a stop-tag
     * prefix, not text) instead of flushing it as output. */
    if (!stop_hit && !res->cancelled && rc == 0 && hold.len > 0 && gp->on_piece) {
        gp->on_piece(hold.data, (int32_t) hold.len, gp->ud);
    }
    j3_buf_free(&hold);
    /* Record the sequence now resident in KV for next-turn reuse. Only
     * tokens actually decoded: prompt + generated ids fed back in.
     * gen_ids holds generated-1 entries when the last sampled token was
     * EOG/stop (not decoded); when generation hit n_predict every sampled
     * token was decoded except possibly the final one. Trim to the count
     * llama reports in KV to stay exact. */
    {
        const int32_t kv_total = (int32_t) llama_memory_seq_pos_max(
            llama_get_memory(s->ctx), 0) + 1;
        int32_t seq_n = kv_total - (use_crosskv ? xpos_base : prefix);
        if (seq_n > n_prompt + generated) seq_n = n_prompt + generated;
        if (rc == 0 && seq_n >= n_prompt) {
            int32_t * nt = (int32_t *) realloc(
                s->kv_toks, (size_t) (seq_n > 0 ? seq_n : 1) * sizeof(*nt));
            if (nt) {
                s->kv_toks = nt;
                memcpy(nt, toks, (size_t) n_prompt * sizeof(*nt));
                const int32_t gn = seq_n - n_prompt;
                if (gn > 0 && gen_ids) {
                    memcpy(nt + n_prompt, gen_ids, (size_t) gn * sizeof(*nt));
                }
                s->kv_n = seq_n;
                s->kv_prefix_len = prefix;
                s->kv_gen = s->cls_prefix_gen;
                s->kv_valid = true;
            } else {
                s->kv_valid = false;
            }
        } else {
            s->kv_valid = false;
            s->kv_n = 0;
        }
    }
    free(gen_ids);
    free(toks);
    if (own_smpl) {
        llama_sampler_free(smpl);
    }
    if (filter_debug_log) {
        llama_log_set(prev_log_cb, prev_log_ud);
    }

    res->n_generated = generated;
    res->t_decode_ms = t_decode;
    return rc;
}

int jerry_llm_session_geometry(const struct jerry_llm_session * s,
                               uint32_t * vocab_size, uint32_t * num_layers,
                               uint32_t * embedding_length, uint32_t * context_tokens) {
    if (!s || !s->model) {
        return 1;
    }
    if (vocab_size) {
        *vocab_size = (uint32_t) llama_vocab_n_tokens(s->vocab);
    }
    if (num_layers) {
        *num_layers = (uint32_t) llama_model_n_layer(s->model);
    }
    if (embedding_length) {
        *embedding_length = (uint32_t) llama_model_n_embd(s->model);
    }
    if (context_tokens) {
        *context_tokens = s->n_ctx;
    }
    return 0;
}

/* ---- W21 CLS-v2 memory tokenizer seam ---------------------------------- */

/* memory_tokenizer_t.tokenize: llama_tokenize with add_special=false (the CLS
 * register stores content tokens, not a BOS-prefixed prompt) and
 * parse_special=true. Returns 0 and a malloc'd int32_t array. */
static int llm_mem_tokenize(void * ud, const char * text, size_t len,
                            int32_t ** out_tokens, size_t * out_n) {
    struct jerry_llm_session * s = (struct jerry_llm_session *) ud;
    if (!out_tokens || !out_n) {
        return -1;
    }
    *out_tokens = NULL;
    *out_n = 0;
    if (!s || !s->vocab) {
        return -1;
    }
    if (!text || len == 0) {
        return 0;
    }
    if (len > (size_t) INT32_MAX) {
        return -1;
    }
    /* Query-only call (cap 0): negative return is the required token count. */
    int32_t need = llama_tokenize(s->vocab, text, (int32_t) len, NULL, 0,
                                  /*add_special*/ false, /*parse_special*/ true);
    if (need == INT32_MIN) {
        return -1;
    }
    if (need < 0) {
        need = -need;
    }
    if (need == 0) {
        return 0;
    }
    int32_t * toks = (int32_t *) malloc((size_t) need * sizeof(*toks));
    if (!toks) {
        return -1;
    }
    const int32_t n = llama_tokenize(s->vocab, text, (int32_t) len,
                                     (llama_token *) toks, need,
                                     /*add_special*/ false, /*parse_special*/ true);
    if (n <= 0 || n > need) {
        free(toks);
        return n == 0 ? 0 : -1;
    }
    *out_tokens = toks;
    *out_n = (size_t) n;
    return 0;
}

/* memory_tokenizer_t.detokenize: concatenate llama_token_to_piece(special=true)
 * into a malloc'd NUL-terminated buffer. */
static int llm_mem_detokenize(void * ud, const int32_t * tokens, size_t n,
                              char ** out_text, size_t * out_len) {
    struct jerry_llm_session * s = (struct jerry_llm_session *) ud;
    if (!out_text || !out_len) {
        return -1;
    }
    *out_text = NULL;
    *out_len = 0;
    if (!s || !s->vocab) {
        return -1;
    }
    j3_buf_t buf;
    j3_buf_init(&buf);
    for (size_t i = 0; i < n; ++i) {
        char piece[64];
        int32_t np = llama_token_to_piece(s->vocab, (llama_token) tokens[i],
                                          piece, (int32_t) sizeof(piece), 0, true);
        if (np < 0) {
            const int32_t need = -np;
            char * big = (char *) malloc((size_t) need);
            if (!big) {
                j3_buf_free(&buf);
                return -1;
            }
            np = llama_token_to_piece(s->vocab, (llama_token) tokens[i],
                                      big, need, 0, true);
            if (np < 0) {
                free(big);
                j3_buf_free(&buf);
                return -1;
            }
            const int rc = np > 0 ? j3_buf_append(&buf, big, (size_t) np) : 0;
            free(big);
            if (rc != 0) {
                j3_buf_free(&buf);
                return -1;
            }
        } else if (np > 0) {
            if (j3_buf_append(&buf, piece, (size_t) np) != 0) {
                j3_buf_free(&buf);
                return -1;
            }
        }
    }
    if (!buf.data) {
        char * empty = j3_strdup("");
        if (!empty) {
            j3_buf_free(&buf);
            return -1;
        }
        *out_text = empty;
        *out_len = 0;
        return 0;
    }
    *out_text = buf.data;
    *out_len = buf.len;
    return 0;
}

void jerry_llm_session_memory_tokenizer(struct jerry_llm_session * s,
                                        memory_tokenizer_t * out) {
    if (!out) {
        return;
    }
    memset(out, 0, sizeof(*out));
    out->tokenize = llm_mem_tokenize;
    out->detokenize = llm_mem_detokenize;
    out->ud = s;
}

int jerry_llm_session_token_count(struct jerry_llm_session * s, const char * text) {
    if (!s || !s->vocab || !text) {
        return -1;
    }
    const size_t len = strlen(text);
    if (len > (size_t) INT32_MAX) {
        return -1;
    }
    /* Query-only call (cap 0): negative return is the required token count.
     * add_special=true matches the agent's rendered-prompt tokenization. */
    int32_t n = llama_tokenize(s->vocab, text, (int32_t) len, NULL, 0,
                               /*add_special*/ true, /*parse_special*/ true);
    if (n == INT32_MIN) {
        return -1;
    }
    if (n < 0) {
        n = -n;
    }
    return (int) n;
}

/* ---- W26 CLS-v2 bridge: fork tools/clsv2 backend over the session ------- */

int jerry_llm_session_cls_bridge_open(struct jerry_llm_session * s) {
    if (!s || !s->model || !s->ctx) {
        return 1;
    }
    if (s->cls_bridge) {
        return 0;
    }
    /* chunk 256 == the CLS route window (chunk_size); the bridge clamps it to
     * min(n_batch, n_ubatch) of the session context. */
    s->cls_bridge = jerry_cls_bridge_open(s->model, s->ctx, 256);
    if (!s->cls_bridge) {
        return 1;
    }
    return 0;
}

void jerry_llm_session_cls_bridge_close(struct jerry_llm_session * s) {
    if (!s || !s->cls_bridge) {
        return;
    }
    jerry_cls_bridge_close(s->cls_bridge);
    s->cls_bridge = NULL;
}

int jerry_llm_session_cls_backend(struct jerry_llm_session * s, clsv2_backend_t * out) {
    if (!out) {
        return 1;
    }
    memset(out, 0, sizeof(*out));
    if (!s || !s->cls_bridge) {
        return 1;
    }
    return jerry_cls_bridge_backend(s->cls_bridge, out) == 0 ? 0 : 1;
}

/* ---- W26 stage 3: dual NPU-forward / GPU-backward TTT ------------------- */

int jerry_llm_session_cls_gputtt(struct jerry_llm_session * s, const char * text) {
    if (!s || !s->ctx || !s->model || !s->vocab || !s->cls_tap || !s->cls_bridge ||
        !text || !*text) {
        return -1;
    }
    const size_t len = strlen(text);
    if (len > (size_t) INT32_MAX) {
        return 1;
    }
    int32_t cap = 64;
    llama_token * toks = (llama_token *) malloc((size_t) cap * sizeof(*toks));
    if (!toks) {
        return 1;
    }
    int32_t n = llama_tokenize(s->vocab, text, (int32_t) len, toks, cap,
                               /*add_special*/ false, /*parse_special*/ true);
    if (n < 0) {
        cap = -n;
        llama_token * bigger = (llama_token *) realloc(toks, (size_t) cap * sizeof(*toks));
        if (!bigger) {
            free(toks);
            return 1;
        }
        toks = bigger;
        n = llama_tokenize(s->vocab, text, (int32_t) len, toks, cap,
                           /*add_special*/ false, /*parse_special*/ true);
    }
    if (n < 2) {
        free(toks);
        fprintf(stderr, "jerry3: cls gputtt: skipped (tokens=%d < 2)\n", (int) n);
        return 1;
    }

    int lo = J3_CLS_GPUTTT_DEFAULT_LAYER_LO;
    int hi = J3_CLS_GPUTTT_DEFAULT_LAYER_HI;
    const char * layers_env = getenv("JERRY3_CLS_GPUTTT_LAYERS");
    if (layers_env && *layers_env) {
        int a = lo, b = hi;
        if (sscanf(layers_env, "%d-%d", &a, &b) == 2) {
            lo = a;
            hi = b;
        }
    }
    int rank = J3_CLS_GPUTTT_DEFAULT_RANK;
    const char * rank_env = getenv("JERRY3_CLS_GPUTTT_RANK");
    if (rank_env && *rank_env) {
        const int r = atoi(rank_env);
        if (r > 0) {
            rank = r;
        }
    }
    float lr = J3_CLS_GPUTTT_DEFAULT_LR;
    const char * lr_env = getenv("JERRY3_CLS_GPUTTT_LR");
    if (lr_env && *lr_env) {
        const double v = atof(lr_env);
        if (v > 0.0) {
            lr = (float) v;
        }
    }
    const char * home = getenv("HOME");
    if (!home || !*home) {
        home = "/data/data/com.termux/files/home";
    }
    char slab_dir[1024];
    char out_path[1024];
    const char * slab_env = getenv("JERRY3_CLS_GPUTTT_SLAB_DIR");
    if (slab_env && *slab_env) {
        snprintf(slab_dir, sizeof(slab_dir), "%s", slab_env);
    } else {
        snprintf(slab_dir, sizeof(slab_dir), "%s/.jerry3/cls_slab", home);
    }
    const char * out_env = getenv("JERRY3_CLS_GPUTTT_LORA");
    if (out_env && *out_env) {
        snprintf(out_path, sizeof(out_path), "%s", out_env);
    } else {
        snprintf(out_path, sizeof(out_path), "%s/.jerry3/cls_lora.gguf", home);
    }

    /* W27: continual TTT — resume from the previous turn's exported LoRA when
     * it exists; gputtt falls back to fresh init if the file is corrupt. */
    const bool have_prev_lora = (access(out_path, R_OK) == 0);

    jerry_cls_gputtt_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.layer_lo = lo;
    cfg.layer_hi = hi;
    cfg.rank = rank;
    cfg.lr = lr;
    cfg.model_path = s->model_path;
    cfg.slab_dir = slab_dir;
    cfg.out_gguf_path = out_path;
    cfg.init_gguf_path = have_prev_lora ? out_path : NULL;

    jerry_cls_gputtt_stats_t st;
    memset(&st, 0, sizeof(st));
    const double t0 = now_ms();
    const int rc = jerry_cls_bridge_gputtt(s->cls_bridge, s->cls_tap, toks, (size_t) n,
                                           &cfg, &st);
    const double wall = now_ms() - t0;
    free(toks);
    if (rc != 0) {
        fprintf(stderr,
                "jerry3: cls gputtt: FAILED tokens=%d vk='%s' chunks=%d/%d hab=%d wall=%.1f ms\n",
                (int) n, st.vk_device, st.chunks_trained, st.chunks_total,
                st.chunks_habituated, wall);
        return 1;
    }
    if (st.init_resumed) {
        fprintf(stderr,
                "jerry3: cls gputtt: init=resume (tensors=%d projs=%d) prev_fro=%.6f"
                " fallback_projs=%d path=%s\n",
                st.init_tensors, st.init_projs, (double) st.init_max_fro_norm,
                st.init_fallback, out_path);
    } else {
        fprintf(stderr,
                "jerry3: cls gputtt: init=fresh (tensors=%d projs=%d) prev_fro=0.000000"
                " fallback_projs=%d path=%s\n",
                st.init_tensors, st.init_projs, st.init_fallback, out_path);
    }
    fprintf(stderr,
            "jerry3: cls gputtt: tokens=%d vk='%s' chunks=%d/%d hab=%d layers=%d tensors=%d"
            " rank=%d npu_fwd_ms=%.1f gpu_bwd_ms=%.1f wall_ms=%.1f overlap=%.2fx"
            " ssd_mb=%.2f loss=%.3f->%.3f max_fro=%.5f clamps=%d slab_left=%d"
            " lr=%.1e layers_cfg=%d-%d out=%s\n",
            (int) n, st.vk_device, st.chunks_trained, st.chunks_total,
            st.chunks_habituated, st.layers_adapted, st.tensors_adapted, st.rank,
            st.npu_fwd_ms, st.gpu_bwd_ms, st.wall_ms, st.overlap_ratio,
            st.ssd_mb_written, (double) st.first_loss, (double) st.last_loss,
            (double) st.max_fro_norm, st.trust_clamps, st.leftover_slabs,
            (double) lr, lo, hi, out_path);

    /* W30: keep the register output LoRA attached too (both in the adapter
     * array, scale 1.0). Load the new GPU-TTT adapter first so a failed load
     * leaves the previous adapter set intact. */
    void * new_lora = jerry_cls_lora_load(s->model, out_path);
    if (!new_lora) {
        fprintf(stderr, "jerry3: cls gputtt: LoRA attach failed: %s\n", out_path);
        return 1;
    }
    void * old_lora = s->cls_lora;
    s->cls_lora = new_lora;
    if (session_apply_loras(s) != 0) {
        s->cls_lora = old_lora;
        jerry_cls_lora_free(new_lora);
        fprintf(stderr, "jerry3: cls gputtt: LoRA attach failed (adapter set): %s\n", out_path);
        return 1;
    }
    if (old_lora) {
        jerry_cls_lora_free(old_lora);
    }
    s->cls_prefix_gen++;
    s->cls_prefix_valid = false;
    fprintf(stderr,
            "jerry3: cls gputtt: LoRA attached (llama_adapter_lora_init +"
            " llama_set_adapters_lora) path=%s total_ms=%.1f\n",
            out_path, now_ms() - t0);
    return 0;
}

/* ---- W30 register output-weight LoRA on the generation context --------- */

/* Replace the context's adapter array with s->cls_lora + s->reg_lora (both
 * scale 1.0). llama_set_adapters_lora takes the full list, so every change to
 * either adapter re-applies both. */
static int session_apply_loras(struct jerry_llm_session * s) {
    void * handles[2];
    float scales[2];
    size_t n = 0;
    if (s->cls_lora) {
        handles[n] = s->cls_lora;
        scales[n] = 1.0f;
        ++n;
    }
    if (s->reg_lora) {
        handles[n] = s->reg_lora;
        scales[n] = 1.0f;
        ++n;
    }
    const int rc = jerry_cls_lora_set(s->ctx, n ? handles : NULL, n ? scales : NULL, n);
    if (rc != 0) {
        fprintf(stderr, "jerry3: cls lora: adapter set apply failed (n=%zu)\n", n);
    }
    return rc;
}

static int ensure_home_jerry3_dir(const char * home, char * dir, size_t dir_cap) {
    const int n = snprintf(dir, dir_cap, "%s/.jerry3", home);
    if (n <= 0 || (size_t) n >= dir_cap) {
        return -1;
    }
    if (mkdir(dir, 0700) == 0 || errno == EEXIST) {
        return 0;
    }
    return -1;
}

/* ---- W34 model CLS targets ----------------------------------------------- */

int jerry_llm_session_cls_targets(struct jerry_llm_session * s,
                                  clsv2_target_spec_t ** out_specs, size_t * out_n) {
    if (out_specs) *out_specs = NULL;
    if (out_n) *out_n = 0;
    if (!s || !out_specs || !out_n || !s->model_path[0]) {
        return 1;
    }
    return jerry_cls_model_targets(s->model_path, out_specs, out_n) == 0 ? 0 : 1;
}

/* ---- W34 per-layer TTT on the register adapter array --------------------- */

int jerry_llm_session_cls_gputtt_adapters(struct jerry_llm_session * s, const char * text,
                                          clsv2_lora_adapter_t * adapters, size_t n,
                                          uint32_t rank, float lora_scale, float lr_scale,
                                          const float * neo_gate, size_t neo_gate_len,
                                          jerry_cls_gputtt_stats_t * out_stats) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!s || !s->ctx || !s->model || !s->vocab || !s->cls_tap || !s->cls_bridge ||
        !text || !*text || !adapters || n == 0 || rank == 0) {
        return 1;
    }
    const size_t len = strlen(text);
    if (len > (size_t) INT32_MAX) {
        return 1;
    }
    int32_t cap = 64;
    llama_token * toks = (llama_token *) malloc((size_t) cap * sizeof(*toks));
    if (!toks) {
        return 1;
    }
    int32_t nt = llama_tokenize(s->vocab, text, (int32_t) len, toks, cap, false, true);
    if (nt < 0) {
        cap = -nt;
        llama_token * bigger = (llama_token *) realloc(toks, (size_t) cap * sizeof(*toks));
        if (!bigger) {
            free(toks);
            return 1;
        }
        toks = bigger;
        nt = llama_tokenize(s->vocab, text, (int32_t) len, toks, cap, false, true);
    }
    if (nt < 2) {
        free(toks);
        fprintf(stderr, "jerry3: cls ttt: skipped (tokens=%d < 2)\n", (int) nt);
        return 1;
    }

    const char * home = getenv("HOME");
    if (!home || !*home) {
        home = "/data/data/com.termux/files/home";
    }
    char slab_dir[1024];
    const char * slab_env = getenv("JERRY3_CLS_GPUTTT_SLAB_DIR");
    if (slab_env && *slab_env) {
        snprintf(slab_dir, sizeof(slab_dir), "%s", slab_env);
    } else {
        snprintf(slab_dir, sizeof(slab_dir), "%s/.jerry3/cls_slab", home);
    }

    float lr = 3e-3f * (lr_scale > 0.0f ? lr_scale : 1.0f);
    const char * lr_env = getenv("JERRY3_CLS_TTT_LR");
    if (lr_env && *lr_env) {
        const double v = atof(lr_env);
        if (v > 0.0) lr = (float) v;
    }

    jerry_cls_gputtt_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.layer_lo = 0;
    cfg.layer_hi = (int) llama_model_n_layer(s->model) - 1;
    cfg.rank = (int) rank;
    cfg.lr = lr;
    cfg.model_path = s->model_path;
    cfg.slab_dir = slab_dir;
    cfg.lora_scale = lora_scale > 0.0f ? lora_scale : 1.0f;
    cfg.neo_gate = neo_gate;
    cfg.neo_gate_len = neo_gate_len;

    jerry_cls_gputtt_stats_t st;
    memset(&st, 0, sizeof(st));
    const double t0 = now_ms();
    const int rc = jerry_cls_bridge_gputtt_adapters(s->cls_bridge, s->cls_tap, toks,
                                                    (size_t) nt, &cfg, adapters, n, &st);
    const double wall = now_ms() - t0;
    free(toks);
    if (out_stats) *out_stats = st;
    if (rc != 0) {
        fprintf(stderr,
                "jerry3: cls ttt: FAILED tokens=%d rank=%u vk='%s' chunks=%d/%d hab=%d wall=%.1f ms\n",
                (int) nt, rank, st.vk_device, st.chunks_trained, st.chunks_total,
                st.chunks_habituated, wall);
        return 1;
    }
    fprintf(stderr,
            "jerry3: cls ttt: tokens=%d rank=%u targets=%zu vk='%s' chunks=%d/%d hab=%d"
            " npu_fwd_ms=%.1f gpu_bwd_ms=%.1f wall_ms=%.1f overlap=%.2fx"
            " loss=%.3f->%.3f prev_fro=%.5f max_fro=%.5f clamps=%d lr=%.1e\n",
            (int) nt, rank, n, st.vk_device, st.chunks_trained, st.chunks_total,
            st.chunks_habituated, st.npu_fwd_ms, st.gpu_bwd_ms, st.wall_ms,
            st.overlap_ratio, (double) st.first_loss, (double) st.last_loss,
            (double) st.init_max_fro_norm, (double) st.max_fro_norm,
            st.trust_clamps, (double) lr);
    return 0;
}

/* ---- W34 register neocortex LoRA attach (multi-target) ------------------- */

int jerry_llm_session_cls_attach_adapters(struct jerry_llm_session * s,
                                          const clsv2_target_spec_t * targets,
                                          const clsv2_lora_adapter_t * adapters,
                                          size_t n, uint32_t rank) {
    if (!s || !s->model || !s->ctx) {
        return 1;
    }
    if (!adapters || !targets || n == 0) {
        void * old = s->reg_lora;
        if (old || s->cls_lora) {
            s->reg_lora = NULL;
            if (session_apply_loras(s) != 0) {
                s->reg_lora = old;
                return 1;
            }
            if (old) {
                jerry_cls_lora_free(old);
            }
            s->cls_prefix_gen++;
            s->cls_prefix_valid = false;
        }
        if (s->reg_lora_state != 0) {
            s->reg_lora_state = 0;
            fprintf(stderr, "jerry3: cls neocortex lora: detached\n");
        }
        return 0;
    }
    if (rank == 0) {
        fprintf(stderr, "jerry3: cls neocortex lora: invalid rank 0\n");
        return 1;
    }
    const float lora_scale = clsv2_lora_scale(1.0f, rank);
    const char * home = getenv("HOME");
    if (!home || !*home) {
        home = "/data/data/com.termux/files/home";
    }
    char dir[1024];
    char path[1200];
    if (ensure_home_jerry3_dir(home, dir, sizeof(dir)) != 0 ||
        snprintf(path, sizeof(path), "%s/cls_neocortex_lora.gguf", dir) >= (int) sizeof(path)) {
        fprintf(stderr, "jerry3: cls neocortex lora: cannot prepare %s/.jerry3\n", home);
        return 1;
    }
    char arch[64];
    arch[0] = '\0';
    if (llama_model_meta_val_str(s->model, "general.architecture", arch,
                                 sizeof(arch)) <= 0 || !arch[0]) {
        snprintf(arch, sizeof(arch), "%s", "minicpm5_moe");
    }
    const double t_write0 = now_ms();
    if (jerry_cls_write_lora_gguf(path, arch, targets, adapters, n, rank, lora_scale) != 0) {
        fprintf(stderr, "jerry3: cls neocortex lora: write failed: %s\n", path);
        return 1;
    }
    const double t_load0 = now_ms();
    void * new_lora = jerry_cls_lora_load(s->model, path);
    const double t_apply0 = now_ms();
    if (!new_lora) {
        fprintf(stderr, "jerry3: cls neocortex lora: attach skipped (llama_adapter_lora_init failed): %s\n",
                path);
        return 1;
    }
    void * old = s->reg_lora;
    s->reg_lora = new_lora;
    if (session_apply_loras(s) != 0) {
        s->reg_lora = old;
        jerry_cls_lora_free(new_lora);
        return 1;
    }
    if (old) {
        jerry_cls_lora_free(old);
    }
    s->reg_lora_state = 1;
    s->cls_prefix_gen++;
    s->cls_prefix_valid = false;
    fprintf(stderr,
            "jerry3: cls neocortex lora: attached targets=%zu rank=%u scale=%.4f alpha=%.3f path=%s"
            " write_ms=%.1f load_ms=%.1f apply_ms=%.1f\n",
            n, rank, (double) lora_scale, (double) rank * lora_scale, path,
            t_load0 - t_write0, t_apply0 - t_load0, now_ms() - t_apply0);
    return 0;
}

/* ---- W34 hippocampus KV prefix (CLS materialize step) -------------------- */

int32_t jerry_llm_session_cls_prefix_slot(struct jerry_llm_session * s) {
    return (s && s->cls_prefix_valid) ? s->cls_prefix_len : 0;
}

int jerry_llm_session_cls_prefix(struct jerry_llm_session * s,
                                 const int32_t * tokens, int32_t n,
                                 uint64_t version) {
    if (!s || !s->ctx) {
        return 1;
    }
    if (n < 0 || (n > 0 && !tokens)) {
        return 1;
    }
    if ((uint32_t) n >= s->n_ctx) {
        fprintf(stderr, "jerry3: cls prefix: hippo_tokens=%d does not fit n_ctx=%u\n",
                (int) n, (unsigned) s->n_ctx);
        return 1;
    }
    /* Stable-prefix policy (prefill-reuse fix).
     *
     * The bug: hippocampus repacks on every ingest (assistant + tool result
     * each tool step). Once it is full (4096), a critical diff displaces up
     * to half the base, so the common prefix with the cached snapshot drops
     * to ~2048 and pending = n - common ~= 2048 >= refresh(512) on EVERY
     * step. The old code then rematerialized: seq_rm(0,0,-1) + kv_valid=
     * false, so the next generation re-prefilled hippo(4096) + the whole
     * prompt (~10k tokens = ~20 LES ubatches, ~5GiB expert reads each,
     * ~40s) instead of only the new tool result.
     *
     * Fix: the prefix occupies a FIXED reserved slot [0, cls_prefix_len)
     * (hippo length rounded up to 512 at first materialize); the prompt
     * always starts at cls_prefix_len. Hippo changes after that NEVER clear
     * prompt KV:
     *   - small changed suffix (< JERRY3_CLS_PREFIX_REFRESH_TOKENS, default
     *     512) that fits the slot: rewritten in place at its positions;
     *     prompt KV (positions >= slot) is untouched. Future tokens attend
     *     the updated prefix; already-decoded prompt KV is a snapshot, the
     *     same semantics the old keep-cached path already had.
     *   - large change / slot overflow: deferred (snapshot kept). The
     *     newest turns are in the prompt window anyway; the snapshot is
     *     refreshed on adapter change, session restart, or sleep.
     *   - full rematerialize (clears KV) only on adapter-gen change, first
     *     materialize, or while prompt KV is still small (<2048 tokens,
     *     re-prefill cheap) so early-session hippo growth is not frozen.
     * JERRY3_CLS_PREFIX_REFRESH_TOKENS=100000 forces in-place updates of any
     * size (still no prompt clear, if it fits the slot). */
    { const char * cx = getenv("JERRY3_CROSSKV");
      if (!(cx && cx[0] == '0')) {
        /* Cross-KV default: do not materialize hippo KV here (waste: it was
         * built then cleared). Record tokens only; reader encodes hippo as
         * prefix context in jerry_crosskv_prefill. Short native prompts
         * materialize on demand in generate. */
        const bool hippo_unchanged = s->cls_prefix_valid &&
            s->cls_prefix_toks_len == n &&
            (n == 0 || (s->cls_prefix_toks &&
                        memcmp(s->cls_prefix_toks, tokens,
                               (size_t) n * sizeof(*tokens)) == 0));
        int32_t * nt = (int32_t *) realloc(s->cls_prefix_toks,
                                           (size_t) (n > 0 ? n : 1) * sizeof(*nt));
        if (nt) { s->cls_prefix_toks = nt;
                  if (n > 0) memcpy(nt, tokens, (size_t) n * sizeof(*nt)); }
        s->cls_prefix_len = n;
        s->cls_prefix_toks_len = n;
        s->cls_prefix_version = version;
        s->cls_prefix_gen_done = s->cls_prefix_gen;
        s->cls_prefix_valid = true;
        /* right-aligned hippo layout: hippocampus changes no longer shift prompt
         * positions, so the prompt KV prefix stays valid across hippo updates. */
        (void) hippo_unchanged;
        fprintf(stderr, "jerry3: cls prefix: deferred hippo_tokens=%d (main-native prefix)\n", (int) n);
        return 0;
      } }
    long refresh = 512;
    const char * er = getenv("JERRY3_CLS_PREFIX_REFRESH_TOKENS");
    if (er && *er) {
        const long v = strtol(er, NULL, 10);
        if (v >= 0) refresh = v;
    }
    if (s->cls_prefix_valid && s->cls_prefix_gen_done == s->cls_prefix_gen) {
        int32_t common = 0;
        if (s->cls_prefix_toks) {
            const int32_t lim = s->cls_prefix_toks_len < n
                ? s->cls_prefix_toks_len : n;
            while (common < lim && s->cls_prefix_toks[common] == tokens[common]) {
                common++;
            }
        }
        const int32_t changed = n - common;
        const int32_t removed = s->cls_prefix_toks_len - common;
        if (changed == 0 && removed == 0) {
            return 0;
        }
        const bool prompt_small = !s->kv_valid || s->kv_n < 2048;
        if (!prompt_small && n <= s->cls_prefix_len && changed < refresh) {
            /* In-place suffix update inside the reserved slot. */
            const double t0 = now_ms();
            llama_memory_t mem = llama_get_memory(s->ctx);
            /* seq_rm range is inclusive: [common, slot-1], prompt at slot
             * and beyond is untouched. */
            llama_memory_seq_rm(mem, 0, (llama_pos) common,
                                (llama_pos) (s->cls_prefix_len - 1));
            /* Rewrite suffix + re-pad [n, slot): positions stay
             * consecutive through slot-1, prompt KV at >= slot intact.
             * Runs even when changed==0 (pure shrink: all pads). */
            if (decode_cls_prefix_slot(s, tokens + common, changed,
                                       common, s->cls_prefix_len) != 0) {
                fprintf(stderr,
                        "jerry3: cls prefix: in-place update decode failed "
                        "common=%d changed=%d; keeping snapshot\n",
                        (int) common, (int) changed);
                s->cls_prefix_valid = false;
                return 1;
            }
            int32_t * nt = (int32_t *) realloc(
                s->cls_prefix_toks, (size_t) (n > 0 ? n : 1) * sizeof(*nt));
            if (nt) {
                s->cls_prefix_toks = nt;
                if (n > 0) memcpy(nt, tokens, (size_t) n * sizeof(*nt));
                s->cls_prefix_toks_len = n;
            }
            s->cls_prefix_version = version;
            fprintf(stderr,
                    "jerry3: cls prefix: in-place update common=%d changed=%d "
                    "hippo=%d slot=%d prompt_kv_preserved=%d ms=%.1f\n",
                    (int) common, (int) changed, (int) n,
                    (int) s->cls_prefix_len, (int) s->kv_n, now_ms() - t0);
            return 0;
        }
        if (!prompt_small) {
            fprintf(stderr,
                    "jerry3: cls prefix: keeping snapshot hippo=%d slot=%d "
                    "(changed=%d removed=%d refresh_at=%ld, prompt_kv=%d "
                    "preserved; refresh on adapter change/restart/sleep)\n",
                    (int) s->cls_prefix_toks_len, (int) s->cls_prefix_len,
                    (int) changed, (int) removed, refresh, (int) s->kv_n);
            return 0;
        }
        fprintf(stderr,
                "jerry3: cls prefix: rematerializing (prompt_kv=%d small) "
                "changed=%d hippo=%d\n",
                (int) s->kv_n, (int) changed, (int) n);
    }
    const double t0 = now_ms();
    llama_memory_t mem = llama_get_memory(s->ctx);
    llama_memory_seq_rm(mem, 0, 0, -1); /* seq 0 only; seq 1 is CLS scratch */
    s->kv_valid = false;
    s->kv_n = 0;
    /* Reserved slot: round up to 512 so small hippo growth fits in place
     * without moving the prompt start. The gap [n, slot) is pad-filled
     * in the same decode: KV positions must be consecutive, an
     * unmaterialized gap makes the prompt batch at pos=slot fail. */
    const int32_t slot = n > 0 ? ((n + 511) / 512) * 512 : 0;
    if (slot > 0 && decode_cls_prefix_slot(s, tokens, n, 0, slot) != 0) {
        fprintf(stderr, "jerry3: cls prefix: llama_decode failed hippo=%d\n",
                (int) n);
        s->cls_prefix_valid = false;
        return 1;
    }
    {
        int32_t * nt = (int32_t *) realloc(s->cls_prefix_toks,
                                           (size_t) (n > 0 ? n : 1) * sizeof(*nt));
        if (nt) {
            s->cls_prefix_toks = nt;
            if (n > 0) memcpy(nt, tokens, (size_t) n * sizeof(*nt));
        }
    }
    s->cls_prefix_len = slot;
    s->cls_prefix_toks_len = n;
    s->cls_prefix_version = version;
    s->cls_prefix_gen_done = s->cls_prefix_gen;
    s->cls_prefix_valid = true;
    fprintf(stderr,
            "jerry3: cls prefix: materialized hippo_tokens=%d slot=%d pads=%d "
            "version=%llu ms=%.1f\n",
            (int) n, (int) s->cls_prefix_len,
            (int) (s->cls_prefix_len - n),
            (unsigned long long) version, now_ms() - t0);
    return 0;
}
