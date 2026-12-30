#include "llama-clsv2.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

/* W27: temporarily enable per-token hidden states (llama_get_embeddings_ith)
 * on the session context, only for decodes that need them (Stage-2 TTT and the
 * adapter-applied query). The context is created with embeddings=false so
 * ordinary decodes/generation keep last-token-only logits; enabling here makes
 * llama_decode require batch.logits=1 on every token and grows the output
 * buffer to n_outputs*n_vocab*4 (up to ~134 MB at 256 rows, kept allocated by
 * llama_context::output_reserve). The destructor restores embeddings=false. */
struct ScopedContextEmbeddings {
    llama_context * ctx = nullptr;
    bool active = false;
    explicit ScopedContextEmbeddings(llama_context * c) : ctx(c) {}
    void enable() {
        if (ctx && !active) {
            llama_set_embeddings(ctx, true);
            active = true;
        }
    }
    ~ScopedContextEmbeddings() {
        if (ctx && active) llama_set_embeddings(ctx, false);
    }
};

/* CLS scratch sequence: ingest salience / hidden-mean / TTT forwards must
 * never touch sequence 0, which holds the generation CLS prefix + prompt KV
 * reuse cache. Contexts are created with n_seq_max=2 + kv_unified (see
 * llm_jerry.c); fall back to 0 only for single-sequence contexts (CLI tools),
 * where there is no generation cache to protect. The guard clears the
 * scratch sequence on entry and exit, freeing unified KV cells. */
static llama_seq_id cls_scratch_seq(llama_context * ctx) {
    return (ctx && llama_n_seq_max(ctx) > 1) ? 1 : 0;
}
struct ScopedScratchSeq {
    llama_context * ctx = nullptr;
    llama_seq_id seq = 0;
    explicit ScopedScratchSeq(llama_context * c) : ctx(c), seq(cls_scratch_seq(c)) {
        if (ctx) llama_memory_seq_rm(llama_get_memory(ctx), seq, 0, -1);
    }
    ~ScopedScratchSeq() {
        if (ctx) llama_memory_seq_rm(llama_get_memory(ctx), seq, 0, -1);
    }
};

llama_clsv2_bridge::llama_clsv2_bridge(llama_model * m, llama_context * c, int32_t chunk_sz)
    : model(m), ctx(c), vocab(m ? llama_model_get_vocab(m) : nullptr) {
    n_vocab = vocab ? llama_vocab_n_tokens(vocab) : 0;
    n_embd  = model ? llama_model_n_embd(model) : 0;
    int32_t nb = c ? (int32_t)llama_n_batch(c) : 256;
    int32_t nu = c ? (int32_t)llama_n_ubatch(c) : 256;
    int32_t cap = std::min(nb, nu);
    if (cap < 1) cap = 1;
    chunk_size = std::max(1, std::min(chunk_sz, cap));

    memset(&output_target, 0, sizeof(output_target));
    snprintf(output_target.name, sizeof(output_target.name), "output.weight");
    output_target.d_in  = (n_embd > 0) ? (uint32_t)n_embd : 0u;
    output_target.d_out = (n_vocab > 0) ? (uint32_t)n_vocab : 0u;
    memset(&active_adapter, 0, sizeof(active_adapter));
    has_active_adapter = false;
}

llama_clsv2_bridge::~llama_clsv2_bridge() {
    if (has_active_adapter) {
        clsv2_lora_free(&active_adapter);
        has_active_adapter = false;
    }
}

static int bridge_eval_salience(void * user_ctx,
                                const int32_t * tokens,
                                size_t len,
                                const clsv2_salience_config_t * scfg,
                                clsv2_salience_step_t * out_steps) {
    auto * br = static_cast<llama_clsv2_bridge *>(user_ctx);
    if (!br || !br->ctx || !tokens || !out_steps || len == 0 || br->n_vocab <= 0) {
        return -1;
    }

    br->hidden_cache_valid = false;
    const size_t csz = (size_t)std::max(1, br->chunk_size);
    llama_memory_t mem = llama_get_memory(br->ctx);
    ScopedScratchSeq scratch(br->ctx);

    for (size_t start = 0; start < len; start += csz) {
        size_t n = std::min(csz, len - start);
        llama_memory_seq_rm(mem, scratch.seq, 0, -1);

        llama_batch batch = llama_batch_init((int32_t)n, 0, 1);
        for (size_t i = 0; i < n; ++i) {
            batch.token[i]     = (llama_token)tokens[start + i];
            batch.pos[i]       = (llama_pos)i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = scratch.seq;
            batch.logits[i]    = 1;
        }
        batch.n_tokens = (int32_t)n;

        int rc = llama_decode(br->ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            fprintf(stderr, "[llama-clsv2] eval_salience llama_decode failed rc=%d at pos=%zu n=%zu\n",
                    rc, start, n);
            return -1;
        }

        for (size_t i = 0; i < n; ++i) {
            const float * logits = llama_get_logits_ith(br->ctx, (int32_t)i);
            if (!logits) {
                memset(&out_steps[start + i], 0, sizeof(clsv2_salience_step_t));
                continue;
            }
            size_t t_next = start + i + 1;
            int32_t target = (t_next < len) ? tokens[t_next] : tokens[start + i];
            clsv2_salience_from_logits_row(
                logits, (size_t)br->n_vocab, target, scfg, &out_steps[start + i]);
        }
    }

    return 0;
}

static int bridge_ttt_step(void * user_ctx,
                           const int32_t * chunk_tokens,
                           size_t chunk_len,
                           clsv2_lora_adapter_t * adapters,
                           size_t num_targets,
                           float eff_lr,
                           float lora_scale,
                           float weight_decay,
                           float grad_clip,
                           float * out_loss,
                           const float * w_chunk_opt) {
    auto * br = static_cast<llama_clsv2_bridge *>(user_ctx);
    if (!br || !br->ctx || !chunk_tokens || !adapters || num_targets < 1 ||
        chunk_len < 2 || br->n_embd <= 0 || br->n_vocab <= 0) {
        return -1;
    }

    clsv2_lora_adapter_t * ad = &adapters[0];
    const size_t V = (size_t)br->n_vocab;
    if ((uint32_t) ad->d_in != (uint32_t) br->n_embd ||
        (uint32_t) ad->d_out != (uint32_t) br->n_vocab) {
        fprintf(stderr, "[llama-clsv2] ttt_step: adapter shape d_in=%u d_out=%u does not match "
                "output target n_embd=%d n_vocab=%d\n",
                ad->d_in, ad->d_out, (int) br->n_embd, (int) br->n_vocab);
        return -1;
    }
    const size_t na = (size_t)ad->rank * (size_t)ad->d_in;
    const size_t nb = (size_t)ad->d_out * (size_t)ad->rank;
    const size_t n_pred = chunk_len - 1;
    const float inv_n = 1.0f / (float)n_pred;
    /* W28 (A4): per-token w_chunk gate (neo_gate[cs+1 : ce]) aligned to predicted
     * tokens chunk[1..]; normalized by max(1, sum w). NULL keeps uniform 1/n_pred. */
    const bool use_w_chunk = (w_chunk_opt != NULL);
    float w_denom = 1.0f;
    if (use_w_chunk) {
        float w_min = w_chunk_opt[0], w_max = w_chunk_opt[0], w_sum = 0.0f;
        for (size_t i = 0; i < n_pred; ++i) {
            const float v = w_chunk_opt[i];
            w_sum += v;
            if (v < w_min) w_min = v;
            if (v > w_max) w_max = v;
        }
        w_denom = (w_sum > 1.0f) ? w_sum : 1.0f;
        fprintf(stderr, "[llama-clsv2] ttt_step: w_chunk n=%zu min=%.4f max=%.4f sum=%.4f\n",
                n_pred, (double) w_min, (double) w_max, (double) w_sum);
    }

    std::vector<float> z_row(V);
    std::vector<float> dA(na, 0.0f);
    std::vector<float> dB(nb, 0.0f);

    double total_loss = 0.0;
    size_t grad_count = 0;

    /* W27: ttt_step needs h per token (output_norm hidden state, i.e. the
     * input of output.weight) to evaluate the output-layer LoRA. */
    ScopedContextEmbeddings embd_guard(br->ctx);
    embd_guard.enable();

    llama_memory_t mem = llama_get_memory(br->ctx);
    const size_t csz = (size_t)std::max(1, br->chunk_size);
    ScopedScratchSeq scratch(br->ctx);

    for (size_t start = 0; start < chunk_len; start += csz) {
        size_t n = std::min(csz, chunk_len - start);
        llama_memory_seq_rm(mem, scratch.seq, 0, -1);

        llama_batch batch = llama_batch_init((int32_t)n, 0, 1);
        for (size_t i = 0; i < n; ++i) {
            batch.token[i]     = (llama_token)chunk_tokens[start + i];
            batch.pos[i]       = (llama_pos)i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = scratch.seq;
            batch.logits[i]    = 1;
        }
        batch.n_tokens = (int32_t)n;

        int rc = llama_decode(br->ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            fprintf(stderr, "[llama-clsv2] ttt_step llama_decode failed rc=%d\n", rc);
            return -1;
        }

        for (size_t i = 0; i < n; ++i) {
            size_t t_global = start + i;
            if (t_global + 1 >= chunk_len) break;

            const float * h = llama_get_embeddings_ith(br->ctx, (int32_t)i);
            const float * z_base = llama_get_logits_ith(br->ctx, (int32_t)i);
            if (!h || !z_base) {
                fprintf(stderr, "[llama-clsv2] ttt_step missing %s at token %zu\n",
                        !h ? "embeddings" : "logits", i);
                return -1;
            }

            int32_t target = chunk_tokens[t_global + 1];
            if (target < 0 || (size_t)target >= V) continue;

            const float gw = use_w_chunk ? (w_chunk_opt[t_global] / w_denom) : inv_n;
            if (use_w_chunk && gw <= 0.0f) continue;

            memcpy(z_row.data(), z_base, V * sizeof(float));
            clsv2_lora_forward_f32(ad, h, 1, lora_scale, z_row.data());

            float max_z = z_row[0];
            for (size_t v = 1; v < V; ++v) {
                if (z_row[v] > max_z) max_z = z_row[v];
            }
            double sum_e = 0.0;
            for (size_t v = 0; v < V; ++v) {
                float e = expf(z_row[v] - max_z);
                z_row[v] = e;
                sum_e += (double)e;
            }
            float inv_sum = (sum_e > 1e-30) ? (float)(1.0 / sum_e) : 0.0f;
            for (size_t v = 0; v < V; ++v) z_row[v] *= inv_sum;

            float pt = z_row[(size_t)target];
            float ce = -logf(pt > 1e-12f ? pt : 1e-12f);
            if (use_w_chunk) total_loss += (double)gw * (double)ce;
            else             total_loss += (double)ce;

            /* dL/dz = (softmax(z) - one_hot(target)) * gw */
            z_row[(size_t)target] -= 1.0f;
            for (size_t v = 0; v < V; ++v) z_row[v] *= gw;

            clsv2_lora_backward_f32(ad, h, z_row.data(), 1, lora_scale,
                                    dA.data(), dB.data(), nullptr);
            ++grad_count;
        }
    }

    if (grad_count == 0) return -1;

    const double loss_out = use_w_chunk ? total_loss : (total_loss / (double)grad_count);
    clsv2_status_t st = clsv2_adamw_step_f32(
        ad, dA.data(), dB.data(), eff_lr, weight_decay, 0.9f, 0.999f, 1e-8f, grad_clip);
    if (st != CLSV2_OK) return -1;
    if (out_loss) *out_loss = (float)loss_out;
    fprintf(stderr, "[llama-clsv2] ttt_step: output-lora rank=%u d_in=%u d_out=%u"
            " grads=%zu loss=%.4f lr=%.2e\n",
            ad->rank, ad->d_in, ad->d_out, grad_count, loss_out, (double) eff_lr);
    return 0;
}

static int bridge_materialize_kv(void * user_ctx,
                                 const int32_t * hip_tokens,
                                 size_t num_tokens,
                                 const clsv2_packed_neocortex_t * neocortex,
                                 uint32_t bits,
                                 clsv2_session_kv_t * out_kv) {
    auto * br = static_cast<llama_clsv2_bridge *>(user_ctx);
    if (!br || !br->ctx || !out_kv) return -1;

    if (br->has_active_adapter) {
        clsv2_lora_free(&br->active_adapter);
        br->has_active_adapter = false;
    }
    if (neocortex && !neocortex->is_zero && neocortex->plan.rank > 0 && neocortex->plan.num_targets >= 1) {
        if (clsv2_neocortex_unpack_f32(neocortex, &br->active_adapter, 1.0f, 1.0f) == CLSV2_OK) {
            br->has_active_adapter = true;
        }
    }

    br->hidden_cache_valid = false;
    llama_memory_t mem = llama_get_memory(br->ctx);
    llama_memory_clear(mem, true);
    br->materialized_tokens = 0;

    if (num_tokens > 0 && hip_tokens) {
        const size_t csz = (size_t)std::max(1, br->chunk_size);
        for (size_t start = 0; start < num_tokens; start += csz) {
            size_t n = std::min(csz, num_tokens - start);
            llama_batch batch = llama_batch_init((int32_t)n, 0, 1);
            for (size_t i = 0; i < n; ++i) {
                batch.token[i]     = (llama_token)hip_tokens[start + i];
                batch.pos[i]       = (llama_pos)(start + i);
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i]    = (start + i + 1 == num_tokens) ? 1 : 0;
            }
            batch.n_tokens = (int32_t)n;
            int rc = llama_decode(br->ctx, batch);
            llama_batch_free(batch);
            if (rc != 0) {
                fprintf(stderr, "[llama-clsv2] materialize_kv llama_decode failed rc=%d\n", rc);
                return -1;
            }
        }
        br->materialized_tokens = num_tokens;
    }

    out_kv->num_layers    = 0;
    out_kv->num_tokens    = num_tokens;
    out_kv->bits          = bits;
    out_kv->prefill_calls = 1;
    return 0;
}

static int bridge_query_step(void * user_ctx,
                             const int32_t * query_tokens,
                             size_t num_query,
                             const clsv2_packed_neocortex_t * neocortex,
                             const clsv2_session_kv_t * session_kv,
                             float * out_logits) {
    (void)neocortex;
    (void)session_kv;
    auto * br = static_cast<llama_clsv2_bridge *>(user_ctx);
    if (!br || !br->ctx || !query_tokens || num_query == 0 || !out_logits) return -1;

    /* W27: apply the unpacked neocortex LoRA to the query logits only when it
     * matches the bridge's single output target (d_in=n_embd, d_out=n_vocab). */
    const bool apply_adapter = br->has_active_adapter &&
        br->active_adapter.d_in == (uint32_t) br->n_embd &&
        br->active_adapter.d_out == (uint32_t) br->n_vocab;
    ScopedContextEmbeddings embd_guard(br->ctx);
    if (apply_adapter) embd_guard.enable();

    br->hidden_cache_valid = false;
    llama_memory_t mem = llama_get_memory(br->ctx);
    llama_memory_seq_rm(mem, 0, (llama_pos)br->materialized_tokens, -1);

    const size_t csz = (size_t)std::max(1, br->chunk_size);
    for (size_t start = 0; start < num_query; start += csz) {
        size_t n = std::min(csz, num_query - start);
        llama_batch batch = llama_batch_init((int32_t)n, 0, 1);
        for (size_t i = 0; i < n; ++i) {
            batch.token[i]     = (llama_token)query_tokens[start + i];
            batch.pos[i]       = (llama_pos)(br->materialized_tokens + start + i);
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            /* embeddings=true requires every token to be an output (W27). */
            batch.logits[i]    = (apply_adapter || start + i + 1 == num_query) ? 1 : 0;
        }
        batch.n_tokens = (int32_t)n;
        int rc = llama_decode(br->ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            fprintf(stderr, "[llama-clsv2] query_step llama_decode failed rc=%d\n", rc);
            return -1;
        }
    }

    const float * logits = llama_get_logits_ith(br->ctx, -1);
    if (!logits) return -1;
    memcpy(out_logits, logits, (size_t)br->n_vocab * sizeof(float));

    if (apply_adapter) {
        const float * h = llama_get_embeddings_ith(br->ctx, -1);
        if (h) {
            clsv2_lora_forward_f32(&br->active_adapter, h, 1, 1.0f, out_logits);
        }
    }
    return 0;
}

/* W28 (A27): pooled hidden-state mean for the A32 hypernet prior. Engine calls
 * this once per Stage-1 route window, immediately after eval_and_ttt_chunk for
 * the same tokens pointer + len, so the bridge cache is hit in the normal path
 * (no extra decode). If the cache misses (unfused path / pointer mismatch), fall
 * back to an own decode with embeddings enabled. Returns 0 / -1. */
static int bridge_eval_hidden_mean(void * user_ctx,
                                   const int32_t * tokens, size_t len,
                                   size_t local_start,
                                   float * out_hidden_mean, size_t d_model) {
    auto * br = static_cast<llama_clsv2_bridge *>(user_ctx);
    if (!br || !br->ctx || !tokens || !out_hidden_mean || len == 0 ||
        d_model == 0 || local_start >= len || br->n_embd <= 0 ||
        d_model != (size_t)br->n_embd) {
        return -1;
    }
    const size_t d = d_model;
    const size_t rows = len - local_start;
    double * acc = (double *)calloc(d, sizeof(double));
    if (!acc) return -1;

    const bool cache_hit = br->hidden_cache_valid &&
                           br->hidden_cache_tokens_ptr == tokens &&
                           br->hidden_cache_len == len &&
                           br->hidden_cache_tokens.size() == len &&
                           memcmp(br->hidden_cache_tokens.data(), tokens,
                                  len * sizeof(int32_t)) == 0 &&
                           br->hidden_cache.size() >= len * d;
    if (cache_hit) {
        for (size_t r = local_start; r < len; ++r) {
            const float * h = br->hidden_cache.data() + r * d;
            for (size_t i = 0; i < d; ++i) acc[i] += (double)h[i];
        }
    } else {
        if (!br->hidden_miss_logged) {
            br->hidden_miss_logged = true;
            fprintf(stderr, "[llama-clsv2] hidden_mean: cache=miss (own decode) "
                    "d_model=%zu rows=%zu\n", d, rows);
        }
        ScopedContextEmbeddings embd_guard(br->ctx);
        embd_guard.enable();
        llama_memory_t mem = llama_get_memory(br->ctx);
        ScopedScratchSeq scratch(br->ctx);
        const size_t csz = (size_t)std::max(1, br->chunk_size);
        for (size_t start = 0; start < len; start += csz) {
            size_t n = std::min(csz, len - start);
            llama_memory_seq_rm(mem, scratch.seq, 0, -1);
            llama_batch batch = llama_batch_init((int32_t)n, 0, 1);
            for (size_t i = 0; i < n; ++i) {
                batch.token[i]     = (llama_token)tokens[start + i];
                batch.pos[i]       = (llama_pos)i;
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = scratch.seq;
                batch.logits[i]    = 1; /* embeddings=true requires all tokens output */
            }
            batch.n_tokens = (int32_t)n;
            int rc = llama_decode(br->ctx, batch);
            llama_batch_free(batch);
            if (rc != 0) {
                fprintf(stderr, "[llama-clsv2] hidden_mean llama_decode failed rc=%d\n", rc);
                free(acc);
                return -1;
            }
            for (size_t i = 0; i < n; ++i) {
                if (start + i < local_start) continue;
                const float * h = llama_get_embeddings_ith(br->ctx, (int32_t)i);
                if (!h) { free(acc); return -1; }
                for (size_t j = 0; j < d; ++j) acc[j] += (double)h[j];
            }
        }
        br->hidden_cache_valid = false;
    }
    for (size_t j = 0; j < d; ++j) out_hidden_mean[j] = (float)(acc[j] / (double)rows);
    free(acc);
    if (local_start == 0 && cache_hit) {
        fprintf(stderr, "[llama-clsv2] hidden_mean: cache=hit d_model=%zu rows=%zu\n", d, rows);
    }
    return 0;
}

static int bridge_eval_and_ttt_chunk(void * user_ctx,
                                     const int32_t * chunk_tokens,
                                     size_t chunk_len,
                                     int32_t next_token_after_chunk,
                                     const clsv2_salience_config_t * scfg,
                                     clsv2_salience_step_t * out_steps,
                                     bool do_ttt,
                                     clsv2_lora_adapter_t * adapters,
                                     size_t num_targets,
                                     float eff_lr,
                                     float novelty_scale,
                                     float lora_scale,
                                     float weight_decay,
                                     float grad_clip,
                                     float hab_skip_nll,
                                     float hab_tok_nll,
                                     bool * out_habituated,
                                     float * out_loss,
                                     const float * w_chunk_opt) {
    auto * br = static_cast<llama_clsv2_bridge *>(user_ctx);
    if (!br || !br->ctx || !chunk_tokens || !out_steps || chunk_len == 0 || br->n_vocab <= 0) {
        return -1;
    }
    if (out_habituated) *out_habituated = false;
    if (out_loss) *out_loss = 0.0f;

    /* W27/W28: Stage-2 TTT needs the per-token hidden state (h) for the output LoRA
     * and W28 (A27) needs it for every Stage-1 route window (eval_hidden_mean), so
     * embeddings are enabled whenever the model has n_embd > 0 (all tokens are
     * flagged as outputs in the batch below). The guard restores embeddings=false. */
    const bool capture_hidden = (br->n_embd > 0);
    const bool need_embd = br->n_embd > 0 && (do_ttt || capture_hidden);
    ScopedContextEmbeddings embd_guard(br->ctx);
    if (need_embd) embd_guard.enable();

    /* Single llama_decode pass per chunk for BOTH Stage 1 salience and Stage 2 TTT.
     * Scratch sequence only: this is the ingest path that used to clear the
     * generation prefix/prompt KV on seq 0 every turn. */
    ScopedScratchSeq scratch(br->ctx);

    llama_batch batch = llama_batch_init((int32_t)chunk_len, 0, 1);
    for (size_t i = 0; i < chunk_len; ++i) {
        batch.token[i]     = (llama_token)chunk_tokens[i];
        batch.pos[i]       = (llama_pos)i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = scratch.seq;
        batch.logits[i]    = 1;
    }
    batch.n_tokens = (int32_t)chunk_len;

    int rc = llama_decode(br->ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        fprintf(stderr, "[llama-clsv2] eval_and_ttt_chunk llama_decode failed rc=%d n=%zu\n",
                rc, chunk_len);
        return -1;
    }

    /* W28 (A27): cache per-token hidden states for eval_hidden_mean. The guard
     * destructor (embeddings=false) runs at function return, after this copy. */
    if (br->n_embd > 0) {
        const size_t d = (size_t)br->n_embd;
        br->hidden_cache.resize(chunk_len * d);
        bool hidden_ok = true;
        for (size_t i = 0; i < chunk_len; ++i) {
            const float * h = llama_get_embeddings_ith(br->ctx, (int32_t)i);
            if (!h) { hidden_ok = false; break; }
            memcpy(br->hidden_cache.data() + i * d, h, d * sizeof(float));
        }
        if (hidden_ok) {
            br->hidden_cache_tokens.assign(chunk_tokens, chunk_tokens + chunk_len);
            br->hidden_cache_tokens_ptr = chunk_tokens;
            br->hidden_cache_len = chunk_len;
            br->hidden_cache_valid = true;
        } else {
            br->hidden_cache_valid = false;
        }
    } else {
        br->hidden_cache_valid = false;
    }

    /* Pass A: Stage 1 pure-neural intrinsic salience from exact same logits */
    for (size_t i = 0; i < chunk_len; ++i) {
        const float * logits = llama_get_logits_ith(br->ctx, (int32_t)i);
        if (!logits) {
            memset(&out_steps[i], 0, sizeof(clsv2_salience_step_t));
            continue;
        }
        int32_t target = (i + 1 < chunk_len) ? chunk_tokens[i + 1] : next_token_after_chunk;
        clsv2_salience_from_logits_row(logits, (size_t)br->n_vocab, target, scfg, &out_steps[i]);
    }

    if (!do_ttt || !adapters || num_targets < 1 || chunk_len < 2 || br->n_embd <= 0) {
        return 0;
    }

    /* Pass B: Stage 2 habituation check using already-computed surprisal (converted to nats) */
    const size_t n_pred = chunk_len - 1;
    std::vector<float> ce_nats(n_pred, 0.0f);
    std::vector<float> tok_w(n_pred, 0.0f);
    const float ln2 = 0.69314718055994530942f;
    for (size_t i = 0; i < n_pred; ++i) {
        ce_nats[i] = out_steps[i].surprisal_bits * ln2;
    }
    float chunk_nll = 0.0f;
    float loss_gate = 0.0f;
    /* W28 (A4): per-token w_chunk (neo_gate[cs+1 : ce]) when given; NULL keeps the
     * uniform gate (Pass-1-style fallback / legacy callers). */
    if (!clsv2_ttt_chunk_weights_ex(ce_nats.data(), nullptr, w_chunk_opt, n_pred,
                                    hab_skip_nll, hab_tok_nll,
                                    tok_w.data(), &chunk_nll, &loss_gate)) {
        if (out_habituated) *out_habituated = true;
        if (out_loss) *out_loss = chunk_nll;
        return 0;
    }
    if (w_chunk_opt) {
        float w_min = w_chunk_opt[0], w_max = w_chunk_opt[0], w_sum = 0.0f;
        for (size_t i = 0; i < n_pred; ++i) {
            const float v = w_chunk_opt[i];
            w_sum += v;
            if (v < w_min) w_min = v;
            if (v > w_max) w_max = v;
        }
        fprintf(stderr, "[llama-clsv2] eval_and_ttt_chunk: w_chunk n=%zu min=%.4f max=%.4f"
                " sum=%.4f chunk_nll=%.4f gate=%.4f\n",
                n_pred, (double) w_min, (double) w_max, (double) w_sum,
                (double) chunk_nll, (double) loss_gate);
    }

    clsv2_lora_adapter_t * ad = &adapters[0];
    const size_t V = (size_t)br->n_vocab;
    const size_t na = (size_t)ad->rank * (size_t)ad->d_in;
    const size_t nb = (size_t)ad->d_out * (size_t)ad->rank;

    std::vector<float> z_row(V);
    std::vector<float> dA(na, 0.0f);
    std::vector<float> dB(nb, 0.0f);
    double total_loss = 0.0;
    size_t grad_count = 0;

    for (size_t i = 0; i < n_pred; ++i) {
        const float w = tok_w[i];
        if (w <= 1e-6f) continue;

        const float * h = llama_get_embeddings_ith(br->ctx, (int32_t)i);
        const float * z_base = llama_get_logits_ith(br->ctx, (int32_t)i);
        if (!h || !z_base) continue;

        int32_t target = chunk_tokens[i + 1];
        if (target < 0 || (size_t)target >= V) continue;

        memcpy(z_row.data(), z_base, V * sizeof(float));
        clsv2_lora_forward_f32(ad, h, 1, lora_scale, z_row.data());

        float max_z = z_row[0];
        for (size_t v = 1; v < V; ++v) if (z_row[v] > max_z) max_z = z_row[v];
        double sum_e = 0.0;
        for (size_t v = 0; v < V; ++v) {
            float e = expf(z_row[v] - max_z);
            z_row[v] = e;
            sum_e += (double)e;
        }
        float inv_sum = (sum_e > 1e-30) ? (float)(1.0 / sum_e) : 0.0f;
        for (size_t v = 0; v < V; ++v) z_row[v] *= inv_sum;

        float pt = z_row[(size_t)target];
        total_loss += (double)w * (-log((double)(pt > 1e-12f ? pt : 1e-12f)));

        z_row[(size_t)target] -= 1.0f;
        for (size_t v = 0; v < V; ++v) z_row[v] *= w;

        clsv2_lora_backward_f32(ad, h, z_row.data(), 1, lora_scale,
                                dA.data(), dB.data(), nullptr);
        ++grad_count;
    }

    if (grad_count == 0) {
        if (out_habituated) *out_habituated = true;
        return 0;
    }

    float step_lr = eff_lr * loss_gate * novelty_scale;
    clsv2_status_t st = clsv2_adamw_step_f32(
        ad, dA.data(), dB.data(), step_lr, weight_decay, 0.9f, 0.999f, 1e-8f, grad_clip);
    if (st != CLSV2_OK) return -1;
    if (out_loss) *out_loss = (float)total_loss;
    fprintf(stderr, "[llama-clsv2] eval_and_ttt_chunk: output-lora rank=%u grads=%zu"
            " loss=%.4f lr=%.2e\n",
            ad->rank, grad_count, (double) total_loss, (double) step_lr);
    return 0;
}

clsv2_backend_t llama_clsv2_make_backend(llama_clsv2_bridge * bridge) {
    clsv2_backend_t be;
    memset(&be, 0, sizeof(be));
    be.user_ctx       = bridge;
    be.vocab_size     = bridge ? (uint32_t)bridge->n_vocab : 0u;
    be.num_layers     = (bridge && bridge->model) ? (uint32_t)llama_model_n_layer(bridge->model) : 0u;
    be.targets        = (bridge && bridge->n_embd > 0 && bridge->n_vocab > 0) ? &bridge->output_target : nullptr;
    be.num_targets    = (bridge && bridge->n_embd > 0 && bridge->n_vocab > 0) ? 1u : 0u;
    be.eval_salience      = bridge_eval_salience;
    be.ttt_step           = bridge_ttt_step;
    be.eval_and_ttt_chunk = bridge_eval_and_ttt_chunk;
    be.materialize_kv     = bridge_materialize_kv;
    be.query_step         = bridge_query_step;
    be.eval_hidden_mean   = bridge_eval_hidden_mean;
    be.d_model            = (bridge && bridge->n_embd > 0) ? (uint32_t) bridge->n_embd : 0u;
    return be;
}

bool llama_clsv2_save_register(const clsv2_register_t * reg, const std::string & path) {
    if (!reg || path.empty()) return false;
    size_t len = 0;
    clsv2_register_serialize(reg, nullptr, 0, &len);
    std::vector<uint8_t> buf(len);
    if (clsv2_register_serialize(reg, buf.data(), buf.size(), &len) != CLSV2_OK) {
        return false;
    }
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char *>(buf.data()), (std::streamsize)len);
    return ofs.good();
}

bool llama_clsv2_load_register(const std::string & path, clsv2_register_t * out_reg) {
    if (path.empty() || !out_reg) return false;
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    std::streamsize sz = ifs.tellg();
    if (sz <= 0) return false;
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf((size_t)sz);
    if (!ifs.read(reinterpret_cast<char *>(buf.data()), sz)) return false;
    return clsv2_register_deserialize(buf.data(), buf.size(), out_reg) == CLSV2_OK;
}

std::string llama_clsv2_generate(llama_clsv2_bridge * bridge,
                                 const clsv2_session_t * session,
                                 const std::vector<int32_t> & query_tokens,
                                 int32_t max_new_tokens,
                                 double * out_gen_ms,
                                 int32_t * out_n_gen) {
    (void)session;
    if (!bridge || !bridge->ctx || !bridge->vocab || max_new_tokens <= 0) return "";

    bridge->hidden_cache_valid = false;
    llama_memory_t mem = llama_get_memory(bridge->ctx);
    llama_pos pos = (llama_pos)(bridge->materialized_tokens + query_tokens.size());
    std::string out;
    int32_t generated = 0;
    std::vector<float> z_buf;
    if (bridge->has_active_adapter && bridge->n_vocab > 0) {
        z_buf.resize((size_t)bridge->n_vocab);
    }

    double t0 = now_ms();
    for (int32_t step = 0; step < max_new_tokens; ++step) {
        const float * logits = llama_get_logits_ith(bridge->ctx, -1);
        if (!logits) break;

        const float * active_logits = logits;
        if (bridge->has_active_adapter && !z_buf.empty()) {
            const float * h = llama_get_embeddings_ith(bridge->ctx, -1);
            if (h) {
                memcpy(z_buf.data(), logits, (size_t)bridge->n_vocab * sizeof(float));
                clsv2_lora_forward_f32(&bridge->active_adapter, h, 1, 1.0f, z_buf.data());
                active_logits = z_buf.data();
            }
        }

        llama_token best = 0;
        float best_val = active_logits[0];
        for (int32_t v = 1; v < bridge->n_vocab; ++v) {
            if (active_logits[v] > best_val) {
                best_val = active_logits[v];
                best = v;
            }
        }
        if (llama_vocab_is_eog(bridge->vocab, best)) break;

        char piece[256];
        int32_t n = llama_token_to_piece(bridge->vocab, best, piece, (int32_t)sizeof(piece), 0, true);
        if (n > 0) out.append(piece, (size_t)n);
        ++generated;

        llama_batch batch = llama_batch_init(1, 0, 1);
        batch.token[0]     = best;
        batch.pos[0]       = pos++;
        batch.n_seq_id[0]  = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0]    = 1;
        batch.n_tokens     = 1;
        int rc = llama_decode(bridge->ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) break;
    }
    double dt = now_ms() - t0;

    llama_memory_seq_rm(mem, 0, (llama_pos)bridge->materialized_tokens, -1);
    if (out_gen_ms) *out_gen_ms = dt;
    if (out_n_gen) *out_n_gen = generated;
    return out;
}

static const char * proj_gguf_suffix(int proj) {
    switch (proj) {
        case CLSV2_PROJ_ATTN_Q:   return "attn_q.weight";
        case CLSV2_PROJ_ATTN_K:   return "attn_k.weight";
        case CLSV2_PROJ_ATTN_V:   return "attn_v.weight";
        case CLSV2_PROJ_ATTN_O:   return "attn_output.weight";
        case CLSV2_PROJ_FFN_GATE: return "ffn_gate.weight";
        case CLSV2_PROJ_FFN_UP:   return "ffn_up.weight";
        case CLSV2_PROJ_FFN_DOWN: return "ffn_down.weight";
        default:                  return nullptr;
    }
}

static bool parse_layer_suffix(const char * name, const char * prefix, int & out_layer) {
    size_t plen = strlen(prefix);
    if (strncmp(name, prefix, plen) != 0) return false;
    const char * s = name + plen;
    if (*s < '0' || *s > '9') return false;
    char * end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0') return false;
    out_layer = (int)v;
    return true;
}

static void record_tap_tensor(llama_clsv2_tap_ctx * tap,
                              int il,
                              int proj,
                              bool is_z,
                              const std::vector<float> & buf,
                              int64_t d,
                              int64_t n_tok) {
    const int bstart = tap->batch_start_pos;
    const int bend = bstart + (int)n_tok;
    const size_t N = tap->target_positions.size();
    const std::pair<int, int> key = { il, proj };
    auto & dst_map = is_z ? (tap->capture_kv ? tap->Z_kv : tap->Z_nokv)
                          : (tap->capture_kv ? tap->Y_kv : tap->Y_nokv);
    auto & vec = dst_map[key];
    if (vec.size() != N * (size_t)d) {
        vec.assign(N * (size_t)d, 0.0f);
    }
    if (is_z) tap->d_in[key]  = d;
    else      tap->d_out[key] = d;

    for (size_t s = 0; s < N; ++s) {
        int pos = (int)tap->target_positions[s];
        if (pos >= bstart && pos < bend) {
            int local = pos - bstart;
            memcpy(vec.data() + s * (size_t)d,
                   buf.data() + (size_t)local * (size_t)d,
                   (size_t)d * sizeof(float));
        }
    }
}

static void record_tap_layer_map(std::map<int, std::vector<float>> & dst_map,
                                 const llama_clsv2_tap_ctx * tap,
                                 int il,
                                 const std::vector<float> & buf,
                                 int64_t d,
                                 int64_t n_tok) {
    const int bstart = tap->batch_start_pos;
    const int bend = bstart + (int)n_tok;
    const size_t N = tap->target_positions.size();
    auto & vec = dst_map[il];
    if (vec.size() != N * (size_t)d) {
        vec.assign(N * (size_t)d, 0.0f);
    }
    for (size_t s = 0; s < N; ++s) {
        int pos = (int)tap->target_positions[s];
        if (pos >= bstart && pos < bend) {
            int local = pos - bstart;
            memcpy(vec.data() + s * (size_t)d,
                   buf.data() + (size_t)local * (size_t)d,
                   (size_t)d * sizeof(float));
        }
    }
}

bool llama_clsv2_tap_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * tap = static_cast<llama_clsv2_tap_ctx *>(user_data);
    if (!tap || !tap->enabled || !t) {
        return ask ? false : true;
    }

    int il = -1;
    if (tap->capture_gputtt) {
        std::map<int, std::vector<float>> * dst = nullptr;
        if      (parse_layer_suffix(t->name, "attn_norm-", il))      dst = &tap->t_attn_norm;
        else if (parse_layer_suffix(t->name, "Qcur_rope-", il))      dst = &tap->t_q_rope;
        else if (parse_layer_suffix(t->name, "Qcur-", il))           dst = &tap->t_q_rope;
        else if (parse_layer_suffix(t->name, "Kcur_rope-", il))      dst = &tap->t_k_rope;
        else if (parse_layer_suffix(t->name, "Kcur-", il))           dst = &tap->t_k_rope;
        else if (parse_layer_suffix(t->name, "Vcur-", il))           dst = &tap->t_v;
        else if (parse_layer_suffix(t->name, "attn_gate_sig-", il))  dst = &tap->t_gate_sig;
        else if (parse_layer_suffix(t->name, "attn_out_gated-", il)) dst = &tap->t_attn_out_gated;
        else if (parse_layer_suffix(t->name, "kqv_out-", il))        dst = &tap->t_attn_out_gated;
        else if (parse_layer_suffix(t->name, "ffn_inp-", il))        dst = &tap->t_ffn_inp;
        else if (parse_layer_suffix(t->name, "ffn_norm-", il))       dst = &tap->t_ffn_norm;
        else if (parse_layer_suffix(t->name, "l_out-", il))          dst = &tap->t_l_out;
        else return ask ? false : true;

        /* l_out needed for (layer_lo - 1) and final layer output_norm backward */
        bool is_l_out = (dst == &tap->t_l_out);
        if (is_l_out) {
            int l_min = (tap->layer_lo > 0) ? (tap->layer_lo - 1) : 0;
            if (il < l_min) return ask ? false : true;
        } else {
            if (il < tap->layer_lo || il > tap->layer_hi) return ask ? false : true;
        }
        if (ask) return true;

        int64_t d = 0, n_tok = 0;
        if (tap->cur_batch_len > 0 && t->ne[2] == tap->cur_batch_len && t->ne[3] == 1) {
            d = t->ne[0] * t->ne[1];
            n_tok = t->ne[2];
        } else if (tap->cur_batch_len > 0 && t->ne[1] == tap->cur_batch_len && t->ne[2] == 1) {
            d = t->ne[0];
            n_tok = t->ne[1];
        } else {
            d = t->ne[0];
            n_tok = t->ne[1];
            if (tap->cur_batch_len > 0 && n_tok != tap->cur_batch_len) return true;
        }
        if (d <= 0 || n_tok <= 0) return true;

        std::vector<float> buf((size_t)(d * n_tok));
        if (t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));
        } else if (t->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> hbuf((size_t)(d * n_tok));
            ggml_backend_tensor_get(t, hbuf.data(), 0, hbuf.size() * sizeof(ggml_fp16_t));
            ggml_fp16_to_fp32_row(hbuf.data(), buf.data(), (int64_t)buf.size());
        } else {
            return true;
        }
        /* For Qcur/Kcur, don't overwrite Qcur_rope/Kcur_rope if already captured */
        if ((strncmp(t->name, "Qcur-", 5) == 0 && tap->t_q_rope.count(il)) ||
            (strncmp(t->name, "Kcur-", 5) == 0 && tap->t_k_rope.count(il))) {
            return true;
        }
        record_tap_layer_map(*dst, tap, il, buf, d, n_tok);
        return true;
    }

    int projs[3] = { -1, -1, -1 };
    int n_projs = 0;
    bool is_z = false;

    if (parse_layer_suffix(t->name, "attn_norm-", il)) {
        is_z = true;
        projs[0] = CLSV2_PROJ_ATTN_Q;
        projs[1] = CLSV2_PROJ_ATTN_K;
        projs[2] = CLSV2_PROJ_ATTN_V;
        n_projs = 3;
    } else if (parse_layer_suffix(t->name, "Qcur-", il)) {
        is_z = false; projs[0] = CLSV2_PROJ_ATTN_Q; n_projs = 1;
    } else if (parse_layer_suffix(t->name, "Kcur-", il)) {
        is_z = false; projs[0] = CLSV2_PROJ_ATTN_K; n_projs = 1;
    } else if (parse_layer_suffix(t->name, "Vcur-", il)) {
        is_z = false; projs[0] = CLSV2_PROJ_ATTN_V; n_projs = 1;
    } else if (parse_layer_suffix(t->name, "attn_out_gated-", il) ||
               parse_layer_suffix(t->name, "kqv_out-", il)) {
        is_z = true;  projs[0] = CLSV2_PROJ_ATTN_O; n_projs = 1;
    } else if (parse_layer_suffix(t->name, "attn_o_proj-", il) ||
               parse_layer_suffix(t->name, "attn_out-", il)) {
        is_z = false; projs[0] = CLSV2_PROJ_ATTN_O; n_projs = 1;
    } else if (parse_layer_suffix(t->name, "ffn_norm-", il)) {
        is_z = true;
        projs[0] = CLSV2_PROJ_FFN_GATE;
        projs[1] = CLSV2_PROJ_FFN_UP;
        n_projs = 2;
    } else if (parse_layer_suffix(t->name, "ffn_gate-", il)) {
        is_z = false; projs[0] = CLSV2_PROJ_FFN_GATE; n_projs = 1;
    } else if (parse_layer_suffix(t->name, "ffn_up-", il)) {
        is_z = false; projs[0] = CLSV2_PROJ_FFN_UP; n_projs = 1;
    } else if (parse_layer_suffix(t->name, "ffn_swiglu-", il) ||
               parse_layer_suffix(t->name, "ffn_act-", il)) {
        is_z = true;  projs[0] = CLSV2_PROJ_FFN_DOWN; n_projs = 1;
    } else if (parse_layer_suffix(t->name, "ffn_down-", il)) {
        is_z = false; projs[0] = CLSV2_PROJ_FFN_DOWN; n_projs = 1;
    } else {
        return ask ? false : true;
    }

    if (il < tap->layer_lo || il > tap->layer_hi) return ask ? false : true;
    if (ask) return true;

    int64_t d = 0;
    int64_t n_tok = 0;
    if (tap->cur_batch_len > 0 && t->ne[2] == tap->cur_batch_len && t->ne[3] == 1) {
        d = t->ne[0] * t->ne[1];
        n_tok = t->ne[2];
    } else if (tap->cur_batch_len > 0 && t->ne[1] == tap->cur_batch_len && t->ne[2] == 1) {
        d = t->ne[0];
        n_tok = t->ne[1];
    } else {
        d = t->ne[0];
        n_tok = t->ne[1];
        if (tap->cur_batch_len > 0 && n_tok != tap->cur_batch_len) return true;
    }
    if (d <= 0 || n_tok <= 0) return true;

    const int bstart = tap->batch_start_pos;
    const int bend = bstart + (int)n_tok;

    bool any_hit = false;
    for (size_t pos : tap->target_positions) {
        if ((int)pos >= bstart && (int)pos < bend) { any_hit = true; break; }
    }
    if (!any_hit) return true;

    std::vector<float> buf((size_t)(d * n_tok));
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> hbuf((size_t)(d * n_tok));
        ggml_backend_tensor_get(t, hbuf.data(), 0, hbuf.size() * sizeof(ggml_fp16_t));
        ggml_fp16_to_fp32_row(hbuf.data(), buf.data(), (int64_t)buf.size());
    } else {
        return true;
    }

    for (int p = 0; p < n_projs; ++p) {
        record_tap_tensor(tap, il, projs[p], is_z, buf, d, n_tok);
    }
    return true;
}

bool llama_clsv2_woodbury_adapt(llama_clsv2_bridge * bridge,
                                llama_clsv2_tap_ctx * tap,
                                const std::vector<int32_t> & tokens,
                                const std::vector<size_t> & target_positions,
                                const std::vector<float> & weights,
                                int layer_lo,
                                int layer_hi,
                                float eta,
                                float trust_region_max_norm,
                                const std::string & out_gguf_path,
                                llama_clsv2_woodbury_stats * out_stats) {
    if (!bridge || !bridge->ctx || !bridge->model || !tap ||
        tokens.empty() || target_positions.empty() || out_gguf_path.empty()) {
        return false;
    }

    const size_t N = target_positions.size();
    const size_t csz = (size_t)std::max(1, bridge->chunk_size);
    llama_memory_t mem = llama_get_memory(bridge->ctx);
    ScopedScratchSeq scratch(bridge->ctx);

    tap->layer_lo = layer_lo;
    tap->layer_hi = layer_hi;
    tap->target_positions = target_positions;
    tap->Z_kv.clear();
    tap->Z_nokv.clear();
    tap->Y_kv.clear();
    tap->Y_nokv.clear();
    tap->d_in.clear();
    tap->d_out.clear();

    /* Pass 1: With-KV full context forward */
    llama_memory_seq_rm(mem, scratch.seq, 0, -1);
    tap->enabled = true;
    tap->capture_kv = true;
    for (size_t start = 0; start < tokens.size(); start += csz) {
        size_t n = std::min(csz, tokens.size() - start);
        tap->batch_start_pos = (int)start;
        tap->cur_batch_len = (int)n;
        llama_batch batch = llama_batch_init((int32_t)n, 0, 1);
        for (size_t i = 0; i < n; ++i) {
            batch.token[i]     = (llama_token)tokens[start + i];
            batch.pos[i]       = (llama_pos)(start + i);
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = scratch.seq;
            batch.logits[i]    = 0;
        }
        batch.n_tokens = (int32_t)n;
        int rc = llama_decode(bridge->ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            tap->enabled = false;
            fprintf(stderr, "[llama-clsv2] woodbury WITH_KV decode failed rc=%d\n", rc);
            return false;
        }
    }

    /* Pass 2: No-long-KV with position-matched absolute RoPE (HANDOFF §4.1),
     * skipping chunks that contain ZERO target positions! */
    tap->capture_kv = false;
    size_t nokv_total_chunks = 0, nokv_decoded = 0, nokv_skipped = 0;
    for (size_t start = 0; start < tokens.size(); start += csz) {
        size_t n = std::min(csz, tokens.size() - start);
        ++nokv_total_chunks;
        bool has_target = false;
        for (size_t pos : target_positions) {
            if (pos >= start && pos < start + n) { has_target = true; break; }
        }
        if (!has_target) {
            ++nokv_skipped;
            continue;
        }
        ++nokv_decoded;
        llama_memory_seq_rm(mem, scratch.seq, 0, -1);
        tap->batch_start_pos = (int)start;
        tap->cur_batch_len = (int)n;
        llama_batch batch = llama_batch_init((int32_t)n, 0, 1);
        for (size_t i = 0; i < n; ++i) {
            batch.token[i]     = (llama_token)tokens[start + i];
            batch.pos[i]       = (llama_pos)(start + i);
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = scratch.seq;
            batch.logits[i]    = 0;
        }
        batch.n_tokens = (int32_t)n;
        int rc = llama_decode(bridge->ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            tap->enabled = false;
            fprintf(stderr, "[llama-clsv2] woodbury NO_KV decode failed rc=%d\n", rc);
            return false;
        }
    }
    tap->enabled = false;
    printf("[llama-clsv2] woodbury NO_KV decoded %zu/%zu chunks (skipped %zu)\n",
           nokv_decoded, nokv_total_chunks, nokv_skipped);

    /* Solve pure-C11 Woodbury per (layer, proj_kind) and store LoRA factors */
    struct LayerLora {
        int il;
        int proj;
        uint32_t d_in;
        uint32_t d_out;
        std::vector<float> A; /* [N, d_in] == ggml ne=[d_in, N] */
        std::vector<float> B; /* [d_out, N] == ggml ne=[N, d_out] */
    };
    std::vector<LayerLora> solved;
    std::vector<int> unique_layers;
    double t0 = now_ms();
    float max_fro = 0.0f;

    for (int il = layer_lo; il <= layer_hi; ++il) {
        bool layer_hit = false;
        for (int proj = 0; proj < CLSV2_PROJ_COUNT; ++proj) {
            const std::pair<int, int> key = { il, proj };
            if (!tap->Z_nokv.count(key) || !tap->Y_kv.count(key) || !tap->Y_nokv.count(key)) continue;
            uint32_t di = (uint32_t)tap->d_in[key];
            uint32_t dout = (uint32_t)tap->d_out[key];
            if (di == 0 || dout == 0) continue;

            const auto & Zn = tap->Z_nokv[key];
            const auto & Yk = tap->Y_kv[key];
            const auto & Yn = tap->Y_nokv[key];
            if (Zn.size() != N * di || Yk.size() != N * dout || Yn.size() != N * dout) continue;

            std::vector<float> Zw(N * di);
            std::vector<float> dY(N * dout);
            double dy_sq = 0.0;
            for (size_t s = 0; s < N; ++s) {
                float w = (s < weights.size()) ? weights[s] : 1.0f;
                for (uint32_t j = 0; j < di; ++j) Zw[s * di + j] = Zn[s * di + j] * w;
                for (uint32_t o = 0; o < dout; ++o) {
                    float diff = (Yk[s * dout + o] - Yn[s * dout + o]) * w;
                    dY[s * dout + o] = diff;
                    dy_sq += (double)diff * (double)diff;
                }
            }
            if (dy_sq <= 1e-12) continue;

            std::vector<float> precond(di, 1.0f);
            clsv2_woodbury_precond_from_activations(
                Zn.data(), (uint32_t)N, di, 1.0f, 1e-2f, precond.data());

            LayerLora ll;
            ll.il = il;
            ll.proj = proj;
            ll.d_in = di;
            ll.d_out = dout;
            ll.A.assign(N * di, 0.0f);
            ll.B.assign((size_t)dout * N, 0.0f);
            float fn = 0.0f;
            if (clsv2_woodbury_lora_solve(Zw.data(), dY.data(), precond.data(),
                                          (uint32_t)N, di, dout,
                                          0.25f, eta, trust_region_max_norm,
                                          ll.A.data(), ll.B.data(), &fn) == CLSV2_OK) {
                if (fn > max_fro) max_fro = fn;
                solved.push_back(std::move(ll));
                layer_hit = true;
            }
        }
        if (layer_hit) unique_layers.push_back(il);
    }
    double solve_ms = now_ms() - t0;

    if (solved.empty()) {
        fprintf(stderr, "[llama-clsv2] woodbury: no tensors solved (check tap tensor names)\n");
        return false;
    }

    /* Export native GGUF LoRA file */
    char arch[64] = "minicpm5_moe";
    llama_model_meta_val_str(bridge->model, "general.architecture", arch, sizeof(arch));

    struct gguf_context * gctx = gguf_init_empty();
    gguf_set_val_str(gctx, "general.type", "adapter");
    gguf_set_val_str(gctx, "general.architecture", arch);
    gguf_set_val_str(gctx, "adapter.type", "lora");
    gguf_set_val_f32(gctx, "adapter.lora.alpha", (float)N);

    size_t mem_bytes = 0;
    for (const auto & ll : solved) {
        mem_bytes += (ll.A.size() + ll.B.size()) * sizeof(float) + 2048;
    }
    struct ggml_init_params gp = { mem_bytes, nullptr, false };
    struct ggml_context * ctx_t = ggml_init(gp);

    for (const auto & ll : solved) {
        const char * suffix = proj_gguf_suffix(ll.proj);
        if (!suffix) continue;
        char name_a[128], name_b[128];
        snprintf(name_a, sizeof(name_a), "blk.%d.%s.lora_a", ll.il, suffix);
        snprintf(name_b, sizeof(name_b), "blk.%d.%s.lora_b", ll.il, suffix);

        struct ggml_tensor * ta = ggml_new_tensor_2d(ctx_t, GGML_TYPE_F32, ll.d_in, (int64_t)N);
        ggml_set_name(ta, name_a);
        memcpy(ta->data, ll.A.data(), ll.A.size() * sizeof(float));
        gguf_add_tensor(gctx, ta);

        struct ggml_tensor * tb = ggml_new_tensor_2d(ctx_t, GGML_TYPE_F32, (int64_t)N, ll.d_out);
        ggml_set_name(tb, name_b);
        memcpy(tb->data, ll.B.data(), ll.B.size() * sizeof(float));
        gguf_add_tensor(gctx, tb);
    }

    bool ok = gguf_write_to_file(gctx, out_gguf_path.c_str(), false);
    gguf_free(gctx);
    ggml_free(ctx_t);

    if (out_stats) {
        out_stats->layers_adapted = (int)unique_layers.size();
        out_stats->tensors_adapted = (int)solved.size();
        out_stats->rank = (int)N;
        out_stats->solve_ms = solve_ms;
        out_stats->max_fro_norm = max_fro;
    }
    return ok;
}
