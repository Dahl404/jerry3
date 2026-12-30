#include "arg.h"
#include "common.h"
#include "llama-clsv2.h"
#include "llama-clsv2-gputtt.h"
#include "llama.h"
#include "log.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <vector>

static double cli_now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static double cli_peak_rss_mb() {
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
    return (double)ru.ru_maxrss / 1024.0;
}

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += (char)c;
                }
        }
    }
    return out;
}

static float eval_chunk_nll(llama_context * ctx,
                            const std::vector<int32_t> & tokens,
                            size_t max_len,
                            int32_t n_vocab) {
    size_t n = std::min(tokens.size(), max_len);
    if (n < 2) return 0.0f;
    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_clear(mem, true);
    llama_batch batch = llama_batch_init((int32_t)n, 0, 1);
    for (size_t i = 0; i < n; ++i) {
        batch.token[i]     = (llama_token)tokens[i];
        batch.pos[i]       = (llama_pos)i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = 1;
    }
    batch.n_tokens = (int32_t)n;
    int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) return -1.0f;
    double sum_nll = 0.0;
    for (size_t i = 0; i + 1 < n; ++i) {
        const float * logits = llama_get_logits_ith(ctx, (int32_t)i);
        int32_t target = tokens[i + 1];
        if (!logits || target < 0 || target >= n_vocab) continue;
        float mx = logits[0];
        for (int32_t v = 1; v < n_vocab; ++v) if (logits[v] > mx) mx = logits[v];
        double se = 0.0;
        for (int32_t v = 0; v < n_vocab; ++v) se += exp((double)(logits[v] - mx));
        sum_nll += log(se) - (double)(logits[target] - mx);
    }
    return (float)(sum_nll / (double)(n - 1));
}

static std::string eval_greedy(llama_context * ctx,
                               const llama_vocab * vocab,
                               const std::vector<int32_t> & prompt_toks,
                               int32_t n_vocab,
                               int32_t max_new) {
    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_clear(mem, true);
    llama_batch batch = llama_batch_init((int32_t)prompt_toks.size(), 0, 1);
    for (size_t i = 0; i < prompt_toks.size(); ++i) {
        batch.token[i]     = (llama_token)prompt_toks[i];
        batch.pos[i]       = (llama_pos)i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = (i + 1 == prompt_toks.size()) ? 1 : 0;
    }
    batch.n_tokens = (int32_t)prompt_toks.size();
    if (llama_decode(ctx, batch) != 0) { llama_batch_free(batch); return ""; }
    llama_batch_free(batch);
    std::string out;
    llama_pos pos = (llama_pos)prompt_toks.size();
    for (int32_t step = 0; step < max_new; ++step) {
        const float * logits = llama_get_logits_ith(ctx, -1);
        if (!logits) break;
        llama_token best = 0;
        float bv = logits[0];
        for (int32_t v = 1; v < n_vocab; ++v) if (logits[v] > bv) { bv = logits[v]; best = v; }
        if (llama_vocab_is_eog(vocab, best)) break;
        char piece[256];
        int32_t np = llama_token_to_piece(vocab, best, piece, (int32_t)sizeof(piece), 0, true);
        if (np > 0) out.append(piece, (size_t)np);
        llama_batch b1 = llama_batch_init(1, 0, 1);
        b1.token[0] = best; b1.pos[0] = pos++; b1.n_seq_id[0] = 1; b1.seq_id[0][0] = 0; b1.logits[0] = 1; b1.n_tokens = 1;
        int rc = llama_decode(ctx, b1);
        llama_batch_free(b1);
        if (rc != 0) break;
    }
    return out;
}

static std::string env_str(const char * key, const char * def = "") {
    const char * v = std::getenv(key);
    return (v && *v) ? std::string(v) : std::string(def);
}

static int64_t env_i64(const char * key, int64_t def) {
    const char * v = std::getenv(key);
    return (v && *v) ? std::atoll(v) : def;
}

static std::vector<int32_t> tokenize_str(const llama_vocab * vocab,
                                         const std::string & text,
                                         bool add_bos) {
    int32_t cap = (int32_t)text.size() + 32;
    std::vector<llama_token> toks(cap);
    int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t)text.size(),
                               toks.data(), cap, add_bos, true);
    if (n < 0) {
        toks.resize((size_t)(-n));
        n = llama_tokenize(vocab, text.c_str(), (int32_t)text.size(),
                           toks.data(), -n, add_bos, true);
    }
    if (n <= 0) return {};
    toks.resize((size_t)n);
    std::vector<int32_t> out(toks.begin(), toks.end());
    return out;
}

int main(int argc, char ** argv) {
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMPLETION)) {
        return 1;
    }
    common_init();
    llama_backend_init();
    llama_numa_init(params.numa);

    const bool base_only = (env_i64("CLSV2_BASE_ONLY", 0) != 0);
    const std::string json_out_path = env_str("CLSV2_JSON_OUT", "");

    /* Stage 2 needs both hidden-state embeddings and logits; skip overhead in base_only mode */
    llama_clsv2_tap_ctx tap_ctx;
    if (!base_only) {
        params.embedding = true;
        params.pooling_type = LLAMA_POOLING_TYPE_NONE;
        params.cb_eval = llama_clsv2_tap_cb;
        params.cb_eval_user_data = &tap_ctx;
    }

    auto llama_init = common_init_from_params(params);
    llama_model * model = llama_init ? llama_init->model() : nullptr;
    llama_context * ctx = llama_init ? llama_init->context() : nullptr;
    if (!model || !ctx) {
        fprintf(stderr, "[llama-clsv2] failed to load model or create context\n");
        llama_backend_free();
        return 1;
    }

    const int32_t chunk_sz = (int32_t)env_i64("CLSV2_CHUNK_SIZE", 128);
    const std::string repo_id   = env_str("CLSV2_REPO_ID", "local/default");
    const std::string save_path = env_str("CLSV2_SAVE_REG", "");
    const std::string load_path = env_str("CLSV2_LOAD_REG", "");
    const std::string query_str = env_str("CLSV2_QUERY", "");
    const int64_t budget_mb     = env_i64("CLSV2_BUDGET_MB", 32);
    const int64_t max_hip_tok   = env_i64("CLSV2_MAX_HIP_TOKENS", 512);
    const int64_t ttt_steps     = env_i64("CLSV2_TTT_STEPS", 1);
    const int64_t max_rank      = env_i64("CLSV2_MAX_RANK", 8);
    const char * lr_env         = std::getenv("CLSV2_TTT_LR");
    const float ttt_lr          = (lr_env && *lr_env) ? (float)std::atof(lr_env) : 3e-3f;

    if (base_only) {
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        std::string full_prompt = params.prompt;
        if (!query_str.empty()) {
            full_prompt += "\n\nQuestion: " + query_str + "\nAnswer:";
        }
        auto toks = tokenize_str(vocab, full_prompt, true);
        printf("[base] prefilling %zu tokens (n_batch=%d, n_ctx=%u)...\n",
               toks.size(), params.n_batch, llama_n_ctx(ctx));

        llama_memory_t mem = llama_get_memory(ctx);
        llama_memory_clear(mem, true);
        const size_t bsz = (size_t)std::max(1, params.n_batch);
        const double t_pre0 = cli_now_ms();
        for (size_t start = 0; start < toks.size(); start += bsz) {
            size_t n = std::min(bsz, toks.size() - start);
            llama_batch batch = llama_batch_init((int32_t)n, 0, 1);
            for (size_t i = 0; i < n; ++i) {
                batch.token[i]     = (llama_token)toks[start + i];
                batch.pos[i]       = (llama_pos)(start + i);
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i]    = (start + i + 1 == toks.size()) ? 1 : 0;
            }
            batch.n_tokens = (int32_t)n;
            int rc = llama_decode(ctx, batch);
            llama_batch_free(batch);
            if (rc != 0) {
                fprintf(stderr, "[base] llama_decode failed rc=%d at pos=%zu\n", rc, start);
                llama_backend_free();
                return 2;
            }
        }
        const double prefill_ms = cli_now_ms() - t_pre0;

        const int32_t max_new = (params.n_predict > 0) ? params.n_predict : 32;
        std::string answer;
        int32_t n_gen = 0;
        double ttft_ms = prefill_ms;
        const double t_gen0 = cli_now_ms();
        llama_pos pos = (llama_pos)toks.size();
        for (int32_t step = 0; step < max_new; ++step) {
            const float * logits = llama_get_logits_ith(ctx, -1);
            if (!logits) break;
            llama_token best = 0;
            float bv = logits[0];
            for (int32_t v = 1; v < n_vocab; ++v) if (logits[v] > bv) { bv = logits[v]; best = v; }
            if (step == 0) ttft_ms = prefill_ms + (cli_now_ms() - t_gen0);
            if (llama_vocab_is_eog(vocab, best)) break;
            char piece[256];
            int32_t np = llama_token_to_piece(vocab, best, piece, (int32_t)sizeof(piece), 0, true);
            if (np > 0) answer.append(piece, (size_t)np);
            ++n_gen;
            llama_batch b1 = llama_batch_init(1, 0, 1);
            b1.token[0] = best; b1.pos[0] = pos++; b1.n_seq_id[0] = 1; b1.seq_id[0][0] = 0; b1.logits[0] = 1; b1.n_tokens = 1;
            int rc = llama_decode(ctx, b1);
            llama_batch_free(b1);
            if (rc != 0) break;
        }
        const double gen_ms = cli_now_ms() - t_gen0;
        const double tok_s = gen_ms > 0.0 ? (1000.0 * n_gen / gen_ms) : 0.0;
        const double rss_mb = cli_peak_rss_mb();
        printf("[base] total_tokens=%zu prefill_ms=%.1f (%.1f tok/s) ttft_ms=%.1f gen_tokens=%d gen_ms=%.1f (%.2f tok/s) peak_rss_mb=%.1f\n",
               toks.size(), prefill_ms,
               prefill_ms > 0.0 ? (1000.0 * toks.size() / prefill_ms) : 0.0,
               ttft_ms, n_gen, gen_ms, tok_s, rss_mb);
        printf("[base] answer: %s\n", answer.c_str());

        if (!json_out_path.empty()) {
            std::ofstream ofs(json_out_path);
            ofs << "{\n"
                << "  \"mode\": \"base_normal\",\n"
                << "  \"total_tokens\": " << toks.size() << ",\n"
                << "  \"n_ctx\": " << llama_n_ctx(ctx) << ",\n"
                << "  \"prefill_ms\": " << prefill_ms << ",\n"
                << "  \"prefill_tok_s\": " << (prefill_ms > 0.0 ? (1000.0 * toks.size() / prefill_ms) : 0.0) << ",\n"
                << "  \"ttft_ms\": " << ttft_ms << ",\n"
                << "  \"gen_tokens\": " << n_gen << ",\n"
                << "  \"gen_ms\": " << gen_ms << ",\n"
                << "  \"gen_tok_s\": " << tok_s << ",\n"
                << "  \"peak_rss_mb\": " << rss_mb << ",\n"
                << "  \"answer\": \"" << json_escape(answer) << "\"\n"
                << "}\n";
        }
        llama_backend_free();
        return 0;
    }

    llama_clsv2_bridge bridge(model, ctx, chunk_sz);
    clsv2_backend_t backend = llama_clsv2_make_backend(&bridge);

    clsv2_config_t cfg = clsv2_config_default();
    cfg.budget_bytes = (uint64_t)budget_mb * 1024ULL * 1024ULL;
    cfg.max_hippocampus_tokens = (uint32_t)max_hip_tok;
    cfg.chunk_size = (uint32_t)bridge.chunk_size;
    cfg.ttt_steps = (uint32_t)(ttt_steps >= 0 ? ttt_steps : 0);
    cfg.max_lora_rank = (uint32_t)(max_rank > 0 ? max_rank : 8);
    cfg.ttt_lr = ttt_lr;
    clsv2_salience_config_t scfg = clsv2_salience_config_default();

    const std::string woodbury_path = env_str("CLSV2_WOODBURY_LORA", "");
    const std::string woodbury_layers = env_str("CLSV2_WOODBURY_LAYERS", "12-19");
    const int64_t woodbury_rank = env_i64("CLSV2_WOODBURY_RANK", 16);
    const char * weta_env = std::getenv("CLSV2_WOODBURY_ETA");
    const float woodbury_eta = (weta_env && *weta_env) ? (float)std::atof(weta_env) : 0.15f;
    const char * wfro_env = std::getenv("CLSV2_WOODBURY_MAX_FRO");
    const float woodbury_max_fro = (wfro_env && *wfro_env) ? (float)std::atof(wfro_env) : 2.0f;

    std::vector<int32_t> doc_tokens_keep;
    clsv2_register_t reg;
    memset(&reg, 0, sizeof(reg));

    if (!load_path.empty()) {
        if (!llama_clsv2_load_register(load_path, &reg)) {
            fprintf(stderr, "[llama-clsv2] failed to load register from %s\n", load_path.c_str());
            llama_backend_free();
            return 1;
        }
        printf("[clsv2] loaded register from %s\n", load_path.c_str());
    } else {
        std::string doc = params.prompt;
        doc_tokens_keep = tokenize_str(bridge.vocab, doc, true);
        auto & doc_tokens = doc_tokens_keep;
        printf("[clsv2] prefilling %zu tokens (chunk_size=%d, max_hip=%u, vocab=%d)...\n",
               doc_tokens.size(), bridge.chunk_size, cfg.max_hippocampus_tokens, bridge.n_vocab);
        clsv2_status_t st = clsv2_prefill(
            &cfg, &scfg, &backend,
            doc_tokens.data(), doc_tokens.size(),
            repo_id.c_str(), &reg);
        if (st != CLSV2_OK) {
            fprintf(stderr, "[llama-clsv2] clsv2_prefill failed: %d\n", (int)st);
            llama_backend_free();
            return 1;
        }
        if (!save_path.empty()) {
            if (llama_clsv2_save_register(&reg, save_path)) {
                printf("[clsv2] saved register to %s\n", save_path.c_str());
            } else {
                fprintf(stderr, "[llama-clsv2] failed to save register to %s\n", save_path.c_str());
            }
        }
    }

    bool hmac_ok = clsv2_register_verify_isolation(&reg, repo_id.c_str(), nullptr, 0);
    clsv2_spill_decision_t sdec = clsv2_spill_evaluate(&reg.hippocampus.spill, nullptr, 0);
    printf("[clsv2] telemetry: total_tokens=%.0f register_bytes=%llu neocortex_bytes=%llu "
           "lora_rank=%u chunks_active=%.0f chunks_habituated=%.0f trust_region_clamps=%.0f "
           "peak_fro_norm=%.5f hippocampus_tokens=%zu/%zu noise_shed_ratio=%.4f "
           "spill_status=%s prefill_ms=%.1f hmac_verified=%d\n",
           reg.meta.total_tokens,
           (unsigned long long)clsv2_register_exact_bytes(&reg),
           (unsigned long long)clsv2_packed_neocortex_exact_bytes(&reg.neocortex),
           reg.neocortex.plan.rank,
           reg.meta.chunks_active,
           reg.meta.chunks_habituated,
           reg.meta.trust_region_clamps,
           reg.meta.peak_fro_norm,
           reg.hippocampus.num_tokens,
           reg.hippocampus.token_capacity,
           reg.meta.noise_shed_ratio,
           clsv2_spill_status_name(sdec.status),
           reg.meta.prefill_ms,
           hmac_ok ? 1 : 0);

    /* Optional pipeline-parallel NPU-forward (HTP0+LES) + Adreno 830 GPU-backward (Vulkan0) TTT */
    const std::string gputtt_path = env_str("CLSV2_GPU_TTT_LORA", "");
    const std::string gputtt_layers = env_str("CLSV2_GPU_TTT_LAYERS", "0-27");
    const int64_t gputtt_rank = env_i64("CLSV2_GPU_TTT_RANK", 8);
    const char * glr_env = std::getenv("CLSV2_GPU_TTT_LR");
    const float gputtt_lr = (glr_env && *glr_env) ? (float)std::atof(glr_env) : 3e-4f;
    const std::string gputtt_slab_dir = env_str("CLSV2_GPU_TTT_SLAB_DIR", "");

    /* Optional Stage-2 internal-layer Woodbury LoRA via cb_eval + native GGUF export */
    llama_adapter_lora * woodbury_lora = nullptr;
    float j_base_nll = 0.0f, j_adapted_nll = 0.0f;
    std::string j_anchor_gen;
    llama_clsv2_gputtt_stats j_gs{};
    bool j_has_gputtt = false;
    if (!gputtt_path.empty() && !doc_tokens_keep.empty()) {
        int lo = 0, hi = 27;
        sscanf(gputtt_layers.c_str(), "%d-%d", &lo, &hi);
        const float base_nll = eval_chunk_nll(ctx, doc_tokens_keep, (size_t)bridge.chunk_size, bridge.n_vocab);
        j_base_nll = base_nll;
        llama_clsv2_gputtt_config gcfg;
        gcfg.layer_lo      = lo;
        gcfg.layer_hi      = hi;
        gcfg.rank          = (uint32_t)(gputtt_rank > 0 ? gputtt_rank : 8);
        gcfg.lr            = gputtt_lr;
        gcfg.model_path    = params.model.path;
        gcfg.slab_dir      = gputtt_slab_dir;
        gcfg.out_gguf_path = gputtt_path;
        llama_clsv2_gputtt_stats gs;
        if (llama_clsv2_gputtt_run(&bridge, &tap_ctx, doc_tokens_keep, gcfg, &gs)) {
            j_gs = gs;
            j_has_gputtt = true;
            printf("[clsv2] gpu_ttt: vk='%s' chunks=%d/%d (hab=%d) layers=%d tensors=%d rank=%d "
                   "npu_fwd_ms=%.1f gpu_bwd_ms=%.1f wall_ms=%.1f overlap=%.2fx "
                   "ssd_mb=%.2f loss=%.3f->%.3f max_fro=%.5f clamps=%d leftover_slabs=%d path=%s\n",
                   gs.vk_device.c_str(), gs.chunks_trained, gs.chunks_total, gs.chunks_habituated,
                   gs.layers_adapted, gs.tensors_adapted, gs.rank,
                   gs.npu_fwd_ms, gs.gpu_bwd_ms, gs.wall_ms, gs.overlap_ratio,
                   gs.ssd_mb_written, gs.first_loss, gs.last_loss, gs.max_fro_norm,
                   gs.trust_clamps, gs.leftover_slabs, gputtt_path.c_str());
            woodbury_lora = llama_adapter_lora_init(model, gputtt_path.c_str());
            if (woodbury_lora) {
                float scale = 1.0f;
                llama_set_adapters_lora(ctx, &woodbury_lora, 1, &scale);
                printf("[clsv2] gpu_ttt lora attached natively via llama_set_adapters_lora()\n");
                const float adapted_nll = eval_chunk_nll(ctx, doc_tokens_keep, (size_t)bridge.chunk_size, bridge.n_vocab);
                j_adapted_nll = adapted_nll;
                printf("[clsv2] gpu_ttt_verify: base_nll=%.4f adapted_nll=%.4f delta=%+.4f\n",
                       base_nll, adapted_nll, adapted_nll - base_nll);
                auto anc_tok = tokenize_str(bridge.vocab, "The capital of France is", true);
                std::string anc_out = eval_greedy(ctx, bridge.vocab, anc_tok, bridge.n_vocab, 12);
                j_anchor_gen = anc_out;
                printf("[clsv2] anchor_gen: %s\n", anc_out.c_str());
            } else {
                fprintf(stderr, "[llama-clsv2] failed to attach gpu_ttt lora %s\n", gputtt_path.c_str());
            }
        } else {
            fprintf(stderr, "[llama-clsv2] gpu_ttt failed\n");
        }
    } else if (!woodbury_path.empty() && !doc_tokens_keep.empty()) {
        int lo = 12, hi = 19;
        sscanf(woodbury_layers.c_str(), "%d-%d", &lo, &hi);
        size_t N = (size_t)std::max<int64_t>(1, std::min<int64_t>(woodbury_rank, (int64_t)doc_tokens_keep.size()));
        std::vector<size_t> tpos;
        std::vector<float> tw;
        tpos.reserve(N);
        tw.reserve(N);
        /* Cluster target positions inside the salient mid-document region */
        size_t center = doc_tokens_keep.size() / 2;
        size_t win_lo = (center > N) ? (center - N / 2) : 1;
        for (size_t i = 0; i < N; ++i) {
            size_t p = win_lo + i;
            if (p >= doc_tokens_keep.size()) p = doc_tokens_keep.size() - 1;
            if (tpos.empty() || tpos.back() != p) {
                tpos.push_back(p);
                tw.push_back(1.0f);
            }
        }
        llama_clsv2_woodbury_stats ws;
        if (llama_clsv2_woodbury_adapt(&bridge, &tap_ctx, doc_tokens_keep, tpos, tw,
                                       lo, hi, woodbury_eta, woodbury_max_fro,
                                       woodbury_path, &ws)) {
            printf("[clsv2] woodbury_lora: layers=%d tensors=%d (%d-%d) rank=%d solve_ms=%.2f max_fro=%.5f path=%s\n",
                   ws.layers_adapted, ws.tensors_adapted, lo, hi, ws.rank, ws.solve_ms, ws.max_fro_norm, woodbury_path.c_str());
            woodbury_lora = llama_adapter_lora_init(model, woodbury_path.c_str());
            if (woodbury_lora) {
                float scale = 1.0f;
                llama_set_adapters_lora(ctx, &woodbury_lora, 1, &scale);
                printf("[clsv2] woodbury_lora attached natively via llama_set_adapters_lora()\n");
            } else {
                fprintf(stderr, "[llama-clsv2] failed to attach woodbury lora %s\n", woodbury_path.c_str());
            }
        }
    }

    clsv2_session_t sess;
    if (clsv2_materialize_session(&backend, &reg, &sess) != CLSV2_OK) {
        fprintf(stderr, "[llama-clsv2] materialize_session failed\n");
        clsv2_register_free(&reg);
        llama_backend_free();
        return 1;
    }
    printf("[clsv2] materialized session KV for %zu hippocampus tokens (prefill_calls=%llu, neocortex_active=%d)\n",
           sess.kv.num_tokens, (unsigned long long)sess.kv.prefill_calls,
           bridge.has_active_adapter ? 1 : 0);

    double j_query_ms = 0.0, j_gen_ms = 0.0, j_ttft_ms = 0.0;
    int32_t j_gen_tokens = 0;
    std::string j_answer, j_qspill = "WITHIN_CAPACITY";
    bool j_escalate = false;
    if (!query_str.empty()) {
        std::string full_q = "\n\nQuestion: " + query_str + "\nAnswer:";
        auto qtok = tokenize_str(bridge.vocab, full_q, false);
        clsv2_query_result_t qres;
        const double t_q0 = cli_now_ms();
        if (clsv2_query(&backend, &sess, qtok.data(), qtok.size(), nullptr, 0, &qres) != CLSV2_OK) {
            fprintf(stderr, "[llama-clsv2] clsv2_query failed\n");
            clsv2_session_free(&sess);
            clsv2_register_free(&reg);
            llama_backend_free();
            return 1;
        }
        int32_t max_new = (params.n_predict > 0) ? params.n_predict : 32;
        double gen_ms = 0.0;
        int32_t n_gen = 0;
        std::string answer = llama_clsv2_generate(&bridge, &sess, qtok, max_new, &gen_ms, &n_gen);
        j_ttft_ms = cli_now_ms() - t_q0 - (n_gen > 1 ? gen_ms * (double)(n_gen - 1) / (double)n_gen : 0.0);
        j_query_ms = qres.latency_ms;
        j_gen_ms = gen_ms;
        j_gen_tokens = n_gen;
        j_answer = answer;
        j_qspill = clsv2_spill_status_name(qres.spill.status);
        j_escalate = qres.spill.should_escalate_to_ol;
        printf("[clsv2] query_spill=%s escalate=%d query_ms=%.1f ttft_ms=%.1f gen_tokens=%d gen_ms=%.1f (%.2f tok/s) peak_rss_mb=%.1f\n",
               j_qspill.c_str(), j_escalate ? 1 : 0, qres.latency_ms, j_ttft_ms,
               n_gen, gen_ms, gen_ms > 0.0 ? (1000.0 * n_gen / gen_ms) : 0.0,
               cli_peak_rss_mb());
        printf("[clsv2] answer: %s\n", answer.c_str());
        clsv2_query_result_free(&qres);
    }

    if (!json_out_path.empty()) {
        std::ofstream ofs(json_out_path);
        ofs << "{\n"
            << "  \"mode\": \"" << (j_has_gputtt ? "clsv2_gputtt" : "clsv2") << "\",\n"
            << "  \"total_tokens\": " << (uint64_t)reg.meta.total_tokens << ",\n"
            << "  \"n_ctx\": " << llama_n_ctx(ctx) << ",\n"
            << "  \"register_bytes\": " << (unsigned long long)clsv2_register_exact_bytes(&reg) << ",\n"
            << "  \"neocortex_bytes\": " << (unsigned long long)clsv2_packed_neocortex_exact_bytes(&reg.neocortex) << ",\n"
            << "  \"hippocampus_tokens\": " << reg.hippocampus.num_tokens << ",\n"
            << "  \"hippocampus_cap\": " << reg.hippocampus.token_capacity << ",\n"
            << "  \"noise_shed_ratio\": " << reg.meta.noise_shed_ratio << ",\n"
            << "  \"spill_status\": \"" << clsv2_spill_status_name(sdec.status) << "\",\n"
            << "  \"query_spill_status\": \"" << j_qspill << "\",\n"
            << "  \"escalate\": " << (j_escalate ? "true" : "false") << ",\n"
            << "  \"prefill_ms\": " << reg.meta.prefill_ms << ",\n"
            << "  \"prefill_tok_s\": " << (reg.meta.prefill_ms > 0.0 ? (1000.0 * reg.meta.total_tokens / reg.meta.prefill_ms) : 0.0) << ",\n"
            << "  \"query_ms\": " << j_query_ms << ",\n"
            << "  \"ttft_ms\": " << j_ttft_ms << ",\n"
            << "  \"gen_tokens\": " << j_gen_tokens << ",\n"
            << "  \"gen_ms\": " << j_gen_ms << ",\n"
            << "  \"gen_tok_s\": " << (j_gen_ms > 0.0 ? (1000.0 * j_gen_tokens / j_gen_ms) : 0.0) << ",\n"
            << "  \"peak_rss_mb\": " << cli_peak_rss_mb() << ",\n"
            << "  \"hmac_verified\": " << (hmac_ok ? "true" : "false") << ",\n"
            << "  \"has_gputtt\": " << (j_has_gputtt ? "true" : "false") << ",\n"
            << "  \"gputtt_device\": \"" << json_escape(j_gs.vk_device) << "\",\n"
            << "  \"gputtt_layers\": " << j_gs.layers_adapted << ",\n"
            << "  \"gputtt_tensors\": " << j_gs.tensors_adapted << ",\n"
            << "  \"gputtt_chunks_trained\": " << j_gs.chunks_trained << ",\n"
            << "  \"gputtt_chunks_hab\": " << j_gs.chunks_habituated << ",\n"
            << "  \"gputtt_fwd_ms\": " << j_gs.npu_fwd_ms << ",\n"
            << "  \"gputtt_bwd_ms\": " << j_gs.gpu_bwd_ms << ",\n"
            << "  \"gputtt_wall_ms\": " << j_gs.wall_ms << ",\n"
            << "  \"gputtt_overlap\": " << j_gs.overlap_ratio << ",\n"
            << "  \"gputtt_ssd_mb\": " << j_gs.ssd_mb_written << ",\n"
            << "  \"gputtt_max_fro\": " << j_gs.max_fro_norm << ",\n"
            << "  \"gputtt_clamps\": " << j_gs.trust_clamps << ",\n"
            << "  \"base_nll\": " << j_base_nll << ",\n"
            << "  \"adapted_nll\": " << j_adapted_nll << ",\n"
            << "  \"anchor_gen\": \"" << json_escape(j_anchor_gen) << "\",\n"
            << "  \"answer\": \"" << json_escape(j_answer) << "\"\n"
            << "}\n";
    }

    clsv2_session_free(&sess);
    if (woodbury_lora) llama_adapter_lora_free(woodbury_lora);
    clsv2_register_free(&reg);
    llama_backend_free();
    return 0;
}
