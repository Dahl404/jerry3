/* Jerry-3 — thin C ABI glue over the fork's CLS-v2 LLM bridge (W26).
 * See src/cls_bridge.h. llama-clsv2.h (and llama.h through it) stays contained
 * to this TU; llm_jerry.c owns the session handles. */

#include "cls_bridge.h"

#include "llama-clsv2.h"
#include "llama-clsv2-gputtt.h"

#include "ggml.h"
#include "gguf.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

extern "C" void * jerry_cls_bridge_open(struct llama_model * model,
                                        struct llama_context * ctx,
                                        int32_t chunk_sz) {
    if (!model || !ctx) {
        return nullptr;
    }
    const int32_t chunk = chunk_sz > 0 ? chunk_sz : 256;
    llama_clsv2_bridge * br = nullptr;
    try {
        br = new llama_clsv2_bridge(model, ctx, chunk);
    } catch (...) {
        br = nullptr;
    }
    if (!br) {
        fprintf(stderr, "jerry3: cls bridge: open failed (n_vocab=%d n_embd=%d)\n",
                (int) llama_vocab_n_tokens(llama_model_get_vocab(model)),
                (int) llama_model_n_embd(model));
        return nullptr;
    }
    fprintf(stderr,
            "jerry3: cls bridge: open vocab=%d n_embd=%d layers=%d chunk=%d\n",
            (int) br->n_vocab, (int) br->n_embd, (int) llama_model_n_layer(model),
            (int) br->chunk_size);
    return br;
}

extern "C" void jerry_cls_bridge_close(void * bridge) {
    if (!bridge) {
        return;
    }
    delete static_cast<llama_clsv2_bridge *>(bridge);
}

extern "C" int jerry_cls_bridge_backend(void * bridge, clsv2_backend_t * out) {
    if (!out) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    if (!bridge) {
        return -1;
    }
    *out = llama_clsv2_make_backend(static_cast<llama_clsv2_bridge *>(bridge));
    return 0;
}

/* ---- cb_eval tap + gputtt ------------------------------------------------- */

extern "C" void * jerry_cls_tap_create(void) {
    try {
        return new llama_clsv2_tap_ctx();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void jerry_cls_tap_destroy(void * tap) {
    delete static_cast<llama_clsv2_tap_ctx *>(tap);
}

extern "C" bool jerry_cls_tap_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    return llama_clsv2_tap_cb(t, ask, user_data);
}

extern "C" int jerry_cls_bridge_gputtt(void * bridge, void * tap,
                                       const int32_t * tokens, size_t n,
                                       const jerry_cls_gputtt_cfg_t * cfg,
                                       jerry_cls_gputtt_stats_t * out) {
    if (out) {
        memset(out, 0, sizeof(*out));
    }
    if (!bridge || !tap || !tokens || n == 0 || !cfg || !cfg->model_path ||
        !cfg->out_gguf_path) {
        return 1;
    }
    std::vector<int32_t> toks(tokens, tokens + n);
    llama_clsv2_gputtt_config gc;
    gc.layer_lo      = cfg->layer_lo;
    gc.layer_hi      = cfg->layer_hi;
    gc.rank          = (uint32_t) (cfg->rank > 0 ? cfg->rank : 8);
    gc.lr            = cfg->lr > 0.0f ? cfg->lr : 3e-4f;
    gc.model_path    = cfg->model_path;
    gc.slab_dir      = cfg->slab_dir ? cfg->slab_dir : "";
    gc.out_gguf_path = cfg->out_gguf_path;
    gc.init_gguf_path = cfg->init_gguf_path ? cfg->init_gguf_path : "";
    llama_clsv2_gputtt_stats gs;
    const bool ok = llama_clsv2_gputtt_run(
        static_cast<llama_clsv2_bridge *>(bridge),
        static_cast<llama_clsv2_tap_ctx *>(tap),
        toks, gc, &gs);
    if (out) {
        out->chunks_total      = gs.chunks_total;
        out->chunks_trained    = gs.chunks_trained;
        out->chunks_habituated = gs.chunks_habituated;
        out->layers_adapted    = gs.layers_adapted;
        out->tensors_adapted   = gs.tensors_adapted;
        out->rank              = gs.rank;
        out->trust_clamps      = gs.trust_clamps;
        out->leftover_slabs    = gs.leftover_slabs;
        out->npu_fwd_ms        = gs.npu_fwd_ms;
        out->gpu_bwd_ms        = gs.gpu_bwd_ms;
        out->wall_ms           = gs.wall_ms;
        out->overlap_ratio     = gs.overlap_ratio;
        out->ssd_mb_written    = gs.ssd_mb_written;
        out->first_loss        = gs.first_loss;
        out->last_loss         = gs.last_loss;
        out->max_fro_norm      = gs.max_fro_norm;
        out->init_resumed      = gs.init_resumed;
        out->init_tensors      = gs.init_tensors;
        out->init_projs        = gs.init_projs;
        out->init_fallback     = gs.init_fallback;
        out->init_max_fro_norm = gs.init_max_fro_norm;
        snprintf(out->vk_device, sizeof(out->vk_device), "%s", gs.vk_device.c_str());
    }
    return ok ? 0 : 1;
}

extern "C" void * jerry_cls_lora_load(struct llama_model * model, const char * path) {
    if (!model || !path || !*path) {
        return nullptr;
    }
    return llama_adapter_lora_init(model, path);
}

extern "C" int jerry_cls_lora_set(struct llama_context * ctx, void ** handles,
                                  const float * scales, size_t n) {
    if (!ctx) {
        return -1;
    }
    std::vector<llama_adapter_lora *> adapters;
    std::vector<float> scale_vals;
    adapters.reserve(n);
    scale_vals.reserve(n);
    if (handles && scales) {
        for (size_t i = 0; i < n; ++i) {
            if (!handles[i] || scales[i] == 0.0f) {
                continue;
            }
            adapters.push_back(static_cast<llama_adapter_lora *>(handles[i]));
            scale_vals.push_back(scales[i]);
        }
    }
    if (adapters.empty()) {
        llama_set_adapters_lora(ctx, nullptr, 0, nullptr);
        return 0;
    }
    return llama_set_adapters_lora(ctx, adapters.data(), adapters.size(),
                                   scale_vals.data()) == 0 ? 0 : -1;
}

extern "C" void jerry_cls_lora_free(void * lora) {
    if (lora) {
        llama_adapter_lora_free(static_cast<llama_adapter_lora *>(lora));
    }
}

extern "C" void * jerry_cls_lora_attach(struct llama_model * model,
                                        struct llama_context * ctx,
                                        const char * out_gguf_path) {
    if (!model || !ctx || !out_gguf_path || !*out_gguf_path) {
        return nullptr;
    }
    llama_adapter_lora * lora = static_cast<llama_adapter_lora *>(
        jerry_cls_lora_load(model, out_gguf_path));
    if (!lora) {
        return nullptr;
    }
    float scale = 1.0f;
    void * handle = lora;
    if (jerry_cls_lora_set(ctx, &handle, &scale, 1) != 0) {
        llama_adapter_lora_free(lora);
        return nullptr;
    }
    return lora;
}

extern "C" void jerry_cls_lora_detach(struct llama_context * ctx, void * lora) {
    if (!lora) {
        return;
    }
    if (ctx) {
        llama_set_adapters_lora(ctx, nullptr, 0, nullptr);
    }
    jerry_cls_lora_free(lora);
}

extern "C" int jerry_cls_write_output_lora_gguf(const char * path, const char * arch,
                                               const float * A, const float * B,
                                               uint32_t rank, uint32_t d_in,
                                               uint32_t d_out) {
    if (!path || !*path || !arch || !*arch || !A || !B ||
        rank == 0 || d_in == 0 || d_out == 0) {
        return 1;
    }
    const size_t na = (size_t) rank * (size_t) d_in;
    const size_t nb = (size_t) d_out * (size_t) rank;
    if (na > SIZE_MAX / sizeof(float) || nb > SIZE_MAX / sizeof(float) ||
        na + nb > SIZE_MAX / sizeof(float)) {
        return 1;
    }
    const size_t data_bytes = (na + nb) * sizeof(float);

    struct gguf_context * gctx = gguf_init_empty();
    if (!gctx) {
        return 1;
    }
    gguf_set_val_str(gctx, "general.type", "adapter");
    gguf_set_val_str(gctx, "general.architecture", arch);
    gguf_set_val_str(gctx, "adapter.type", "lora");
    gguf_set_val_f32(gctx, "adapter.lora.alpha", (float) rank);

    struct ggml_init_params gp = { data_bytes + 4096u, nullptr, false };
    struct ggml_context * ctx_t = ggml_init(gp);
    if (!ctx_t) {
        gguf_free(gctx);
        return 1;
    }
    struct ggml_tensor * ta = ggml_new_tensor_2d(ctx_t, GGML_TYPE_F32, d_in, rank);
    struct ggml_tensor * tb = ggml_new_tensor_2d(ctx_t, GGML_TYPE_F32, rank, d_out);
    if (!ta || !tb || !ta->data || !tb->data) {
        ggml_free(ctx_t);
        gguf_free(gctx);
        return 1;
    }
    ggml_set_name(ta, "output.weight.lora_a");
    ggml_set_name(tb, "output.weight.lora_b");
    memcpy(ta->data, A, na * sizeof(float));
    memcpy(tb->data, B, nb * sizeof(float));
    gguf_add_tensor(gctx, ta);
    gguf_add_tensor(gctx, tb);

    const std::string tmp_path = std::string(path) + ".tmp." + std::to_string((long) getpid());
    bool wrote = gguf_write_to_file(gctx, tmp_path.c_str(), false);
    bool renamed = false;
    if (wrote) {
        int tfd = ::open(tmp_path.c_str(), O_RDONLY);
        if (tfd >= 0) {
            if (::fsync(tfd) != 0) {
                wrote = false;
            }
            ::close(tfd);
        } else {
            wrote = false;
        }
        if (wrote && ::rename(tmp_path.c_str(), path) == 0) {
            renamed = true;
        } else if (wrote) {
            fprintf(stderr, "jerry3: cls gen lora: atomic rename failed %s -> %s: %s\n",
                    tmp_path.c_str(), path, strerror(errno));
        }
    }
    if (!renamed) {
        ::unlink(tmp_path.c_str());
    }
    gguf_free(gctx);
    ggml_free(ctx_t);
    return renamed ? 0 : 1;
}

/* ---- W34 model targets (GGUF header parser) ------------------------------ */

namespace {

struct GgufCursor {
    FILE * f = nullptr;
    bool ok = true;
    bool read(void * p, size_t n) {
        if (!ok) return false;
        ok = (fread(p, 1, n, f) == n);
        return ok;
    }
    uint32_t u32() { uint32_t v = 0; read(&v, 4); return v; }
    uint64_t u64() { uint64_t v = 0; read(&v, 8); return v; }
    std::string str() {
        const uint64_t n = u64();
        if (!ok || n > (1ull << 30)) { ok = false; return std::string(); }
        std::string s((size_t) n, '\0');
        if (n) read(&s[0], (size_t) n);
        return s;
    }
    /* Read one scalar (for block_count capture) or skip any value type. */
    void value(uint32_t type, uint64_t * u_out, std::string * s_out) {
        switch (type) {
            case 0: case 1: case 7: { uint8_t v = 0; read(&v, 1); if (u_out) *u_out = v; break; }
            case 2: { uint16_t v = 0; read(&v, 2); if (u_out) *u_out = v; break; }
            case 3: { int16_t v = 0; read(&v, 2); if (u_out) *u_out = (uint64_t) (int64_t) v; break; }
            case 4: { uint32_t v = 0; read(&v, 4); if (u_out) *u_out = v; break; }
            case 5: { int32_t v = 0; read(&v, 4); if (u_out) *u_out = (uint64_t) (int64_t) v; break; }
            case 6: { float v = 0; read(&v, 4); if (u_out) *u_out = (uint64_t) (int64_t) v; break; }
            case 8: { std::string v = str(); if (s_out) *s_out = std::move(v); break; }
            case 9: {
                const uint32_t et = u32();
                const uint64_t cnt = u64();
                for (uint64_t i = 0; i < cnt && ok; ++i) value(et, nullptr, nullptr);
                break;
            }
            case 10: { uint64_t v = 0; read(&v, 8); if (u_out) *u_out = v; break; }
            case 11: { int64_t v = 0; read(&v, 8); if (u_out) *u_out = (uint64_t) v; break; }
            case 12: { double v = 0; read(&v, 8); if (u_out) *u_out = (uint64_t) (int64_t) v; break; }
            default: ok = false;
        }
    }
};

static bool ends_with(const std::string & s, const char * suf) {
    const size_t sl = strlen(suf);
    return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
}

} // namespace

extern "C" int jerry_cls_model_targets(const char * model_path,
                                       clsv2_target_spec_t ** out_specs,
                                       size_t * out_n) {
    if (!model_path || !*model_path || !out_specs || !out_n) return 1;
    *out_specs = nullptr;
    *out_n = 0;

    GgufCursor cur;
    cur.f = fopen(model_path, "rb");
    if (!cur.f) return 1;
    char magic[4];
    if (!cur.read(magic, 4) || memcmp(magic, "GGUF", 4) != 0) {
        fclose(cur.f);
        return 1;
    }
    const uint32_t ver = cur.u32();
    if (ver != 3u) {
        fclose(cur.f);
        return 1;
    }
    const uint64_t n_tensors = cur.u64();
    const uint64_t n_kv = cur.u64();

    std::string arch;
    uint64_t n_layer = 0;
    for (uint64_t i = 0; i < n_kv && cur.ok; ++i) {
        std::string key = cur.str();
        const uint32_t vt = cur.u32();
        uint64_t uval = 0;
        std::string sval;
        const bool want_str = (key == "general.architecture" && vt == 8u);
        const bool want_blk = ends_with(key, ".block_count") && (vt == 4u || vt == 10u);
        cur.value(vt, want_blk ? &uval : nullptr, want_str ? &sval : nullptr);
        if (want_str) arch = std::move(sval);
        if (want_blk && !arch.empty() && key == arch + ".block_count") n_layer = uval;
    }
    if (!cur.ok || arch.empty()) {
        fclose(cur.f);
        return 1;
    }

    std::vector<std::pair<std::string, std::vector<uint64_t>>> tinfos;
    tinfos.reserve((size_t) std::min<uint64_t>(n_tensors, 4096));
    for (uint64_t i = 0; i < n_tensors && cur.ok; ++i) {
        std::string name = cur.str();
        const uint32_t nd = cur.u32();
        std::vector<uint64_t> ne;
        if (nd > 8u) { cur.ok = false; break; }
        ne.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) ne[d] = cur.u64();
        (void) cur.u32();  /* ggml type */
        (void) cur.u64();  /* data offset */
        if (cur.ok) tinfos.emplace_back(std::move(name), std::move(ne));
    }
    fclose(cur.f);
    if (!cur.ok) return 1;

    auto find_ne = [&](const std::string & name, uint64_t * d_in, uint64_t * d_out) -> bool {
        for (const auto & kv : tinfos) {
            if (kv.first == name) {
                if (kv.second.size() < 2) return false;
                *d_in = kv.second[0];
                *d_out = kv.second[1];
                return true;
            }
        }
        return false;
    };
    auto exists = [&](const std::string & name) -> bool {
        for (const auto & kv : tinfos) if (kv.first == name) return true;
        return false;
    };

    if (n_layer == 0) {
        /* Derive from the largest blk.N. index. */
        for (const auto & kv : tinfos) {
            unsigned l = 0;
            if (sscanf(kv.first.c_str(), "blk.%u.", &l) == 1 && (uint64_t) l + 1 > n_layer) {
                n_layer = (uint64_t) l + 1;
            }
        }
    }
    if (n_layer == 0 || n_layer > 2048) return 1;

    /* Reference CLS-v2 DEFAULT_LORA_TARGETS are attention projections only
     * (q/k/v/o_proj + hybrid in_proj/out_proj); MLP gate/up/down are never
     * adapted. MiniCPM equivalents: attn_q/k/v/output. */
    clsv2_target_spec_t * specs = (clsv2_target_spec_t *) calloc(
        (size_t) n_layer * 4u, sizeof(*specs));
    if (!specs) return 1;
    size_t n = 0;
    for (uint64_t l = 0; l < n_layer; ++l) {
        char name[64];
        const char * base[4] = { "attn_q", "attn_k", "attn_v", "attn_output" };
        for (int j = 0; j < 4; ++j) {
            snprintf(name, sizeof(name), "blk.%u.%s.weight", (unsigned) l, base[j]);
            uint64_t di = 0, dout = 0;
            if (!find_ne(name, &di, &dout) || di == 0 || dout == 0 ||
                di > 65536 || dout > 65536) {
                fprintf(stderr, "jerry3: cls targets: missing projection %s\n", name);
                free(specs);
                return 1;
            }
            clsv2_target_spec_t & t = specs[n++];
            snprintf(t.name, sizeof(t.name), "%s", name);
            t.d_in = (uint32_t) di;
            t.d_out = (uint32_t) dout;
        }
    }
    *out_specs = specs;
    *out_n = n;
    return 0;
}

/* ---- W34 adapter-array gputtt -------------------------------------------- */

static void fill_gputtt_stats(const llama_clsv2_gputtt_stats & gs,
                              jerry_cls_gputtt_stats_t * out) {
    if (!out) return;
    out->chunks_total      = gs.chunks_total;
    out->chunks_trained    = gs.chunks_trained;
    out->chunks_habituated = gs.chunks_habituated;
    out->layers_adapted    = gs.layers_adapted;
    out->tensors_adapted   = gs.tensors_adapted;
    out->rank              = gs.rank;
    out->trust_clamps      = gs.trust_clamps;
    out->leftover_slabs    = gs.leftover_slabs;
    out->npu_fwd_ms        = gs.npu_fwd_ms;
    out->gpu_bwd_ms        = gs.gpu_bwd_ms;
    out->wall_ms           = gs.wall_ms;
    out->overlap_ratio     = gs.overlap_ratio;
    out->ssd_mb_written    = gs.ssd_mb_written;
    out->first_loss        = gs.first_loss;
    out->last_loss         = gs.last_loss;
    out->max_fro_norm      = gs.max_fro_norm;
    out->init_resumed      = gs.init_resumed;
    out->init_tensors      = gs.init_tensors;
    out->init_projs        = gs.init_projs;
    out->init_fallback     = gs.init_fallback;
    out->init_max_fro_norm = gs.init_max_fro_norm;
    snprintf(out->vk_device, sizeof(out->vk_device), "%s", gs.vk_device.c_str());
}

extern "C" int jerry_cls_bridge_gputtt_adapters(void * bridge, void * tap,
                                                const int32_t * tokens, size_t n,
                                                const jerry_cls_gputtt_cfg_t * cfg,
                                                clsv2_lora_adapter_t * adapters,
                                                size_t n_adapters,
                                                jerry_cls_gputtt_stats_t * out) {
    if (out) memset(out, 0, sizeof(*out));
    if (!bridge || !tap || !tokens || n == 0 || !cfg || !cfg->model_path ||
        !adapters || n_adapters == 0) {
        return 1;
    }
    std::vector<int32_t> toks(tokens, tokens + n);
    llama_clsv2_gputtt_config gc;
    gc.layer_lo        = cfg->layer_lo;
    gc.layer_hi        = cfg->layer_hi;
    gc.rank            = (uint32_t) (cfg->rank > 0 ? cfg->rank : 8);
    gc.lr              = cfg->lr > 0.0f ? cfg->lr : 3e-3f;
    gc.weight_decay    = cfg->weight_decay > 0.0f ? cfg->weight_decay : 0.01f;
    gc.grad_clip       = 1.0f;
    gc.lora_scale      = cfg->lora_scale > 0.0f ? cfg->lora_scale : 1.0f;
    gc.trust_max_norm  = cfg->trust_max_norm > 0.0f ? cfg->trust_max_norm : 0.15f;
    gc.hab_skip_nll    = cfg->hab_skip_nll > 0.0f ? cfg->hab_skip_nll : 0.35f;
    gc.hab_tok_nll     = cfg->hab_tok_nll > 0.0f ? cfg->hab_tok_nll : 0.55f;
    gc.model_path      = cfg->model_path;
    gc.slab_dir        = cfg->slab_dir ? cfg->slab_dir : "";
    gc.out_gguf_path   = cfg->out_gguf_path ? cfg->out_gguf_path : "";
    gc.init_gguf_path  = cfg->init_gguf_path ? cfg->init_gguf_path : "";
    gc.neo_gate        = cfg->neo_gate;
    gc.neo_gate_len    = cfg->neo_gate_len;
    gc.adapters        = adapters;
    gc.num_adapters    = n_adapters;
    llama_clsv2_gputtt_stats gs;
    const bool ok = llama_clsv2_gputtt_run(
        static_cast<llama_clsv2_bridge *>(bridge),
        static_cast<llama_clsv2_tap_ctx *>(tap),
        toks, gc, &gs);
    fill_gputtt_stats(gs, out);
    return ok ? 0 : 1;
}

/* ---- W34 multi-target LoRA GGUF writer ----------------------------------- */

extern "C" int jerry_cls_write_lora_gguf(const char * path, const char * arch,
                                         const clsv2_target_spec_t * targets,
                                         const clsv2_lora_adapter_t * adapters,
                                         size_t n, uint32_t rank, float lora_scale) {
    if (!path || !*path || !arch || !*arch || !targets || !adapters ||
        n == 0 || rank == 0) {
        return 1;
    }
    if (!(lora_scale > 0.0f)) lora_scale = 1.0f;

    size_t total_elems = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!adapters[i].A || !adapters[i].B) return 1;
        if (adapters[i].rank != rank || adapters[i].d_in != targets[i].d_in ||
            adapters[i].d_out != targets[i].d_out) {
            fprintf(stderr, "jerry3: cls lora: shape mismatch at target %s\n",
                    targets[i].name);
            return 1;
        }
        total_elems += (size_t) rank * targets[i].d_in +
                       (size_t) targets[i].d_out * rank;
    }
    if (total_elems > SIZE_MAX / sizeof(float)) return 1;

    struct gguf_context * gctx = gguf_init_empty();
    if (!gctx) return 1;
    gguf_set_val_str(gctx, "general.type", "adapter");
    gguf_set_val_str(gctx, "general.architecture", arch);
    gguf_set_val_str(gctx, "adapter.type", "lora");
    gguf_set_val_f32(gctx, "adapter.lora.alpha", (float) rank * lora_scale);

    struct ggml_init_params gp = {
        total_elems * sizeof(float) + n * 8192u + 65536u, nullptr, false
    };
    struct ggml_context * ctx_t = ggml_init(gp);
    if (!ctx_t) {
        gguf_free(gctx);
        return 1;
    }
    for (size_t i = 0; i < n; ++i) {
        const size_t na = (size_t) rank * targets[i].d_in;
        const size_t nb = (size_t) targets[i].d_out * rank;
        struct ggml_tensor * ta = ggml_new_tensor_2d(ctx_t, GGML_TYPE_F32,
                                                     targets[i].d_in, rank);
        struct ggml_tensor * tb = ggml_new_tensor_2d(ctx_t, GGML_TYPE_F32,
                                                     rank, targets[i].d_out);
        if (!ta || !tb || !ta->data || !tb->data) {
            ggml_free(ctx_t);
            gguf_free(gctx);
            return 1;
        }
        std::string na_name = std::string(targets[i].name) + ".lora_a";
        std::string nb_name = std::string(targets[i].name) + ".lora_b";
        ggml_set_name(ta, na_name.c_str());
        ggml_set_name(tb, nb_name.c_str());
        memcpy(ta->data, adapters[i].A, na * sizeof(float));
        memcpy(tb->data, adapters[i].B, nb * sizeof(float));
        gguf_add_tensor(gctx, ta);
        gguf_add_tensor(gctx, tb);
    }

    const std::string tmp_path = std::string(path) + ".tmp." + std::to_string((long) getpid());
    bool wrote = gguf_write_to_file(gctx, tmp_path.c_str(), false);
    bool renamed = false;
    if (wrote) {
        int tfd = ::open(tmp_path.c_str(), O_RDONLY);
        if (tfd >= 0) {
            if (::fsync(tfd) != 0) wrote = false;
            ::close(tfd);
        } else {
            wrote = false;
        }
        if (wrote && ::rename(tmp_path.c_str(), path) == 0) {
            renamed = true;
        }
    }
    if (!renamed) {
        ::unlink(tmp_path.c_str());
    }
    gguf_free(gctx);
    ggml_free(ctx_t);
    return renamed ? 0 : 1;
}
