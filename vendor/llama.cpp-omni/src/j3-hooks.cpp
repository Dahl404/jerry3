// J3 residual-stream capture + steering hooks (W3 §4, R6/R7/R8).
//
// Layer convention (standard J3): J3 layer L = residual entering block L (pre-norm).
//   - capture L reads t_layer_inp[L] (recorded by the arch at the top of its
//     layer loop); the last token row of the ubatch is copied to cap_buf[L].
//   - steer L is built by llm_graph_context::build_cvec(cur, il) with L = il+1,
//     i.e. after block L-1's residual add (the stock cvec slot il = L-1).
//
// With capture off and steering cleared (or amp == 0) this file does not add
// any graph nodes, so the graph is byte-identical to a build without J3.

#include "j3-hooks.h"

#include "llama-context.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <vector>

j3_hooks::j3_hooks(const llama_model & model_) : model(&model_) {
    n_layer = (int32_t) model_.hparams.n_layer;
    n_embd  = (int32_t) model_.hparams.n_embd;
    dirs.assign((size_t) n_layer, nullptr);
    gain_t.assign((size_t) n_layer, nullptr);
    dir_dot.assign((size_t) n_layer, 0.0f);
    cap_buf.assign((size_t) n_layer * (size_t) n_embd, 0.0f);
    cap_have.assign((size_t) n_layer, 0);
    cap_layer_ok.assign((size_t) n_layer, 1);
}

void j3_hooks::note_capture_missing(int L) const {
    if (L < 0 || L >= n_layer || L >= (int) cap_layer_ok.size()) {
        return;
    }
    if (cap_layer_ok[L]) {
        cap_layer_ok[L] = 0;
        if (!cap_warned) {
            cap_warned = true;
            LLAMA_LOG_WARN("%s: arch has no t_layer_inp for J3 layer %d; capture unsupported for that layer\n",
                           __func__, L);
        }
    }
}

bool j3_hooks::alloc_dirs() {
    if (dirs_allocated) {
        return true;
    }
    if (n_layer < 2 || model == nullptr) {
        return false;
    }

    dirs.assign((size_t) n_layer, nullptr);
    gain_t.assign((size_t) n_layer, nullptr);
    dir_dot.assign((size_t) n_layer, 0.0f);

    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it != ctx_map.end()) {
            return it->second;
        }
        ggml_init_params params = {
            /*.mem_size   =*/ 2 * (size_t) n_layer * ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context * ctx = ggml_init(params);
        if (!ctx) {
            return nullptr;
        }
        ctx_map[buft] = ctx;
        ctxs.emplace_back(ctx);
        return ctx;
    };

    for (int il = 1; il < n_layer; ++il) {
        ggml_backend_buffer_type_t buft = model->select_buft(il - 1);
        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for J3 direction\n", __func__);
            ctxs.clear();
            bufs.clear();
            dirs.assign((size_t) n_layer, nullptr);
            gain_t.assign((size_t) n_layer, nullptr);
            return false;
        }
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_embd);
        dirs[il] = t;
        ggml_tensor * g = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        gain_t[il] = g;
    }

    bufs.reserve(ctx_map.size());
    for (auto & it : ctx_map) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(it.second, it.first);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for J3 directions\n", __func__);
            ctxs.clear();
            bufs.clear();
            dirs.assign((size_t) n_layer, nullptr);
            gain_t.assign((size_t) n_layer, nullptr);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        bufs.emplace_back(buf);
    }

    gain = 1.0f;
    for (int il = 0; il < n_layer; ++il) {
        if (gain_t[il] != nullptr) {
            ggml_backend_tensor_set(gain_t[il], &gain, 0, sizeof(float));
        }
    }

    dirs_allocated = true;
    return true;
}

void j3_hooks::set_dirs(const float * vectors, int il_lo, int il_hi) {
    std::vector<float> row_norm((size_t) n_embd);
    for (int il = il_lo; il <= il_hi; ++il) {
        const float * row = vectors + (size_t) il * (size_t) n_embd;
        double sum_sq = 0.0;
        for (int i = 0; i < n_embd; ++i) {
            sum_sq += (double) row[i] * (double) row[i];
        }
        const double rms = std::sqrt(sum_sq / (double) n_embd);
        if (std::isfinite(rms) && rms > 1e-12) {
            const double inv = 1.0 / rms;
            double dot = 0.0;
            for (int i = 0; i < n_embd; ++i) {
                const double v = (double) row[i] * inv;
                row_norm[i] = (float) v;
                dot += v * v;
            }
            dir_dot[il] = (float) dot;
        } else {
            std::fill(row_norm.begin(), row_norm.end(), 0.0f);
            dir_dot[il] = 0.0f;
        }
        if (dirs[il] != nullptr) {
            ggml_backend_tensor_set(dirs[il], row_norm.data(), 0, (size_t) n_embd * sizeof(float));
        }
    }
}

void j3_hooks::write_gain(float g) {
    gain = g;
    const size_t n = std::min((size_t) n_layer, gain_t.size());
    for (size_t il = 0; il < n; ++il) {
        if (gain_t[il] != nullptr) {
            ggml_backend_tensor_set(gain_t[il], &gain, 0, sizeof(float));
        }
    }
}

ggml_tensor * j3_hooks::apply(ggml_context * ctx, ggml_tensor * x, int L) const {
    if (ctx == nullptr || x == nullptr || L < 0 || L >= n_layer) {
        return x;
    }
    if (x->ne[0] != n_embd || dirs[L] == nullptr || dir_dot[L] <= 0.0f) {
        return x;
    }
    if (decode_only && x->ne[1] > 1) {
        return x; // no steering during prefill
    }
    const float amp_l = amp; // baked into the graph in v1
    if (amp_l == 0.0f) {
        return x;
    }

    ggml_tensor * d = dirs[L];
    ggml_tensor * dir2 = ggml_repeat(ctx, d, x); // [n_embd, T]
    ggml_tensor * gain2 = gain_t[L] != nullptr ? ggml_repeat(ctx, gain_t[L], x) : nullptr;

    switch (mode) {
        case J3_STEER_ADD:
        case J3_STEER_SUB:
            {
                // rms(x) per token row: sum_rows(sqr(x)) -> [1, T]
                ggml_tensor * sq   = ggml_sqr(ctx, x);
                ggml_tensor * sum  = ggml_sum_rows(ctx, sq);
                ggml_tensor * mean = ggml_scale(ctx, sum, 1.0f / (float) n_embd);
                ggml_tensor * rms  = ggml_sqrt(ctx, mean);
                ggml_tensor * rms2 = ggml_repeat(ctx, rms, x);
                ggml_tensor * delta = ggml_mul(ctx, dir2, rms2);
                delta = ggml_scale(ctx, delta, amp_l);
                if (gain2 != nullptr) {
                    delta = ggml_mul(ctx, delta, gain2);
                }
                return mode == J3_STEER_ADD ? ggml_add(ctx, x, delta) : ggml_sub(ctx, x, delta);
            }
        case J3_STEER_ABLATE:
            {
                // coef = -amp * (x.d) / (d.d) per row; x' = x + coef * d
                ggml_tensor * prod  = ggml_mul(ctx, x, dir2);
                ggml_tensor * dot   = ggml_sum_rows(ctx, prod);
                ggml_tensor * coef  = ggml_scale(ctx, dot, -amp_l / dir_dot[L]);
                ggml_tensor * coef2 = ggml_repeat(ctx, coef, x);
                ggml_tensor * delta = ggml_mul(ctx, coef2, dir2);
                if (gain2 != nullptr) {
                    delta = ggml_mul(ctx, delta, gain2);
                }
                return ggml_add(ctx, x, delta);
            }
        default:
            return x;
    }
}

int j3_hooks::capture_start(int il_lo, int il_hi) {
    if (il_lo < 0 || il_hi < il_lo || il_hi >= n_layer) {
        return J3_ERR_SHAPE;
    }
    cap_lo = il_lo;
    cap_hi = il_hi;
    cap_active = true;
    cap_buf.assign((size_t) n_layer * (size_t) n_embd, 0.0f);
    cap_have.assign((size_t) n_layer, 0);
    cap_layer_ok.assign((size_t) n_layer, 1);
    cap_warned = false;
    ++gen;
    return J3_OK;
}

int j3_hooks::capture_fetch(int il, float * out, size_t n) const {
    if (out == nullptr || n != (size_t) n_embd) {
        return J3_ERR_SHAPE;
    }
    if (!cap_active || il < cap_lo || il > cap_hi || il < 0 || il >= n_layer) {
        return J3_ERR_UNSUPPORTED;
    }
    if (il >= (int) cap_layer_ok.size() || !cap_layer_ok[il] ||
        il >= (int) cap_have.size() || !cap_have[il] ||
        (size_t) il * (size_t) n_embd + (size_t) n_embd > cap_buf.size()) {
        return J3_ERR_UNSUPPORTED;
    }
    std::memcpy(out, cap_buf.data() + (size_t) il * (size_t) n_embd, (size_t) n_embd * sizeof(float));
    return J3_OK;
}

int j3_hooks::capture_stop() {
    const bool changed = cap_active || cap_lo >= 0 || cap_hi >= 0 || !cap_buf.empty();
    cap_active = false;
    cap_lo = -1;
    cap_hi = -1;
    cap_buf.clear();
    cap_buf.shrink_to_fit();
    cap_have.clear();
    cap_layer_ok.clear();
    cap_warned = false;
    if (changed) {
        ++gen;
    }
    return J3_OK;
}

int j3_hooks::set_steer(int il_lo, int il_hi, const float * vectors, int n_layers, int n_embd_arg,
                        float amp_arg, j3_steer_mode mode_arg) {
    if (n_embd_arg != n_embd) {
        return J3_ERR_SHAPE;
    }
    if (vectors == nullptr) {
        return J3_ERR_INVALID;
    }
    if (mode_arg != J3_STEER_ADD && mode_arg != J3_STEER_SUB && mode_arg != J3_STEER_ABLATE) {
        return J3_ERR_INVALID;
    }
    if (!std::isfinite(amp_arg)) {
        return J3_ERR_INVALID;
    }
    if (il_lo < 0 || il_hi < il_lo || il_hi >= n_layer) {
        return J3_ERR_SHAPE;
    }
    if (n_layers <= il_hi) {
        return J3_ERR_SHAPE; // direction rows 0..il_hi must exist
    }
    const int eff_lo = std::max(il_lo, 1); // layer 0 is capture-only (W3 §4.1)
    if (eff_lo > il_hi || n_layer < 2) {
        return J3_ERR_UNSUPPORTED;
    }
    if (!alloc_dirs()) {
        return J3_ERR_NOMEM;
    }

    set_dirs(vectors, eff_lo, il_hi);

    const bool topo_changed =
        !steer_active || steer_lo != eff_lo || steer_hi != il_hi ||
        amp != amp_arg || mode != mode_arg;
    steer_active = true;
    steer_lo = eff_lo;
    steer_hi = il_hi;
    amp = amp_arg;
    mode = mode_arg;
    if (topo_changed) {
        write_gain(1.0f);
        ++gen;
    }
    return J3_OK;
}

int j3_hooks::steer_set_amp(float amp_arg) {
    if (!std::isfinite(amp_arg)) {
        return J3_ERR_INVALID;
    }
    if (!steer_active || !dirs_allocated) {
        return J3_ERR_INVALID;
    }
    if (amp != amp_arg) {
        amp = amp_arg;
        ++gen;
    }
    return J3_OK;
}

int j3_hooks::steer_set_gain(float g_arg) {
    if (!std::isfinite(g_arg) || g_arg < 0.0f) {
        return J3_ERR_INVALID;
    }
    if (!steer_active || !dirs_allocated) {
        return J3_ERR_INVALID;
    }
    const float g = g_arg > 1.0f ? 1.0f : g_arg;
    write_gain(g);
    return J3_OK;
}

int j3_hooks::steer_clear() {
    if (steer_active || steer_lo >= 0 || steer_hi >= 0) {
        steer_active = false;
        steer_lo = -1;
        steer_hi = -1;
        ++gen;
    }
    return J3_OK;
}

void j3_extract_capture(j3_hooks & j3, ggml_backend_sched_t sched, const llm_graph_result * res,
                        int32_t ubatch_tokens) {
    if (!j3.cap_active || sched == nullptr || res == nullptr) {
        return;
    }
    if (j3.decode_only && ubatch_tokens > 1) {
        return; // no emotion capture during prefill
    }
    if (j3.cap_buf.size() < (size_t) j3.n_layer * (size_t) j3.n_embd) {
        return;
    }
    for (int L = j3.cap_lo; L <= j3.cap_hi; ++L) {
        ggml_tensor * t = res->get_layer_inp(L);
        if (t == nullptr) {
            j3.note_capture_missing(L);
            continue;
        }
        if (t->type != GGML_TYPE_F32 || t->ne[0] != j3.n_embd || t->ne[1] < 1) {
            j3.note_capture_missing(L);
            continue;
        }
        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, t);
        if (backend == nullptr) {
            continue;
        }
        const size_t off    = (size_t) (t->ne[1] - 1) * (size_t) t->nb[1];
        const size_t nbytes = (size_t) j3.n_embd * sizeof(float);
        float * dst = j3.cap_buf.data() + (size_t) L * (size_t) j3.n_embd;
        ggml_backend_tensor_get_async(backend, t, dst, off, nbytes);
        j3.cap_have[L] = 1;
    }
}

//
// llama_context wiring (declared in llama-context.h)
//

int llama_context::j3_capture_start(int il_lo, int il_hi) {
    if (!j3) {
        return J3_ERR_INVALID;
    }
    const uint64_t g0 = j3->gen;
    const int rc = j3->capture_start(il_lo, il_hi);
    if (j3->gen != g0) {
        sched_need_reserve = true;
    }
    return rc;
}

int llama_context::j3_capture_set_decode_only(bool on) {
    if (!j3) {
        return J3_ERR_INVALID;
    }
    if (j3->decode_only != on) {
        j3->decode_only = on;
        ++j3->gen; // steering topology differs prefill vs decode
        sched_need_reserve = true;
    }
    return J3_OK;
}

int llama_context::j3_capture_fetch(int il, float * out, size_t n) const {
    if (!j3) {
        return J3_ERR_INVALID;
    }
    return j3->capture_fetch(il, out, n);
}

int llama_context::j3_capture_stop() {
    if (!j3) {
        return J3_ERR_INVALID;
    }
    const uint64_t g0 = j3->gen;
    const int rc = j3->capture_stop();
    if (j3->gen != g0) {
        sched_need_reserve = true;
    }
    return rc;
}

int llama_context::j3_steer_set(int il_lo, int il_hi, const float * vectors, int n_layers, int n_embd_arg,
                                float amp_arg, j3_steer_mode mode_arg) {
    if (!j3) {
        return J3_ERR_INVALID;
    }
    const uint64_t g0 = j3->gen;
    const int rc = j3->set_steer(il_lo, il_hi, vectors, n_layers, n_embd_arg, amp_arg, mode_arg);
    if (j3->gen != g0) {
        sched_need_reserve = true;
    }
    return rc;
}

int llama_context::j3_steer_set_amp(float amp_arg) {
    if (!j3) {
        return J3_ERR_INVALID;
    }
    const uint64_t g0 = j3->gen;
    const int rc = j3->steer_set_amp(amp_arg);
    if (j3->gen != g0) {
        sched_need_reserve = true;
    }
    return rc;
}

int llama_context::j3_steer_set_gain(float gain) {
    if (!j3) {
        return J3_ERR_INVALID;
    }
    return j3->steer_set_gain(gain);
}

int llama_context::j3_steer_clear() {
    if (!j3) {
        return J3_ERR_INVALID;
    }
    const uint64_t g0 = j3->gen;
    const int rc = j3->steer_clear();
    if (j3->gen != g0) {
        sched_need_reserve = true;
    }
    return rc;
}

int llama_context::j3_hooks_n_layer() const {
    return j3 ? j3->n_layer : -1;
}

int llama_context::j3_hooks_n_embd() const {
    return j3 ? j3->n_embd : -1;
}

int llama_context::j3_hooks_support() const {
    if (!j3) {
        return 0;
    }
    return (j3->support_capture ? 1 : 0) | (j3->support_steer ? 2 : 0);
}

//
// C API (include/j3_hooks.h)
//

extern "C" {

int j3_capture_start(struct llama_context * ctx, int il_lo, int il_hi) {
    if (!ctx) {
        return J3_ERR_INVALID;
    }
    return ctx->j3_capture_start(il_lo, il_hi);
}

int j3_capture_set_decode_only(struct llama_context * ctx, int on) {
    if (!ctx) {
        return J3_ERR_INVALID;
    }
    return ctx->j3_capture_set_decode_only(on != 0);
}

int j3_capture_fetch(struct llama_context * ctx, int il, float * out, size_t n) {
    if (!ctx) {
        return J3_ERR_INVALID;
    }
    return ctx->j3_capture_fetch(il, out, n);
}

int j3_capture_stop(struct llama_context * ctx) {
    if (!ctx) {
        return J3_ERR_INVALID;
    }
    return ctx->j3_capture_stop();
}

int j3_steer_set(struct llama_context * ctx, int il_lo, int il_hi,
                 const float * vectors, int n_layers, int n_embd,
                 float amp, enum j3_steer_mode mode) {
    if (!ctx) {
        return J3_ERR_INVALID;
    }
    return ctx->j3_steer_set(il_lo, il_hi, vectors, n_layers, n_embd, amp, mode);
}

int j3_steer_set_amp(struct llama_context * ctx, float amp) {
    if (!ctx) {
        return J3_ERR_INVALID;
    }
    return ctx->j3_steer_set_amp(amp);
}

int j3_steer_set_gain(struct llama_context * ctx, float gain) {
    if (!ctx) {
        return J3_ERR_INVALID;
    }
    return ctx->j3_steer_set_gain(gain);
}

int j3_steer_clear(struct llama_context * ctx) {
    if (!ctx) {
        return J3_ERR_INVALID;
    }
    return ctx->j3_steer_clear();
}

int j3_hooks_n_layer(const struct llama_context * ctx) {
    return ctx ? ctx->j3_hooks_n_layer() : -1;
}

int j3_hooks_n_embd(const struct llama_context * ctx) {
    return ctx ? ctx->j3_hooks_n_embd() : -1;
}

int j3_hooks_support(const struct llama_context * ctx) {
    return ctx ? ctx->j3_hooks_support() : 0;
}

} // extern "C"
