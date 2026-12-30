#include "llama-clsv2-gputtt.h"

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "../../vendor/nlohmann/json.hpp"

#ifdef LLAMA_CLSV2_HAS_CUDA
#include "ggml-cuda.h"
#endif
#ifdef LLAMA_CLSV2_HAS_VULKAN
#include "ggml-vulkan.h"
#endif

#include <algorithm>
#include <cstdarg>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <string>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <new>
#include <utility>

/* Stage markers (kept from segfault hunt): flushed, fprintf only. */
static void gputtt_stage(const char * fmt, ...) {
    va_list ap; va_start(ap, fmt);
    fputs("[gpu-ttt][stage] ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr); fflush(stderr);
    va_end(ap);
}

/* Android: RSS is what the LMK sees; log it per layer so OOM growth is
 * visible in ui.log instead of guessed. -1 if unavailable. */
static long gputtt_rss_mb() {
    FILE * f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256]; long kb = -1;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "VmRSS: %ld kB", &kb) == 1) break;
    }
    fclose(f);
    return kb >= 0 ? kb / 1024 : -1;
}
template <typename T>
static void gputtt_release(std::vector<T> & v) { std::vector<T>().swap(v); }
template <typename T>
static bool gputtt_resize(std::vector<T> & v, size_t n, const char * what) {
    try { v.resize(n); return true; }
    catch (const std::bad_alloc &) {
        fprintf(stderr, "[gpu-ttt] OOM allocating %s (%zu elems, rss=%ldMB)\n", what, n, gputtt_rss_mb());
        return false;
    }
}
template <typename T>
static bool gputtt_assign(std::vector<T> & v, size_t n, const T & val, const char * what) {
    try { v.assign(n, val); return true; }
    catch (const std::bad_alloc &) {
        fprintf(stderr, "[gpu-ttt] OOM allocating %s (%zu elems, rss=%ldMB)\n", what, n, gputtt_rss_mb());
        return false;
    }
}

static double gputtt_now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static bool pread_all(int fd, void * dst, size_t nbytes, off_t offset) {
    uint8_t * p = static_cast<uint8_t *>(dst);
    size_t got = 0;
    while (got < nbytes) {
        ssize_t r = pread(fd, p + got, nbytes - got, offset + (off_t)got);
        if (r <= 0) return false;
        got += (size_t)r;
    }
    return true;
}

static ggml_type ggml_type_from_name_str(const std::string & s) {
    for (int t = 0; t < (int) GGML_TYPE_COUNT; ++t) {
        const char * nm = ggml_type_name((ggml_type) t);
        /* layout JSON uses upper case ("Q3_K"); ggml names are "q3_K" */
        if (nm && strcasecmp(s.c_str(), nm) == 0) return (ggml_type) t;
    }
    return GGML_TYPE_COUNT;
}

/* =========================================================================
 * 1. Lazy GGUF weight reader + LES expert layout (0 persistent weight RAM)
 * ========================================================================= */

struct LazyTensorInfo {
    int64_t        ne[4] = {1, 1, 1, 1};
    enum ggml_type type  = GGML_TYPE_F32;
    size_t         file_offset = 0;
    size_t         row_bytes   = 0;
    size_t         total_bytes = 0;
};

struct ExpertTensorDesc {
    std::string    family;
    size_t         offset_in_expert = 0;
    size_t         bytes_per_expert = 0;
    ggml_type      type = GGML_TYPE_COUNT;
};

struct ExpertGroupDesc {
    int         layer         = 0;
    int         expert_begin  = 0;
    int         expert_count  = 0;
    size_t      expert_stride = 0;
    int         n_ff_exp      = 0;
    int         n_expert_used = 0;
    std::string carrier;
    std::vector<ExpertTensorDesc> tensors;
};

class GgufLazyModel {
public:
    bool open(const std::string & path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) return false;

        struct ggml_context * meta_ctx = nullptr;
        struct gguf_init_params gp = { /*no_alloc=*/true, &meta_ctx };
        gctx_ = gguf_init_from_file(path.c_str(), gp);
        if (!gctx_) {
            close();
            return false;
        }
        const size_t data_off = gguf_get_data_offset(gctx_);
        const int64_t nt = gguf_get_n_tensors(gctx_);
        for (int64_t i = 0; i < nt; ++i) {
            const char * name = gguf_get_tensor_name(gctx_, i);
            struct ggml_tensor * t = meta_ctx ? ggml_get_tensor(meta_ctx, name) : nullptr;
            if (!name || !t) continue;
            LazyTensorInfo info;
            for (int d = 0; d < 4; ++d) info.ne[d] = t->ne[d];
            info.type = gguf_get_tensor_type(gctx_, i);
            info.file_offset = data_off + gguf_get_tensor_offset(gctx_, i);
            info.total_bytes = gguf_get_tensor_size(gctx_, i);
            info.row_bytes = t->nb[1];
            tensors_[name] = info;
        }

        auto get_f32_key = [&](std::initializer_list<const char *> keys, float def) -> float {
            for (const char * k : keys) {
                int64_t q = gguf_find_key(gctx_, k);
                if (q >= 0 && gguf_get_kv_type(gctx_, q) == GGUF_TYPE_FLOAT32) {
                    return gguf_get_val_f32(gctx_, q);
                }
            }
            return def;
        };
        auto get_u32_key = [&](std::initializer_list<const char *> keys, int def) -> int {
            for (const char * k : keys) {
                int64_t q = gguf_find_key(gctx_, k);
                if (q < 0) continue;
                enum gguf_type tp = gguf_get_kv_type(gctx_, q);
                if (tp == GGUF_TYPE_UINT32) return (int) gguf_get_val_u32(gctx_, q);
                if (tp == GGUF_TYPE_INT32)  return (int) gguf_get_val_i32(gctx_, q);
            }
            return def;
        };
        rope_freq_base_ = get_f32_key({"minicpm5_moe.rope.freq_base", "llama.rope.freq_base",
                                       "qwen2.rope.freq_base"}, 10000.0f);
        rms_eps_ = get_f32_key({"minicpm5_moe.attention.layer_norm_rms_epsilon",
                                "llama.attention.layer_norm_rms_epsilon",
                                "qwen2.attention.layer_norm_rms_epsilon"}, 1e-5f);
        n_head_ = get_u32_key({"minicpm5_moe.attention.head_count",
                               "llama.attention.head_count",
                               "qwen2.attention.head_count"}, 32);
        n_head_kv_ = get_u32_key({"minicpm5_moe.attention.head_count_kv",
                                  "llama.attention.head_count_kv",
                                  "qwen2.attention.head_count_kv"}, 2);
        n_ctx_train_ = get_u32_key({"minicpm5_moe.context_length",
                                    "llama.context_length"}, 2048);
        n_expert_used_ = get_u32_key({"minicpm5_moe.expert_used_count",
                                      "llama.expert_used_count",
                                      "qwen2.expert_used_count",
                                      "qwen3moe.expert_used_count"}, 0);

        /* Parse les.moe.layout for packed expert carriers. */
        const int64_t key_layout = gguf_find_key(gctx_, "les.moe.layout");
        if (key_layout >= 0) {
            try {
                auto j = nlohmann::json::parse(gguf_get_val_str(gctx_, key_layout));
                for (const auto & L : j.at("layers")) {
                    ExpertGroupDesc gd;
                    gd.layer     = L.at("layer").get<int>();
                    gd.n_ff_exp  = L.value("n_ff_exp", 0);
                    gd.n_expert_used = L.value("n_expert_used", n_expert_used_);
                    for (const auto & G : L.at("groups")) {
                        gd.expert_begin  = G.at("expert_begin").get<int>();
                        gd.expert_count  = G.at("expert_count").get<int>();
                        gd.expert_stride = G.at("expert_stride").get<size_t>();
                        gd.carrier       = G.at("tensor_name").get<std::string>();
                        for (const auto & T : G.at("tensors")) {
                            ExpertTensorDesc td;
                            td.family = T.at("tensor_family").get<std::string>();
                            td.offset_in_expert = T.at("offset_in_expert").get<size_t>();
                            td.bytes_per_expert = T.at("bytes_per_expert").get<size_t>();
                            td.type = ggml_type_from_name_str(T.at("type").get<std::string>());
                            gd.tensors.push_back(td);
                        }
                    }
                    expert_groups_[gd.layer] = gd;
                }
            } catch (const std::exception & e) {
                fprintf(stderr, "[gpu-ttt] failed to parse les.moe.layout: %s\n", e.what());
            }
        }

        if (meta_ctx) ggml_free(meta_ctx);
        return true;
    }

    ~GgufLazyModel() { close(); }

    void close() {
        if (gctx_) { gguf_free(gctx_); gctx_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
    }

    float rope_freq_base() const { return rope_freq_base_; }
    float rms_eps() const { return rms_eps_; }
    int n_head() const { return n_head_; }
    int n_head_kv() const { return n_head_kv_; }
    int n_ctx_train() const { return n_ctx_train_; }
    int n_expert_used() const { return n_expert_used_; }

    const LazyTensorInfo * find(const std::string & name) const {
        auto it = tensors_.find(name);
        return (it == tensors_.end()) ? nullptr : &it->second;
    }

    const ExpertGroupDesc * expert_group(int layer) const {
        auto it = expert_groups_.find(layer);
        return (it == expert_groups_.end()) ? nullptr : &it->second;
    }

    bool read_vec_f32(const std::string & name, std::vector<float> & out_f32) const {
        const auto * info = find(name);
        if (!info || fd_ < 0 || info->type != GGML_TYPE_F32) return false;
        size_t n = (size_t)info->ne[0];
        if (!gputtt_resize(out_f32, n, "read_vec_f32")) return false;
        return pread_all(fd_, out_f32.data(), n * sizeof(float), (off_t)info->file_offset);
    }

    bool read_rows_f32(const std::string & name,
                       int64_t row_start,
                       int64_t row_count,
                       std::vector<float> & out_f32) const {
        const auto * info = find(name);
        if (!info || fd_ < 0 || row_start < 0 || row_count <= 0 ||
            row_start + row_count > info->ne[1]) {
            return false;
        }
        const int64_t cols = info->ne[0];
        if (cols <= 0 || info->row_bytes == 0 ||
            info->row_bytes != ggml_row_size(info->type, cols) ||
            (size_t)(row_start + row_count) > info->total_bytes / info->row_bytes) {
            return false;
        }
        const size_t nbytes = (size_t)row_count * info->row_bytes;
        off_t off = (off_t)(info->file_offset + (size_t)row_start * info->row_bytes);
        if (!gputtt_resize(out_f32, (size_t)(row_count * cols), "read_rows_f32 out")) return false;
        if (info->type == GGML_TYPE_F32) {
            /* direct read: no raw+out double residency */
            return pread_all(fd_, out_f32.data(), nbytes, off);
        }
        std::vector<uint8_t> raw;
        if (!gputtt_resize(raw, nbytes, "read_rows_f32 raw")) return false;
        if (!pread_all(fd_, raw.data(), nbytes, off)) return false;
        const struct ggml_type_traits * traits = ggml_get_type_traits(info->type);
        if (!traits || !traits->to_float) return false;
        for (int64_t r = 0; r < row_count; ++r) {
            traits->to_float(raw.data() + (size_t)r * info->row_bytes,
                             out_f32.data() + (size_t)r * (size_t)cols,
                             cols);
        }
        return true;
    }

    /* Read a whole 2D tensor into a flat float vector (row-major: ne1 rows of ne0). */
    bool read_tensor_f32(const std::string & name, std::vector<float> & out) const {
        const auto * info = find(name);
        if (!info || info->ne[2] != 1 || info->ne[3] != 1) return false;
        return read_rows_f32(name, 0, info->ne[1], out);
    }

    /* Read one packed expert matrix (layout: rows = d_out of length d_in) and dequantize
     * to float (ggml tensor layout [ne0=d_in, ne1=d_out], row-major). */
    bool read_expert_matrix(int layer, int expert, const char * family,
                            int64_t d_in, int64_t d_out,
                            std::vector<float> & out_f32,
                            std::vector<uint8_t> & raw_scratch) const {
        const auto * gd = expert_group(layer);
        if (!gd || fd_ < 0 || expert < gd->expert_begin ||
            expert >= gd->expert_begin + gd->expert_count) {
            return false;
        }
        const ExpertTensorDesc * td = nullptr;
        for (const auto & t : gd->tensors) {
            if (t.family == family) { td = &t; break; }
        }
        if (!td || td->type == GGML_TYPE_COUNT || d_in <= 0 || d_out <= 0) return false;
        const auto * carrier = find(gd->carrier);
        if (!carrier || carrier->type != GGML_TYPE_I8) return false;

        const size_t row_bytes = ggml_row_size(td->type, d_in);
        if ((size_t) row_bytes * (size_t) d_out != td->bytes_per_expert ||
            td->bytes_per_expert != td->bytes_per_expert) {
            fprintf(stderr, "[gpu-ttt] expert %s: row_bytes*d_out=%zu != bytes_per_expert=%zu (type=%s)\n",
                    family, row_bytes * (size_t) d_out, td->bytes_per_expert,
                    ggml_type_name(td->type));
            return false;
        }
        const size_t off_in_carrier = (size_t)(expert - gd->expert_begin) * gd->expert_stride +
                                      td->offset_in_expert;
        if (off_in_carrier + td->bytes_per_expert > carrier->total_bytes) {
            fprintf(stderr, "[gpu-ttt] expert %s: packed offset out of range\n", family);
            return false;
        }
        if (!gputtt_resize(raw_scratch, td->bytes_per_expert, "expert raw")) return false;
        if (!pread_all(fd_, raw_scratch.data(), td->bytes_per_expert,
                       (off_t)(carrier->file_offset + off_in_carrier))) {
            return false;
        }
        const struct ggml_type_traits * traits = ggml_get_type_traits(td->type);
        if (!traits || !traits->to_float) return false;
        if (!gputtt_resize(out_f32, (size_t)(d_in * d_out), "expert matrix")) return false;
        for (int64_t r = 0; r < d_out; ++r) {
            traits->to_float(raw_scratch.data() + (size_t) r * row_bytes,
                             out_f32.data() + (size_t) r * (size_t) d_in,
                             d_in);
        }
        return true;
    }

    bool read_rows_f32_raw(const std::string & name, int64_t row_start, int64_t row_count,
                           std::vector<float> & out) const {
        return read_rows_f32(name, row_start, row_count, out);
    }

private:
    int fd_ = -1;
    struct gguf_context * gctx_ = nullptr;
    float rope_freq_base_ = 10000.0f;
    float rms_eps_ = 1e-5f;
    int n_head_ = 32;
    int n_head_kv_ = 2;
    int n_ctx_train_ = 2048;
    int n_expert_used_ = 0;
    std::map<std::string, LazyTensorInfo> tensors_;
    std::map<int, ExpertGroupDesc> expert_groups_;
};

/* =========================================================================
 * 2. Vulkan0 (Adreno 830) output-layer matmul (for dH from dlogits)
 * ========================================================================= */

class VkMatMulEngine {
public:
    bool init(std::string & out_desc) {
#ifdef LLAMA_CLSV2_HAS_CUDA
        const int n_cu = ggml_backend_cuda_get_device_count();
        if (n_cu > 0) {
            char desc[256] = {0};
            ggml_backend_cuda_get_device_description(0, desc, sizeof(desc));
            vk_ = ggml_backend_cuda_init(0);
            if (vk_) { out_desc = std::string("CUDA0: ") + desc; return true; }
        }
#endif
#ifdef LLAMA_CLSV2_HAS_VULKAN
        const int n_vk = ggml_backend_vk_get_device_count();
        if (n_vk > 0) {
            char desc[256] = {0};
            ggml_backend_vk_get_device_description(0, desc, sizeof(desc));
            vk_ = ggml_backend_vk_init(0);
            if (vk_) { out_desc = desc; return true; }
        }
#endif
        out_desc = "CPU-fallback (GPU unavailable)";
        return true;
    }

    ~VkMatMulEngine() { if (vk_) { ggml_backend_free(vk_); vk_ = nullptr; } }

    bool mul_mat_f32(const float * W, int64_t K, int64_t M,
                     const float * X, int64_t N, float * C_out, bool accumulate) {
        if (!W || !X || !C_out || K <= 0 || M <= 0 || N <= 0) return false;
        if (!vk_) {
            if (!accumulate) memset(C_out, 0, (size_t)(M * N) * sizeof(float));
            for (int64_t n = 0; n < N; ++n) {
                const float * xn = X + n * K;
                float * cn = C_out + n * M;
                for (int64_t m = 0; m < M; ++m) {
                    const float * wm = W + m * K;
                    double acc = 0.0;
                    for (int64_t k = 0; k < K; ++k) acc += (double)wm[k] * (double)xn[k];
                    cn[m] += (float)acc;
                }
            }
            return true;
        }
        const int64_t n_tile = 4;
        for (int64_t n0 = 0; n0 < N; n0 += n_tile) {
            const int64_t nn = std::min(n_tile, N - n0);
            const size_t ctx_size = ggml_tensor_overhead() * 8 + ggml_graph_overhead() + 4096;
            struct ggml_context * ctx = ggml_init({ ctx_size, nullptr, true });
            if (!ctx) return false;
            struct ggml_tensor * tw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
            struct ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, nn);
            struct ggml_tensor * tc = ggml_mul_mat(ctx, tw, tx);
            struct ggml_cgraph * gf = ggml_new_graph(ctx);
            if (!tw || !tx || !tc || !gf) { ggml_free(ctx); return false; }
            ggml_build_forward_expand(gf, tc);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, vk_);
            if (!buf) { ggml_free(ctx); return false; }
            ggml_backend_tensor_set(tw, W, 0, (size_t)(K * M) * sizeof(float));
            ggml_backend_tensor_set(tx, X + n0 * K, 0, (size_t)(K * nn) * sizeof(float));
            enum ggml_status st = ggml_backend_graph_compute(vk_, gf);
            if (st == GGML_STATUS_SUCCESS) {
                if (accumulate) {
                    std::vector<float> tmp((size_t)(M * nn));
                    ggml_backend_tensor_get(tc, tmp.data(), 0, tmp.size() * sizeof(float));
                    for (size_t i = 0; i < tmp.size(); ++i) C_out[n0 * M + i] += tmp[i];
                } else {
                    ggml_backend_tensor_get(tc, C_out + n0 * M, 0, (size_t)(M * nn) * sizeof(float));
                }
            }
            ggml_backend_synchronize(vk_); /* no async use after free */
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            if (st != GGML_STATUS_SUCCESS) return false;
        }
        return true;
    }

    bool mul_mat_transpose_lhs_f32(const float * W, int64_t K, int64_t M,
                                   const float * dY, int64_t N, float * C_out, bool accumulate) {
        if (!W || !dY || !C_out || K <= 0 || M <= 0 || N <= 0) return false;
        if (!vk_) {
            if (!accumulate) memset(C_out, 0, (size_t)(K * N) * sizeof(float));
            for (int64_t n = 0; n < N; ++n) {
                const float * yn = dY + n * M;
                float * cn = C_out + n * K;
                for (int64_t m = 0; m < M; ++m) {
                    const float yv = yn[m];
                    if (yv == 0.0f) continue;
                    const float * wm = W + m * K;
                    for (int64_t k = 0; k < K; ++k) cn[k] += wm[k] * yv;
                }
            }
            return true;
        }
        const int64_t n_tile = 4;
        for (int64_t n0 = 0; n0 < N; n0 += n_tile) {
            const int64_t nn = std::min(n_tile, N - n0);
            const size_t ctx_size = ggml_tensor_overhead() * 8 + ggml_graph_overhead() + 4096;
            struct ggml_context * ctx = ggml_init({ ctx_size, nullptr, true });
            if (!ctx) return false;
            struct ggml_tensor * tw  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
            struct ggml_tensor * twt = ggml_cont(ctx, ggml_transpose(ctx, tw));
            struct ggml_tensor * tdy = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M, nn);
            struct ggml_tensor * tc  = ggml_mul_mat(ctx, twt, tdy);
            struct ggml_cgraph * gf  = ggml_new_graph(ctx);
            if (!tw || !twt || !tdy || !tc || !gf) { ggml_free(ctx); return false; }
            ggml_build_forward_expand(gf, tc);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, vk_);
            if (!buf) { ggml_free(ctx); return false; }
            ggml_backend_tensor_set(tw,  W,  0, (size_t)(K * M) * sizeof(float));
            ggml_backend_tensor_set(tdy, dY + n0 * M, 0, (size_t)(M * nn) * sizeof(float));
            enum ggml_status st = ggml_backend_graph_compute(vk_, gf);
            if (st == GGML_STATUS_SUCCESS) {
                if (accumulate) {
                    std::vector<float> tmp((size_t)(K * nn));
                    ggml_backend_tensor_get(tc, tmp.data(), 0, tmp.size() * sizeof(float));
                    for (size_t i = 0; i < tmp.size(); ++i) C_out[n0 * K + i] += tmp[i];
                } else {
                    ggml_backend_tensor_get(tc, C_out + n0 * K, 0, (size_t)(K * nn) * sizeof(float));
                }
            }
            ggml_backend_synchronize(vk_); /* no async use after free */
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            if (st != GGML_STATUS_SUCCESS) return false;
        }
        return true;
    }

private:
    ggml_backend_t vk_ = nullptr;
};

/* =========================================================================
 * 3. ggml autograd (Vulkan) graph runner + layer builders
 * ========================================================================= */

struct AgRunner {
    ggml_backend_t gpu = nullptr;
    ggml_backend_t cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;
    std::string desc;

    bool init() {
        cpu = ggml_backend_cpu_init();
        if (!cpu) return false;
#ifdef LLAMA_CLSV2_HAS_VULKAN
        if (ggml_backend_vk_get_device_count() > 0) {
            char d[256] = {0};
            ggml_backend_vk_get_device_description(0, d, sizeof(d));
            gpu = ggml_backend_vk_init(0);
            if (gpu) desc = d;
        }
#endif
        if (!gpu) { gpu = cpu; desc = "CPU"; }
        ggml_backend_t bes[2] = { gpu, cpu };
        const int nb = (gpu == cpu) ? 1 : 2;
        sched = ggml_backend_sched_new(bes, nullptr, nb, 8192, false, true);
        return sched != nullptr;
    }

    ~AgRunner() {
        if (sched) ggml_backend_sched_free(sched);
        if (gpu && gpu != cpu) ggml_backend_free(gpu);
        if (cpu) ggml_backend_free(cpu);
    }
};

struct AgGraph {
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * loss = nullptr;
};

static bool ag_begin(AgGraph & g, size_t ctx_bytes, size_t graph_nodes) {
    g.ctx = ggml_init({ ctx_bytes, nullptr, true });
    if (!g.ctx) {
        fprintf(stderr, "[gpu-ttt] OOM ggml ctx %zu bytes rss=%ldMB\n", ctx_bytes, gputtt_rss_mb());
        return false;
    }
    g.gf = ggml_new_graph_custom(g.ctx, graph_nodes, true);
    if (!g.gf) {
        fprintf(stderr, "[gpu-ttt] OOM ggml graph %zu nodes (ctx %zu) rss=%ldMB\n",
                graph_nodes, ctx_bytes, gputtt_rss_mb());
        ggml_free(g.ctx); g.ctx = nullptr;
        return false;
    }
    return true;
}

static bool ag_prepare(AgGraph & g, ggml_backend_sched_t sched) {
    if (!g.loss) return false;
    ggml_set_output(g.loss);
    ggml_set_loss(g.loss);
    ggml_build_forward_expand(g.gf, g.loss);
    ggml_build_backward_expand(g.ctx, g.gf, nullptr);
    ggml_tensor * gL = ggml_graph_get_grad(g.gf, g.loss);
    if (gL) ggml_set_input(gL);
    if (!ggml_backend_sched_alloc_graph(sched, g.gf)) {
        fprintf(stderr, "[gpu-ttt] OOM sched alloc_graph rss=%ldMB\n", gputtt_rss_mb());
        return false;
    }
    ggml_graph_reset(g.gf);
    return true;
}

static bool ag_compute(AgGraph & g, ggml_backend_sched_t sched) {
    return ggml_backend_sched_graph_compute(sched, g.gf) == GGML_STATUS_SUCCESS;
}

static void ag_finish(AgGraph & g, ggml_backend_sched_t sched) {
    ggml_backend_sched_synchronize(sched); /* sync before ctx/buffer reuse or free */
    ggml_backend_sched_reset(sched);
    if (g.ctx) ggml_free(g.ctx);
    g.ctx = nullptr; g.gf = nullptr; g.loss = nullptr;
}

static ggml_tensor * ag_in_f32_2d(ggml_context * ctx, int64_t n0, int64_t n1) {
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1);
    if (t) ggml_set_input(t);
    return t;
}
static ggml_tensor * ag_in_f32_1d(ggml_context * ctx, int64_t n0) {
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n0);
    if (t) ggml_set_input(t);
    return t;
}
static ggml_tensor * ag_in_f16_2d(ggml_context * ctx, int64_t n0, int64_t n1) {
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n0, n1);
    if (t) ggml_set_input(t);
    return t;
}
static ggml_tensor * ag_param_f32(ggml_context * ctx, int64_t n0, int64_t n1) {
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1);
    if (t) { ggml_set_input(t); ggml_set_param(t); }
    return t;
}

static inline void ag_set_f32(ggml_tensor * t, const float * src, size_t n) {
    if (t && t->buffer && src && n) ggml_backend_tensor_set(t, src, 0, n * sizeof(float));
}
static inline void ag_set_f32_vec(ggml_tensor * t, const std::vector<float> & v) {
    ag_set_f32(t, v.data(), v.size());
}
static inline void ag_set_f16_vec(ggml_tensor * t, const std::vector<ggml_fp16_t> & v) {
    if (t && t->buffer && !v.empty())
        ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(ggml_fp16_t));
}
static inline bool ag_get_f32(ggml_tensor * t, float * dst, size_t n) {
    if (!t || !t->buffer || !dst || !n) return false;
    ggml_backend_tensor_get(t, dst, 0, n * sizeof(float));
    return true;
}
static inline bool ag_tensor_contig_f32(const ggml_tensor * t) {
    return t && t->type == GGML_TYPE_F32 &&
           t->nb[0] == sizeof(float) &&
           t->nb[1] == (size_t) t->ne[0] * sizeof(float) &&
           t->nb[2] == (size_t) t->ne[0] * (size_t) t->ne[1] * sizeof(float) &&
           t->nb[3] == (size_t) t->ne[0] * (size_t) t->ne[1] * (size_t) t->ne[2] * sizeof(float);
}

static ggml_tensor * ag_lora(ggml_context * ctx, ggml_tensor * x,
                             ggml_tensor * A, ggml_tensor * B, float scale) {
    return ggml_scale(ctx, ggml_mul_mat(ctx, B, ggml_mul_mat(ctx, A, x)), scale);
}

/* Upload a full 2D GGUF tensor (dequantized) into an F16 graph tensor. */
static bool ag_upload_f16(const GgufLazyModel & gguf, const std::string & name, ggml_tensor * t) {
    if (!t) return false;
    std::vector<float> f;
    if (!gguf.read_tensor_f32(name, f)) return false;
    const size_t nexp = (size_t) t->ne[0] * (size_t) t->ne[1];
    if (f.size() != nexp) {
        fprintf(stderr, "[gpu-ttt] tensor %s size mismatch: %zu vs %zu\n", name.c_str(), f.size(), nexp);
        return false;
    }
    /* Convert in place into first half of f: avoids f32+f16 double residency
     * (largest dense weight ~32MB f32 + 16MB f16). Chunked forward is safe:
     * fp16 output byte offset 2*i always trails f32 input offset 4*i. */
    ggml_fp16_t * h = reinterpret_cast<ggml_fp16_t *>(f.data());
    const int64_t CH = 65536;
    for (size_t i0 = 0; i0 < nexp; i0 += (size_t) CH) {
        const int64_t cn = (int64_t) std::min(nexp - i0, (size_t) CH);
        /* stage chunk first: in-place would clobber unread f32 within chunk */
        float stage[65536];
        memcpy(stage, f.data() + i0, (size_t) cn * sizeof(float));
        ggml_fp32_to_fp16_row(stage, h + i0, cn);
    }
    if (t->buffer) ggml_backend_tensor_set(t, h, 0, nexp * sizeof(ggml_fp16_t));
    return t->buffer != nullptr;
}

static bool ag_upload_f32_tensor(const GgufLazyModel & gguf, const std::string & name, ggml_tensor * t) {
    if (!t) return false;
    std::vector<float> f;
    if (!gguf.read_tensor_f32(name, f)) return false;
    const size_t nexp = (size_t) t->ne[0] * (size_t) t->ne[1];
    if (f.size() != nexp) {
        fprintf(stderr, "[gpu-ttt] tensor %s size mismatch: %zu vs %zu\n", name.c_str(), f.size(), nexp);
        return false;
    }
    ag_set_f32(t, f.data(), f.size());
    return true;
}

struct ProjEntry {
    std::string          name;
    uint32_t             d_in  = 0;
    uint32_t             d_out = 0;
    bool                 valid = false;
    clsv2_lora_adapter_t adapter{};
};

struct LayerProjs {
    int       il = 0;
    ProjEntry q, k, v, o, gate, up, down;
};

static const float CLSV2_W_SCALE_DEFAULT = 3.66f;

struct LayerGrads {
    bool ok = false;
    std::vector<float> gxA[7], gxB[7];
    std::vector<float> gx_in;      /* [N*D] token-major */
    float loss_val = 0.0f;
};

/* Main layer graph: attention (gated GQA + LoRA q/k/v/o) -> residual -> RMSNorm ->
 * shared/dense FFN (SwiGLU + LoRA gate/up/down) + optional MoE router-weight path.
 * Loss = <h1 + ffn_out, dH> + <xn2, Gx_experts> + <wnorm, GW>.
 * Params: 7 LoRA A/B pairs + fake-param x_in (gives dH for the previous layer). */
static bool ag_layer_graph(AgRunner & ag,
                           const GgufLazyModel & gguf,
                           int il, int N,
                           const std::vector<int32_t> & pos_abs,
                           const std::vector<float> & x_in,    /* [N*D] */
                           const std::vector<float> & dH,      /* [N*D] */
                           LayerProjs & lp,
                           float lora_scale,
                           bool is_moe, int n_expert,
                           const std::vector<float> * gx_experts, /* [N*D] or null */
                           const std::vector<float> * gw,         /* [N*E] or null */
                           const std::vector<float> * mask_sel,   /* [N*E] or null */
                           LayerGrads & out,
                           const std::vector<float> * dbg_h1 = nullptr,
                           const std::vector<float> * dbg_xn2 = nullptr,
                           const std::vector<float> * dbg_lout = nullptr) {
    out.ok = false;
    const bool dbg = (dbg_h1 || dbg_xn2 || dbg_lout);

    const LazyTensorInfo * iq = gguf.find(lp.q.name);
    const LazyTensorInfo * ik = gguf.find(lp.k.name);
    const LazyTensorInfo * io = gguf.find(lp.o.name);
    if (!iq || !ik || !io) { fprintf(stderr, "[gpu-ttt] layer %d: missing weight info\n", il); return false; }
    const int64_t D   = iq->ne[0];
    const int64_t DQ  = iq->ne[1];
    const int64_t DKV = ik->ne[1];
    const int n_head = gguf.n_head();
    const int n_head_kv = gguf.n_head_kv();
    const int64_t hd = DQ / n_head;
    if (hd * n_head != DQ || hd * n_head_kv != DKV) {
        fprintf(stderr, "[gpu-ttt] layer %d: bad attention shapes D=%lld DQ=%lld DKV=%lld heads=%d/%d\n",
                il, (long long) D, (long long) DQ, (long long) DKV, n_head, n_head_kv);
        return false;
    }
    const int64_t F = lp.gate.d_out; /* dense or shared-expert FFN width */
    const float eps = gguf.rms_eps();
    const float freq_base = gguf.rope_freq_base();
    const int n_ctx_orig = gguf.n_ctx_train();

    AgGraph g;
    /* Metadata only (no_alloc): graph overhead + ~1024 tensors. Was 64MB
     * malloc/free per layer -- arena retention/fragmentation on Android. */
    if (!ag_begin(g, ggml_graph_overhead_custom(8192, true) +
                     ggml_tensor_overhead() * 1024 + 65536, 8192)) return false;
    ggml_context * ctx = g.ctx;

    /* leaves */
    ggml_tensor * x = ag_param_f32(ctx, D, N); /* x_in */
    ggml_tensor * dh_t = ag_in_f32_2d(ctx, D, N);
    ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N);
    if (pos) ggml_set_input(pos);
    ggml_tensor * mask = ag_in_f32_2d(ctx, N, N);
    ggml_tensor * an_w = ag_in_f32_1d(ctx, D);
    ggml_tensor * fn_w = ag_in_f32_1d(ctx, D);
    if (!x || !dh_t || !pos || !mask || !an_w || !fn_w) {
        fprintf(stderr, "[gpu-ttt] layer %d: OOM leaf tensors rss=%ldMB\n", il, gputtt_rss_mb());
        ag_finish(g, ag.sched); return false;
    }

    auto mk_w = [&](const std::string & name) -> ggml_tensor * {
        const LazyTensorInfo * info = gguf.find(name);
        if (!info) return nullptr;
        return ag_in_f16_2d(ctx, info->ne[0], info->ne[1]);
    };
    ggml_tensor * Wq = mk_w(lp.q.name);
    ggml_tensor * Wk = mk_w(lp.k.name);
    ggml_tensor * Wv = mk_w(lp.v.name);
    ggml_tensor * Wo = mk_w(lp.o.name);
    char bname[96];
    snprintf(bname, sizeof(bname), "blk.%d.attn_gate.weight", il);
    const std::string gate_name = bname; /* bname is reused below (router) */
    ggml_tensor * Wga = mk_w(bname);
    ggml_tensor * Wg = mk_w(lp.gate.name);
    ggml_tensor * Wu = mk_w(lp.up.name);
    ggml_tensor * Wd = mk_w(lp.down.name);
    /* attn_gate is MiniCPM gated-attention only; absent on plain GQA models. */
    if (!Wq || !Wk || !Wv || !Wo || !Wg || !Wu || !Wd) {
        fprintf(stderr, "[gpu-ttt] layer %d: missing weight tensor\n", il);
        ag_finish(g, ag.sched);
        return false;
    }

    /* LoRA params: 7 pairs, shapes [d_in, rank] for A and [rank, d_out] for B */
    ProjEntry * pe[7] = { &lp.q, &lp.k, &lp.v, &lp.o, &lp.gate, &lp.up, &lp.down };
    ggml_tensor * A[7], * B[7];
    for (int j = 0; j < 7; ++j) {
        if (!pe[j]->valid) {
            fprintf(stderr, "[gpu-ttt] layer %d: proj %d invalid\n", il, j);
            ag_finish(g, ag.sched);
            return false;
        }
        A[j] = ag_param_f32(ctx, pe[j]->d_in, pe[j]->adapter.rank);
        B[j] = ag_param_f32(ctx, pe[j]->adapter.rank, pe[j]->d_out);
        if (!A[j] || !B[j]) {
            fprintf(stderr, "[gpu-ttt] layer %d: OOM LoRA param %d rss=%ldMB\n", il, j, gputtt_rss_mb());
            ag_finish(g, ag.sched); return false;
        }
    }

    ggml_tensor * gx_t = nullptr, * gw_t = nullptr, * mask_sel_t = nullptr, * Wr = nullptr;
    if (is_moe) {
        if (!gx_experts || !gw || !mask_sel) { ag_finish(g, ag.sched); return false; }
        snprintf(bname, sizeof(bname), "blk.%d.ffn_gate_inp.weight", il);
        const LazyTensorInfo * ir = gguf.find(bname);
        if (!ir || ir->ne[1] != n_expert || ir->ne[0] != D) {
            fprintf(stderr, "[gpu-ttt] layer %d: router weight shape mismatch\n", il);
            ag_finish(g, ag.sched);
            return false;
        }
        Wr = ag_in_f32_2d(ctx, D, n_expert);
        gx_t = ag_in_f32_2d(ctx, D, N);
        gw_t = ag_in_f32_2d(ctx, n_expert, N);
        mask_sel_t = ag_in_f32_2d(ctx, n_expert, N);
        if (!Wr || !gx_t || !gw_t || !mask_sel_t) {
            fprintf(stderr, "[gpu-ttt] layer %d: OOM router tensors rss=%ldMB\n", il, gputtt_rss_mb());
            ag_finish(g, ag.sched); return false;
        }
    }

    /* ---- graph forward ---- */
    ggml_tensor * xn = ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), an_w);
    ggml_tensor * q = ggml_add(ctx, ggml_mul_mat(ctx, Wq, xn), ag_lora(ctx, xn, A[0], B[0], lora_scale));
    ggml_tensor * k = ggml_add(ctx, ggml_mul_mat(ctx, Wk, xn), ag_lora(ctx, xn, A[1], B[1], lora_scale));
    ggml_tensor * v = ggml_add(ctx, ggml_mul_mat(ctx, Wv, xn), ag_lora(ctx, xn, A[2], B[2], lora_scale));
    ggml_tensor * agate = Wga ? ggml_mul_mat(ctx, Wga, xn) : nullptr;

    ggml_tensor * q3 = ggml_reshape_3d(ctx, q, hd, n_head, N);
    ggml_tensor * k3 = ggml_reshape_3d(ctx, k, hd, n_head_kv, N);
    ggml_tensor * v3 = ggml_reshape_3d(ctx, v, hd, n_head_kv, N);
    q3 = ggml_rope_ext(ctx, q3, pos, nullptr, (int) hd, GGML_ROPE_TYPE_NEOX, n_ctx_orig,
                       freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    k3 = ggml_rope_ext(ctx, k3, pos, nullptr, (int) hd, GGML_ROPE_TYPE_NEOX, n_ctx_orig,
                       freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    ggml_tensor * qp = ggml_permute(ctx, q3, 0, 2, 1, 3);
    ggml_tensor * kp = ggml_permute(ctx, k3, 0, 2, 1, 3);
    ggml_tensor * vp = ggml_permute(ctx, v3, 0, 2, 1, 3);
    ggml_tensor * scores = ggml_mul_mat(ctx, kp, qp);
    ggml_tensor * probs = ggml_soft_max_ext(ctx, scores, mask, 1.0f / sqrtf((float) hd), 0.0f);
    ggml_tensor * vt = ggml_cont(ctx, ggml_permute(ctx, vp, 1, 0, 2, 3));
    ggml_tensor * attn_h = ggml_mul_mat(ctx, vt, probs);
    ggml_tensor * attn_flat = ggml_reshape_2d(ctx,
        ggml_cont(ctx, ggml_permute(ctx, attn_h, 0, 2, 1, 3)), DQ, N);
    ggml_tensor * attn_g = agate ? ggml_mul(ctx, attn_flat, ggml_sigmoid(ctx, agate))
                                 : attn_flat;
    ggml_tensor * ao = ggml_add(ctx, ggml_mul_mat(ctx, Wo, attn_g), ag_lora(ctx, attn_g, A[3], B[3], lora_scale));
    ggml_tensor * h1 = ggml_add(ctx, x, ao);

    ggml_tensor * xn2 = ggml_mul(ctx, ggml_rms_norm(ctx, h1, eps), fn_w);
    ggml_tensor * sg = ggml_add(ctx, ggml_mul_mat(ctx, Wg, xn2), ag_lora(ctx, xn2, A[4], B[4], lora_scale));
    ggml_tensor * su = ggml_add(ctx, ggml_mul_mat(ctx, Wu, xn2), ag_lora(ctx, xn2, A[5], B[5], lora_scale));
    ggml_tensor * sact = ggml_mul(ctx, ggml_silu(ctx, sg), su);
    ggml_tensor * ffn_out = ggml_add(ctx, ggml_mul_mat(ctx, Wd, sact), ag_lora(ctx, sact, A[6], B[6], lora_scale));
    ggml_tensor * lout = ggml_add(ctx, h1, ffn_out);

    ggml_tensor * loss = ggml_sum(ctx, ggml_mul(ctx, lout, dh_t));
    if (is_moe) {
        loss = ggml_add(ctx, loss, ggml_sum(ctx, ggml_mul(ctx, xn2, gx_t)));
        ggml_tensor * logits = ggml_mul_mat(ctx, Wr, xn2);
        ggml_tensor * rp = ggml_sigmoid(ctx, logits);
        ggml_tensor * pm = ggml_mul(ctx, rp, mask_sel_t);
        ggml_tensor * psum = ggml_sum_rows(ctx, pm);
        ggml_tensor * psum_rep = ggml_repeat(ctx, psum, pm);
        ggml_tensor * wnorm = ggml_scale(ctx, ggml_div(ctx, pm, psum_rep), CLSV2_W_SCALE_DEFAULT);
        loss = ggml_add(ctx, loss, ggml_sum(ctx, ggml_mul(ctx, wnorm, gw_t)));
    }
    g.loss = loss;
    if (!loss) {
        fprintf(stderr, "[gpu-ttt] layer %d: OOM graph nodes rss=%ldMB\n", il, gputtt_rss_mb());
        ag_finish(g, ag.sched); return false;
    }

    if (!ag_prepare(g, ag.sched)) {
        fprintf(stderr, "[gpu-ttt] layer %d: ag_prepare failed rss=%ldMB\n", il, gputtt_rss_mb());
        ag_finish(g, ag.sched);
        return false;
    }

    /* ---- upload inputs ---- */
    std::vector<float> maskv;
    if (!gputtt_resize(maskv, (size_t) N * (size_t) N, "attn mask")) { ag_finish(g, ag.sched); return false; }
    for (int qq = 0; qq < N; ++qq)
        for (int kk = 0; kk < N; ++kk)
            maskv[(size_t) kk + (size_t) qq * (size_t) N] = (kk > qq) ? -INFINITY : 0.0f;
    ag_set_f32(mask, maskv.data(), maskv.size());
    ag_set_f32_vec(x, x_in);
    ag_set_f32_vec(dh_t, dH);
    {
        std::vector<int32_t> pv(pos_abs.begin(), pos_abs.begin() + N);
        if (pos->buffer) ggml_backend_tensor_set(pos, pv.data(), 0, pv.size() * sizeof(int32_t));
    }
    std::vector<float> anw, fnw;
    if (!gguf.read_vec_f32(gguf.find(an_w ? "" : "") ? "" : "", anw)) {}
    {
        char nm[96];
        snprintf(nm, sizeof(nm), "blk.%d.attn_norm.weight", il);
        if (!gguf.read_vec_f32(nm, anw)) { ag_finish(g, ag.sched); return false; }
        snprintf(nm, sizeof(nm), "blk.%d.ffn_norm.weight", il);
        if (!gguf.read_vec_f32(nm, fnw)) { ag_finish(g, ag.sched); return false; }
    }
    ag_set_f32_vec(an_w, anw);
    ag_set_f32_vec(fn_w, fnw);

    bool up_ok = ag_upload_f16(gguf, lp.q.name, Wq) &&
                 ag_upload_f16(gguf, lp.k.name, Wk) &&
                 ag_upload_f16(gguf, lp.v.name, Wv) &&
                 ag_upload_f16(gguf, lp.o.name, Wo) &&
                 (!Wga || ag_upload_f16(gguf, gate_name, Wga)) &&
                 ag_upload_f16(gguf, lp.gate.name, Wg) &&
                 ag_upload_f16(gguf, lp.up.name, Wu) &&
                 ag_upload_f16(gguf, lp.down.name, Wd);
    if (!up_ok) {
        fprintf(stderr, "[gpu-ttt] layer %d: weight upload failed\n", il);
        ag_finish(g, ag.sched);
        return false;
    }
    for (int j = 0; j < 7; ++j) {
        clsv2_lora_adapter_t & ad = pe[j]->adapter;
        ag_set_f32(A[j], ad.A, (size_t) ad.rank * ad.d_in);
        ag_set_f32(B[j], ad.B, (size_t) ad.d_out * ad.rank);
    }
    if (is_moe) {
        snprintf(bname, sizeof(bname), "blk.%d.ffn_gate_inp.weight", il);
        if (!ag_upload_f32_tensor(gguf, bname, Wr)) { ag_finish(g, ag.sched); return false; }
        ag_set_f32_vec(gx_t, *gx_experts);
        ag_set_f32_vec(gw_t, *gw);
        ag_set_f32_vec(mask_sel_t, *mask_sel);
    }

    if (!ag_compute(g, ag.sched)) {
        fprintf(stderr, "[gpu-ttt] layer %d: compute failed\n", il);
        ag_finish(g, ag.sched);
        return false;
    }

    /* ---- read grads ---- */
    bool read_ok = true;
    for (int j = 0; j < 7; ++j) {
        clsv2_lora_adapter_t & ad = pe[j]->adapter;
        ggml_tensor * ga = ggml_graph_get_grad(g.gf, A[j]);
        ggml_tensor * gb = ggml_graph_get_grad(g.gf, B[j]);
        if (!ag_tensor_contig_f32(ga) || !ag_tensor_contig_f32(gb)) {
            fprintf(stderr, "[gpu-ttt] layer %d proj %d: non-contiguous/absent LoRA grad\n", il, j);
            read_ok = false; break;
        }
        if (!gputtt_resize(out.gxA[j], (size_t) ad.rank * ad.d_in, "grad A") ||
            !gputtt_resize(out.gxB[j], (size_t) ad.d_out * ad.rank, "grad B")) {
            read_ok = false; break;
        }
        ag_get_f32(ga, out.gxA[j].data(), out.gxA[j].size());
        ag_get_f32(gb, out.gxB[j].data(), out.gxB[j].size());
    }
    if (read_ok) {
        ggml_tensor * gxin = ggml_graph_get_grad(g.gf, x);
        if (!ag_tensor_contig_f32(gxin)) {
            fprintf(stderr, "[gpu-ttt] layer %d: non-contiguous x_in grad (op=%s type=%d nb0=%zu nb1=%zu)\n",
                    il, gxin ? ggml_op_name(gxin->op) : "null", gxin ? (int)gxin->type : -1,
                    (size_t)(gxin ? gxin->nb[0] : 0), (size_t)(gxin ? gxin->nb[1] : 0));
            read_ok = false;
        } else {
            if (!gputtt_resize(out.gx_in, (size_t) N * (size_t) D, "gx_in")) read_ok = false;
            else
            ag_get_f32(gxin, out.gx_in.data(), out.gx_in.size());
        }
    }
    if (dbg) {
        std::vector<float> h1v((size_t) N * D), xn2v((size_t) N * D), lv((size_t) N * D);
        ag_get_f32(h1, h1v.data(), h1v.size());
        ag_get_f32(xn2, xn2v.data(), xn2v.size());
        ag_get_f32(lout, lv.data(), lv.size());
        auto maxdiff = [](const std::vector<float> & a, const std::vector<float> & b) {
            double m = 0; size_t n = std::min(a.size(), b.size());
            for (size_t i = 0; i < n; ++i) {
                double d = fabs((double)a[i] - (double)b[i]);
                if (d > m) m = d;
            }
            return m;
        };
        fprintf(stderr, "[gpu-ttt][dbg] layer %d fwd maxdiff h1=%.3e xn2=%.3e lout=%.3e\n",
                il, dbg_h1 ? maxdiff(h1v, *dbg_h1) : -1.0,
                dbg_xn2 ? maxdiff(xn2v, *dbg_xn2) : -1.0,
                dbg_lout ? maxdiff(lv, *dbg_lout) : -1.0);
    }
    ag_finish(g, ag.sched);
    out.ok = read_ok;
    return read_ok;
}

/* Expert-group VJP graph: per expert e in the group, gather x_e from xn2 (constant
 * leaf marked as param), run the SwiGLU expert FFN with lazily loaded Q3_K weights,
 * loss = <de, dH*w_e>. Grad wrt x_e accumulates into Gx; de values give GW = <de, dH>. */
static bool ag_expert_group_graph(AgRunner & ag,
                                  const GgufLazyModel & gguf,
                                  int il, int N, int D, int F, int n_expert,
                                  const std::vector<int> & exp_ids,
                                  const std::vector<std::vector<int>> & exp_toks,
                                  const std::vector<float> & xn2,     /* [N*D] */
                                  const std::vector<float> & dH,      /* [N*D] */
                                  const std::vector<float> & w_exp,   /* [N*E] */
                                  std::vector<float> & Gx,            /* [N*D] inout */
                                  std::vector<float> & GW) {          /* [N*E] inout */
    if (exp_ids.empty()) return true;

    AgGraph g;
    if (!ag_begin(g, ggml_graph_overhead_custom(4096, true) +
                     ggml_tensor_overhead() * 512 + 65536, 4096)) return false;
    ggml_context * ctx = g.ctx;

    struct Job {
        int e = -1;
        std::vector<int> toks;
        ggml_tensor * Wg = nullptr, * Wu = nullptr, * Wd = nullptr;
        ggml_tensor * xe = nullptr, * dhe = nullptr, * de = nullptr;
    };
    std::vector<Job> jobs;
    jobs.reserve(exp_ids.size());
    ggml_tensor * loss = nullptr;

    for (int e : exp_ids) {
        const std::vector<int> & tl = exp_toks[(size_t) e];
        if (tl.empty()) continue;
        const int n_e = (int) tl.size();
        Job jb;
        jb.e = e;
        jb.toks = tl;
        jb.Wg = ag_in_f16_2d(ctx, D, F);
        jb.Wu = ag_in_f16_2d(ctx, D, F);
        jb.Wd = ag_in_f16_2d(ctx, F, D);
        jb.xe = ag_param_f32(ctx, D, n_e);
        jb.dhe = ag_in_f32_2d(ctx, D, n_e);
        if (!jb.Wg || !jb.Wu || !jb.Wd || !jb.xe || !jb.dhe) {
            fprintf(stderr, "[gpu-ttt] layer %d expert %d: OOM graph tensors rss=%ldMB\n", il, e, gputtt_rss_mb());
            ag_finish(g, ag.sched); return false;
        }
        ggml_tensor * ge = ggml_mul_mat(ctx, jb.Wg, jb.xe);
        ggml_tensor * ue = ggml_mul_mat(ctx, jb.Wu, jb.xe);
        ggml_tensor * act = ggml_mul(ctx, ggml_silu(ctx, ge), ue);
        jb.de = ggml_mul_mat(ctx, jb.Wd, act);
        ggml_tensor * le = ggml_sum(ctx, ggml_mul(ctx, jb.de, jb.dhe));
        if (!ge || !ue || !act || !jb.de || !le) {
            fprintf(stderr, "[gpu-ttt] layer %d expert %d: OOM graph nodes rss=%ldMB\n", il, e, gputtt_rss_mb());
            ag_finish(g, ag.sched); return false;
        }
        loss = loss ? ggml_add(ctx, loss, le) : le;
        if (!loss) { ag_finish(g, ag.sched); return false; }
        jobs.push_back(jb);
    }
    if (!loss) { ag_finish(g, ag.sched); return true; }
    g.loss = loss;

    if (!ag_prepare(g, ag.sched)) {
        fprintf(stderr, "[gpu-ttt] layer %d expert group: ag_prepare failed\n", il);
        ag_finish(g, ag.sched);
        return false;
    }

    std::vector<uint8_t> raw_scratch;
    std::vector<float> wf;
    std::vector<ggml_fp16_t> wh;
    bool ok = true;
    for (auto & jb : jobs) {
        const int n_e = (int) jb.toks.size();
        auto load_w = [&](const char * family, int64_t d_in, int64_t d_out, ggml_tensor * t) -> bool {
            if (!gguf.read_expert_matrix(il, jb.e, family, d_in, d_out, wf, raw_scratch)) return false;
            if (!gputtt_resize(wh, wf.size(), "expert f16")) return false;
            ggml_fp32_to_fp16_row(wf.data(), wh.data(), (int64_t) wf.size());
            ag_set_f16_vec(t, wh);
            return true;
        };
        if (!load_w("ffn_gate_exps", D, F, jb.Wg) ||
            !load_w("ffn_up_exps",   D, F, jb.Wu) ||
            !load_w("ffn_down_exps", F, D, jb.Wd)) {
            fprintf(stderr, "[gpu-ttt] layer %d expert %d: weight load failed\n", il, jb.e);
            ok = false; break;
        }
        std::vector<float> xv, dv;
        if (!gputtt_resize(xv, (size_t) D * n_e, "expert xv") ||
            !gputtt_resize(dv, (size_t) D * n_e, "expert dv")) { ok = false; break; }
        for (int j = 0; j < n_e; ++j) {
            const int t = jb.toks[(size_t) j];
            memcpy(xv.data() + (size_t) j * D, xn2.data() + (size_t) t * D, (size_t) D * sizeof(float));
            const float w = w_exp[(size_t) t * n_expert + jb.e];
            for (int d = 0; d < D; ++d) dv[(size_t) j * D + d] = dH[(size_t) t * D + d] * w;
        }
        ag_set_f32_vec(jb.xe, xv);
        ag_set_f32_vec(jb.dhe, dv);
    }
    /* host weight scratch (~6MB) not needed past upload */
    gputtt_release(wf); gputtt_release(wh); gputtt_release(raw_scratch);
    if (ok && !ag_compute(g, ag.sched)) {
        fprintf(stderr, "[gpu-ttt] layer %d expert group: compute failed rss=%ldMB\n", il, gputtt_rss_mb());
        ok = false;
    }
    if (ok) {
        for (auto & jb : jobs) {
            const int n_e = (int) jb.toks.size();
            ggml_tensor * gxe = ggml_graph_get_grad(g.gf, jb.xe);
            if (!ag_tensor_contig_f32(gxe)) {
                fprintf(stderr, "[gpu-ttt] layer %d expert %d: bad xe grad\n", il, jb.e);
                ok = false; break;
            }
            std::vector<float> gv, yv;
            if (!gputtt_resize(gv, (size_t) D * n_e, "expert gv") ||
                !gputtt_resize(yv, (size_t) D * n_e, "expert yv")) { ok = false; break; }
            ag_get_f32(gxe, gv.data(), gv.size());
            ag_get_f32(jb.de, yv.data(), yv.size());
            for (int j = 0; j < n_e; ++j) {
                const int t = jb.toks[(size_t) j];
                for (int d = 0; d < D; ++d)
                    Gx[(size_t) t * D + d] += gv[(size_t) j * D + d];
                double dot = 0.0;
                for (int d = 0; d < D; ++d)
                    dot += (double) yv[(size_t) j * D + d] * (double) dH[(size_t) t * D + d];
                GW[(size_t) t * n_expert + jb.e] = (float) dot;
            }
        }
    }
    ag_finish(g, ag.sched);
    return ok;
}

/* Simple host-side router forward: sigmoid(Wr xn2) + bias top-k, renormalized * w_scale. */
static bool ag_router_host(const GgufLazyModel & gguf, int il, int N, int D, int E, int k_used,
                           const std::vector<float> & xn2,
                           std::vector<float> & w_exp,       /* [N*E] */
                           std::vector<float> & mask_sel,    /* [N*E] */
                           std::vector<std::vector<int>> & exp_toks) {
    char nm[96];
    snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp.weight", il);
    std::vector<float> wr;
    if (!gguf.read_tensor_f32(nm, wr)) return false;
    if ((int64_t) wr.size() != (int64_t) D * E) return false;
    snprintf(nm, sizeof(nm), "blk.%d.exp_probs_b.bias", il);
    std::vector<float> bias;
    if (!gguf.read_vec_f32(nm, bias)) bias.assign((size_t) E, 0.0f);

    if (!gputtt_assign(w_exp, (size_t) N * E, 0.0f, "w_exp") ||
        !gputtt_assign(mask_sel, (size_t) N * E, 0.0f, "mask_sel")) return false;
    exp_toks.assign((size_t) E, {});
    std::vector<float> probs((size_t) E);
    std::vector<int> order((size_t) E);
    for (int t = 0; t < N; ++t) {
        const float * xt = xn2.data() + (size_t) t * D;
        for (int e = 0; e < E; ++e) {
            const float * we = wr.data() + (size_t) e * D;
            double s = 0.0;
            for (int d = 0; d < D; ++d) s += (double) we[d] * (double) xt[d];
            float logit = (float) s;
            probs[(size_t) e] = 1.0f / (1.0f + expf(-logit));
            order[(size_t) e] = e;
        }
        std::vector<double> score((size_t) E);
        for (int e = 0; e < E; ++e) score[(size_t) e] = (double) probs[(size_t) e] + (double) bias[(size_t) e];
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return score[(size_t) a] > score[(size_t) b];
        });
        const int k = std::min(k_used, E);
        double sum_p = 0.0;
        for (int i = 0; i < k; ++i) sum_p += (double) probs[(size_t) order[(size_t) i]];
        const double denom = (sum_p > 6.103515625e-5) ? sum_p : 6.103515625e-5;
        for (int i = 0; i < k; ++i) {
            const int e = order[(size_t) i];
            const float w = (float)((double) probs[(size_t) e] / denom * (double) CLSV2_W_SCALE_DEFAULT);
            w_exp[(size_t) t * E + e] = w;
            mask_sel[(size_t) t * E + e] = 1.0f;
            exp_toks[(size_t) e].push_back(t);
        }
    }
    return true;
}

/* RMSNorm backward (host) for the output_norm step producing initial dH. */
static void rms_norm_backward_host(const float * dY, const float * x, const float * w,
                                   size_t N, size_t d, float eps, float * dX_out) {
    for (size_t t = 0; t < N; ++t) {
        const float * dy = dY + t * d;
        const float * xt = x + t * d;
        float * dx = dX_out + t * d;
        double sum_sq = 0.0, sum_gx = 0.0;
        for (size_t i = 0; i < d; ++i) {
            double xi = (double) xt[i];
            double gi = (double) dy[i] * (w ? (double) w[i] : 1.0);
            sum_sq += xi * xi;
            sum_gx += gi * xi;
        }
        double mean_sq = sum_sq / (double) d + (double) eps;
        double inv_rms = 1.0 / sqrt(mean_sq);
        double coeff = sum_gx / (mean_sq * (double) d);
        for (size_t i = 0; i < d; ++i) {
            double gi = (double) dy[i] * (w ? (double) w[i] : 1.0);
            double v = (gi - (double) xt[i] * coeff) * inv_rms;
            dx[i] = std::isfinite(v) ? (float) v : 0.0f;
        }
    }
}

/* =========================================================================
 * 4. Adapter init / export + entry point
 * ========================================================================= */

struct GputttInitCounters {
    int   loaded_projs   = 0;
    int   loaded_tensors = 0;
    int   fallback_projs = 0;
    float max_fro        = 0.0f;
};

static void lora_adapter_free_local(ProjEntry & pe) {
    if (pe.valid) { clsv2_lora_free(&pe.adapter); pe.valid = false; }
}

static bool init_proj_legacy(const GgufLazyModel & gguf,
                             const GgufLazyModel * init_gguf,
                             const std::string & name,
                             uint32_t rank, uint64_t seed, float lora_scale,
                             ProjEntry & pe, GputttInitCounters & ic) {
    const auto * info = gguf.find(name);
    if (!info) return false;
    pe.name = name;
    pe.d_in = (uint32_t) info->ne[0];
    pe.d_out = (uint32_t) info->ne[1];
    if (clsv2_lora_init(&pe.adapter, pe.d_in, pe.d_out, rank, 0.02f, seed) != CLSV2_OK) return false;
    bool resumed = false;
    if (init_gguf) {
        const std::string na = name + ".lora_a";
        const std::string nb = name + ".lora_b";
        const auto * ia = init_gguf->find(na);
        const auto * ib = init_gguf->find(nb);
        if (ia && ib && ia->type == GGML_TYPE_F32 && ib->type == GGML_TYPE_F32 &&
            ia->ne[0] == (int64_t) pe.d_in && ia->ne[1] == (int64_t) rank &&
            ib->ne[0] == (int64_t) rank && ib->ne[1] == (int64_t) pe.d_out) {
            std::vector<float> a, b;
            if (init_gguf->read_rows_f32(na, 0, (int64_t) rank, a) &&
                init_gguf->read_rows_f32(nb, 0, (int64_t) pe.d_out, b) &&
                a.size() == (size_t) rank * pe.d_in &&
                b.size() == (size_t) pe.d_out * rank) {
                memcpy(pe.adapter.A, a.data(), a.size() * sizeof(float));
                memcpy(pe.adapter.B, b.data(), b.size() * sizeof(float));
                resumed = true;
            }
        }
    }
    if (resumed) {
        ic.loaded_projs += 1;
        ic.loaded_tensors += 2;
        const float fn = clsv2_lora_fro_norm(pe.adapter.A, pe.adapter.B, pe.adapter.rank,
                                             pe.adapter.d_in, pe.adapter.d_out, lora_scale);
        if (fn > ic.max_fro) ic.max_fro = fn;
    } else if (init_gguf) {
        ic.fallback_projs += 1;
    }
    pe.valid = true;
    return true;
}

static bool llama_clsv2_gputtt_run_impl(llama_clsv2_bridge * bridge,
                            llama_clsv2_tap_ctx * tap,
                            const std::vector<int32_t> & tokens,
                            const llama_clsv2_gputtt_config & cfg,
                            llama_clsv2_gputtt_stats * out_stats) {
    const bool ext_mode = (cfg.adapters != nullptr && cfg.num_adapters > 0);
    if (!bridge || !bridge->ctx || !bridge->model || !tap ||
        tokens.size() < 2 || cfg.model_path.empty() ||
        (cfg.out_gguf_path.empty() && !ext_mode)) {
        return false;
    }

    const int n_layer = llama_model_n_layer(bridge->model);
    const int lo = std::max(0, std::min(cfg.layer_lo, n_layer - 1));
    const int hi = std::max(lo, std::min(cfg.layer_hi, n_layer - 1));
    const int n_adapted_layers = hi - lo + 1;
    const uint32_t V = (uint32_t) bridge->n_vocab;
    const uint32_t d_model = (uint32_t) bridge->n_embd;
    const uint32_t r = std::max<uint32_t>(1, cfg.rank);

    GgufLazyModel lazy_gguf;
    if (!lazy_gguf.open(cfg.model_path)) {
        fprintf(stderr, "[gpu-ttt] failed to open GGUF lazily: %s\n", cfg.model_path.c_str());
        return false;
    }
    if (!lazy_gguf.find("output.weight") || !lazy_gguf.find("token_embd.weight")) {
        fprintf(stderr, "[gpu-ttt] output.weight/token_embd.weight missing in GGUF\n");
        return false;
    }
    std::vector<float> output_norm_w;
    lazy_gguf.read_vec_f32("output_norm.weight", output_norm_w);

    GgufLazyModel init_gguf;
    bool init_file_open = false;
    if (!cfg.init_gguf_path.empty()) {
        if (init_gguf.open(cfg.init_gguf_path)) init_file_open = true;
    }
    const GgufLazyModel * init_src = init_file_open ? &init_gguf : nullptr;
    GputttInitCounters init_cnt;

    const float rms_eps = lazy_gguf.rms_eps();
    const int n_head = lazy_gguf.n_head();
    const int n_head_kv = lazy_gguf.n_head_kv();

    std::vector<LayerProjs> layers((size_t) n_adapted_layers);
    int total_tensors = 0;
    uint32_t d_q = 0, d_kv = 0;

    /* Reference CLS-v2 targets are attention projections only; ext adapters
     * are q/k/v/o per layer. FFN gate/up/down stay frozen zero in-graph. */
    if (ext_mode && cfg.num_adapters != (size_t) n_adapted_layers * 4u) {
        fprintf(stderr, "[gpu-ttt] adapters mode: num_adapters=%zu != 4*%d\n",
                cfg.num_adapters, n_adapted_layers);
        return false;
    }
    size_t ext_idx = 0;
    auto init_proj_ext = [&](const char * name, ProjEntry & pe) -> bool {
        const auto * info = lazy_gguf.find(name);
        if (!info) return false;
        pe.name = name;
        pe.d_in = (uint32_t) info->ne[0];
        pe.d_out = (uint32_t) info->ne[1];
        clsv2_lora_adapter_t & src = cfg.adapters[ext_idx];
        if (src.rank != r || src.d_in != pe.d_in || src.d_out != pe.d_out ||
            !src.A || !src.B) {
            fprintf(stderr, "[gpu-ttt] adapters mode: shape mismatch at %s "
                    "(ext rank=%u d_in=%u d_out=%u vs rank=%u d_in=%u d_out=%u)\n",
                    name, src.rank, src.d_in, src.d_out, r, pe.d_in, pe.d_out);
            return false;
        }
        if (clsv2_lora_init(&pe.adapter, pe.d_in, pe.d_out, r, 0.0f, 0) != CLSV2_OK) return false;
        memcpy(pe.adapter.A, src.A, (size_t) r * pe.d_in * sizeof(float));
        memcpy(pe.adapter.B, src.B, (size_t) pe.d_out * r * sizeof(float));
        if (src.mA && pe.adapter.mA) memcpy(pe.adapter.mA, src.mA, (size_t) r * pe.d_in * sizeof(float));
        if (src.vA && pe.adapter.vA) memcpy(pe.adapter.vA, src.vA, (size_t) r * pe.d_in * sizeof(float));
        if (src.mB && pe.adapter.mB) memcpy(pe.adapter.mB, src.mB, (size_t) pe.d_out * r * sizeof(float));
        if (src.vB && pe.adapter.vB) memcpy(pe.adapter.vB, src.vB, (size_t) pe.d_out * r * sizeof(float));
        pe.adapter.step = src.step;
        pe.valid = true;
        float fn = clsv2_lora_fro_norm(pe.adapter.A, pe.adapter.B, r, pe.d_in, pe.d_out, cfg.lora_scale);
        if (fn > init_cnt.max_fro) init_cnt.max_fro = fn;
        ++init_cnt.loaded_projs;
        init_cnt.loaded_tensors += 2;
        ++ext_idx;
        return true;
    };

    for (int i = 0; i < n_adapted_layers; ++i) {
        const int il = lo + i;
        LayerProjs & lp = layers[(size_t) i];
        lp.il = il;
        char buf[96];
        uint64_t base_seed = 0xC1507000ULL + (uint64_t) il * 16ULL;
        snprintf(buf, sizeof(buf), "blk.%d.attn_q.weight", il);
        if (ext_mode ? init_proj_ext(buf, lp.q) : init_proj_legacy(lazy_gguf, init_src, buf, r, base_seed + 0, cfg.lora_scale, lp.q, init_cnt)) { ++total_tensors; d_q = lp.q.d_out; }
        snprintf(buf, sizeof(buf), "blk.%d.attn_k.weight", il);
        if (ext_mode ? init_proj_ext(buf, lp.k) : init_proj_legacy(lazy_gguf, init_src, buf, r, base_seed + 1, cfg.lora_scale, lp.k, init_cnt)) { ++total_tensors; d_kv = lp.k.d_out; }
        snprintf(buf, sizeof(buf), "blk.%d.attn_v.weight", il);
        if (ext_mode ? init_proj_ext(buf, lp.v) : init_proj_legacy(lazy_gguf, init_src, buf, r, base_seed + 2, cfg.lora_scale, lp.v, init_cnt)) ++total_tensors;
        snprintf(buf, sizeof(buf), "blk.%d.attn_output.weight", il);
        if (ext_mode ? init_proj_ext(buf, lp.o) : init_proj_legacy(lazy_gguf, init_src, buf, r, base_seed + 3, cfg.lora_scale, lp.o, init_cnt)) ++total_tensors;
        snprintf(buf, sizeof(buf), "blk.%d.ffn_gate_shexp.weight", il);
        if (!lazy_gguf.find(buf)) snprintf(buf, sizeof(buf), "blk.%d.ffn_gate.weight", il);
        if (init_proj_legacy(lazy_gguf, nullptr, buf, r, base_seed + 4, cfg.lora_scale, lp.gate, init_cnt)) ++total_tensors;
        snprintf(buf, sizeof(buf), "blk.%d.ffn_up_shexp.weight", il);
        if (!lazy_gguf.find(buf)) snprintf(buf, sizeof(buf), "blk.%d.ffn_up.weight", il);
        if (init_proj_legacy(lazy_gguf, nullptr, buf, r, base_seed + 5, cfg.lora_scale, lp.up, init_cnt)) ++total_tensors;
        snprintf(buf, sizeof(buf), "blk.%d.ffn_down_shexp.weight", il);
        if (!lazy_gguf.find(buf)) snprintf(buf, sizeof(buf), "blk.%d.ffn_down.weight", il);
        if (init_proj_legacy(lazy_gguf, nullptr, buf, r, base_seed + 6, cfg.lora_scale, lp.down, init_cnt)) ++total_tensors;
    }
    if (total_tensors == 0 || d_q == 0 || d_kv == 0) {
        fprintf(stderr, "[gpu-ttt] failed to discover dense projections\n");
        return false;
    }
    if (ext_mode) {
        fprintf(stderr, "[gpu-ttt] init=adapters projs=%d tensors=%d prev_fro=%.6f\n",
                init_cnt.loaded_projs, init_cnt.loaded_tensors, (double) init_cnt.max_fro);
    } else if (init_file_open && init_cnt.loaded_projs > 0) {
        fprintf(stderr, "[gpu-ttt] init=resume path=%s tensors=%d projs=%d fallback_projs=%d prev_fro=%.6f\n",
                cfg.init_gguf_path.c_str(), init_cnt.loaded_tensors, init_cnt.loaded_projs,
                init_cnt.fallback_projs, (double) init_cnt.max_fro);
    } else if (init_file_open) {
        fprintf(stderr, "[gpu-ttt] init=fresh (resume GGUF has no usable tensors; fallback_projs=%d)\n",
                init_cnt.fallback_projs);
    } else {
        fprintf(stderr, "[gpu-ttt] init=fresh\n");
    }

    AgRunner ag;
    if (!ag.init()) {
        fprintf(stderr, "[gpu-ttt] failed to init autograd runner\n");
        for (auto & lp : layers) {
            lora_adapter_free_local(lp.q); lora_adapter_free_local(lp.k); lora_adapter_free_local(lp.v);
            lora_adapter_free_local(lp.o); lora_adapter_free_local(lp.gate); lora_adapter_free_local(lp.up);
            lora_adapter_free_local(lp.down);
        }
        return false;
    }
    VkMatMulEngine vk_engine;
    std::string vk_desc;
    vk_engine.init(vk_desc);

    const int head_dim = (int)(d_q / (uint32_t) std::max(1, n_head));
    fprintf(stderr, "[gpu-ttt] producer=HTP0+LES consumer=%s (ggml autograd) layers=%d..%d "
           "(%d layers, %d tensors) rank=%u d_model=%u d_q=%u d_kv=%u heads=%d/%d hd=%d rms_eps=%.1e V=%u\n",
           ag.desc.c_str(), lo, hi, n_adapted_layers, total_tensors,
           r, d_model, d_q, d_kv, n_head, n_head_kv, head_dim, rms_eps, V);

    gputtt_stage("run begin (original training path)");
    const size_t csz = (size_t) std::max(1, bridge->chunk_size);
    const int n_chunks = (int)((tokens.size() + csz - 1) / csz);
    const float eff_lr = cfg.lr * std::min(1.0f, 4.0f / (float) std::max(1, n_chunks));

    const bool dbg = (getenv("JERRY3_CLS_AG_DEBUG") != nullptr);
    const size_t GROUP = 16;

    const double t_wall0 = gputtt_now_ms();
    double npu_fwd_ms = 0.0, gpu_bwd_ms = 0.0;
    int chunks_trained = 0, chunks_habituated = 0, trust_clamps = 0;
    float max_fro = 0.0f, first_loss = 0.0f, last_loss = 0.0f;
    bool gpu_ok = true;

    llama_memory_t mem = llama_get_memory(bridge->ctx);
    const float ln2 = 0.69314718055994530942f;
    clsv2_salience_config_t scfg = clsv2_salience_config_default();

    std::vector<size_t> all_pos;
    std::vector<float> ce_nats, tok_w, z_row(V);
    std::vector<ggml_fp16_t> dlogits_f16;
    std::vector<int32_t> seq_pos;
    std::vector<float> W_tmp, dLogits_tile, h_last, dH_norm, dH, x_in, xn2, row_tmp;

    for (int ci = 0; ci < n_chunks && gpu_ok; ++ci) {
        const size_t start = (size_t) ci * csz;
        const size_t n = std::min(csz, tokens.size() - start);
        if (n < 2) continue;

        all_pos.resize(n);
        for (size_t i = 0; i < n; ++i) all_pos[i] = start + i;

        tap->layer_lo = lo;
        tap->layer_hi = hi;
        tap->batch_start_pos = (int) start;
        tap->cur_batch_len = (int) n;
        tap->target_positions = all_pos;
        tap->t_attn_norm.clear();
        tap->t_q_rope.clear();
        tap->t_k_rope.clear();
        tap->t_v.clear();
        tap->t_gate_sig.clear();
        tap->t_attn_out_gated.clear();
        tap->t_ffn_inp.clear();
        tap->t_ffn_norm.clear();
        tap->t_l_out.clear();
        tap->capture_gputtt = true;
        tap->enabled = true;

        const double tn0 = gputtt_now_ms();
        /* Scratch seq 1: GPU-TTT forward must not clear generation KV (seq 0). */
        const llama_seq_id scratch_seq =
            (llama_n_seq_max(bridge->ctx) > 1) ? 1 : 0;
        llama_memory_seq_rm(mem, scratch_seq, 0, -1);
        llama_batch batch = llama_batch_init((int32_t) n, 0, 1);
        for (size_t i = 0; i < n; ++i) {
            batch.token[i]     = (llama_token) tokens[start + i];
            batch.pos[i]       = (llama_pos)i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = scratch_seq;
            batch.logits[i]    = 1;
        }
        batch.n_tokens = (int32_t) n;
        int rc = llama_decode(bridge->ctx, batch);
        llama_batch_free(batch);
        tap->enabled = false;
        tap->capture_gputtt = false;
        npu_fwd_ms += (gputtt_now_ms() - tn0);

        if (rc != 0) {
            fprintf(stderr, "[gpu-ttt] NPU llama_decode failed rc=%d chunk=%d\n", rc, ci);
            gpu_ok = false;
            break;
        }

        const size_t n_pred = n - 1;
        ce_nats.assign(n_pred, 0.0f);
        tok_w.assign(n_pred, 0.0f);
        for (size_t i = 0; i < n_pred; ++i) {
            const float * logits = llama_get_logits_ith(bridge->ctx, (int32_t) i);
            if (!logits) continue;
            clsv2_salience_step_t st{};
            clsv2_salience_from_logits_row(logits, V, tokens[start + i + 1], &scfg, &st);
            ce_nats[i] = st.surprisal_bits * ln2;
        }
        float chunk_nll = 0.0f, loss_gate = 0.0f;
        const float * w_chunk = (cfg.neo_gate && start + 1 + n_pred <= cfg.neo_gate_len)
                                    ? cfg.neo_gate + start + 1 : nullptr;
        if (!clsv2_ttt_chunk_weights_ex(ce_nats.data(), nullptr, w_chunk, n_pred,
                                     cfg.hab_skip_nll, cfg.hab_tok_nll,
                                     tok_w.data(), &chunk_nll, &loss_gate)) {
            ++chunks_habituated;
            continue;
        }

        seq_pos.resize(n_pred);
        if (!gputtt_assign(dlogits_f16, n_pred * (size_t) V, (ggml_fp16_t) 0, "dlogits_f16")) { gpu_ok = false; break; }
        for (size_t i = 0; i < n_pred; ++i) {
            seq_pos[i] = (int32_t)i;
            const float w = tok_w[i];
            if (w <= 1e-6f) continue;
            const float * logits = llama_get_logits_ith(bridge->ctx, (int32_t) i);
            const int32_t target = tokens[start + i + 1];
            float max_z = logits[0];
            for (uint32_t v = 1; v < V; ++v) if (logits[v] > max_z) max_z = logits[v];
            double sum_e = 0.0;
            for (uint32_t v = 0; v < V; ++v) {
                float e = expf(logits[v] - max_z);
                z_row[v] = e;
                sum_e += (double) e;
            }
            const float inv = (sum_e > 1e-30) ? (float)(1.0 / sum_e) : 0.0f;
            for (uint32_t v = 0; v < V; ++v) z_row[v] *= inv;
            if (target >= 0 && (uint32_t) target < V) z_row[(uint32_t) target] -= 1.0f;
            for (uint32_t v = 0; v < V; ++v) z_row[v] *= w;
            ggml_fp32_to_fp16_row(z_row.data(), dlogits_f16.data() + i * (size_t) V, (int64_t) V);
        }

        const double tg0 = gputtt_now_ms();
        const int N = (int) n_pred;

        gputtt_stage("head begin N=%d", N);
        /* ---- initial dH from dlogits through output.weight + output_norm ---- */
        if (!gputtt_assign(dH_norm, (size_t) d_model * N, 0.0f, "dH_norm")) { gpu_ok = false; break; }
        const int64_t tile_v = std::max<int64_t>(256, cfg.vocab_tile);
        std::vector<ggml_fp16_t> tile_f16;
        for (int64_t v0 = 0; v0 < (int64_t) V && gpu_ok; v0 += tile_v) {
            const int64_t vn = std::min(tile_v, (int64_t) V - v0);
            if (!lazy_gguf.read_rows_f32("output.weight", v0, vn, W_tmp)) { gpu_ok = false; break; }
            if (!gputtt_resize(dLogits_tile, (size_t) vn * N, "dLogits_tile") ||
                !gputtt_resize(tile_f16, (size_t) vn, "tile_f16")) { gpu_ok = false; break; }
            for (int s = 0; s < N; ++s) {
                memcpy(tile_f16.data(), dlogits_f16.data() + (size_t) s * V + (size_t) v0,
                       (size_t) vn * sizeof(ggml_fp16_t));
                ggml_fp16_to_fp32_row(tile_f16.data(), dLogits_tile.data() + (size_t) s * vn, vn);
            }
            if (!vk_engine.mul_mat_transpose_lhs_f32(W_tmp.data(), (int64_t) d_model, vn,
                                                     dLogits_tile.data(), (int64_t) N,
                                                     dH_norm.data(), /*accumulate=*/true)) {
                gpu_ok = false; break;
            }
        }
        if (!gpu_ok) break;

        {
            auto it = tap->t_l_out.find(n_layer - 1);
            if (it == tap->t_l_out.end() || it->second.size() < (size_t) N * d_model) {
                fprintf(stderr, "[gpu-ttt] missing h_last tap for layer %d\n", n_layer - 1);
                gpu_ok = false; break;
            }
            h_last.assign(it->second.begin(), it->second.begin() + (size_t) N * d_model);
        }
        if (!gputtt_assign(dH, (size_t) N * d_model, 0.0f, "dH")) { gpu_ok = false; break; }
        rms_norm_backward_host(dH_norm.data(), h_last.data(),
                               output_norm_w.empty() ? nullptr : output_norm_w.data(),
                               (size_t) N, (size_t) d_model, rms_eps, dH.data());
        /* Head-only buffers: dlogits_f16 ~66MB, W_tmp ~64MB, tile ~8MB,
         * dH_norm/h_last ~2MB each. Release before sweep, not after chunk. */
        gputtt_release(dlogits_f16); gputtt_release(W_tmp);
        gputtt_release(dLogits_tile); gputtt_release(dH_norm);
        gputtt_release(h_last);
        gputtt_stage("head done rss=%ldMB", gputtt_rss_mb());

        const float step_lr = eff_lr * loss_gate;

        /* ---- reverse sweep with ggml autograd ----
         * Reference: one AdamW over all LoRA params, global grad-norm clip,
         * step after full backward. Store per-layer grads, clip jointly,
         * then step attention adapters only. */
        std::vector<LayerGrads> all_grads((size_t) n_adapted_layers);
        for (int il = hi; il >= lo && gpu_ok; --il) {
            gputtt_stage("sweep layer begin il=%d rss=%ldMB", il, gputtt_rss_mb());
            LayerProjs & lp = layers[(size_t)(il - lo)];

            if (!gputtt_assign(x_in, (size_t) N * d_model, 0.0f, "x_in")) { gpu_ok = false; break; }
            if (il == 0) {
                for (int i = 0; i < N; ++i) {
                    if (!lazy_gguf.read_rows_f32("token_embd.weight", (int64_t) tokens[start + (size_t) i],
                                                 1, row_tmp)) {
                        fprintf(stderr, "[gpu-ttt] token_embd read failed\n");
                        gpu_ok = false; break;
                    }
                    if (row_tmp.size() < d_model) { gpu_ok = false; break; }
                    memcpy(x_in.data() + (size_t) i * d_model, row_tmp.data(), (size_t) d_model * sizeof(float));
                }
                if (!gpu_ok) break;
            } else {
                auto it = tap->t_l_out.find(il - 1);
                if (it == tap->t_l_out.end() || it->second.size() < (size_t) N * d_model) {
                    fprintf(stderr, "[gpu-ttt] missing l_out tap for layer %d\n", il - 1);
                    gpu_ok = false; break;
                }
                memcpy(x_in.data(), it->second.data(), (size_t) N * d_model * sizeof(float));
                tap->t_l_out.erase(it); /* consumed; free ~2MB/layer as sweep descends */
            }
            {
                auto it = tap->t_ffn_norm.find(il);
                if (it == tap->t_ffn_norm.end() || it->second.size() < (size_t) N * d_model) {
                    fprintf(stderr, "[gpu-ttt] missing ffn_norm tap for layer %d\n", il);
                    gpu_ok = false; break;
                }
                xn2.assign(it->second.begin(), it->second.begin() + (size_t) N * d_model);
                tap->t_ffn_norm.erase(it);
            }

            char router_name[96];
            snprintf(router_name, sizeof(router_name), "blk.%d.ffn_gate_inp.weight", il);
            const LazyTensorInfo * ir = lazy_gguf.find(router_name);
            const bool is_moe = (ir != nullptr);

            std::vector<float> dbg_h1, dbg_xn2, dbg_lout;
            if (dbg) {
                auto copy_tap = [&](const std::map<int, std::vector<float>> & mp, std::vector<float> & dst, const char * what) {
                    auto it = mp.find(il);
                    if (it == mp.end() || it->second.size() < (size_t) N * d_model) {
                        fprintf(stderr, "[gpu-ttt][dbg] missing tap %s layer %d\n", what, il);
                        return;
                    }
                    dst.assign(it->second.begin(), it->second.begin() + (size_t) N * d_model);
                };
                copy_tap(tap->t_ffn_inp, dbg_h1, "ffn_inp");
                copy_tap(tap->t_ffn_norm, dbg_xn2, "ffn_norm");
                copy_tap(tap->t_l_out, dbg_lout, "l_out");
            }

            LayerGrads lg;
            bool ok = false;
            const std::vector<int32_t> pos_abs(seq_pos.begin(), seq_pos.begin() + N);
            if (is_moe) {
                const int E = (int) ir->ne[1];
                const int64_t D = ir->ne[0];
                const int64_t F = lp.gate.d_out;
                const ExpertGroupDesc * eg = lazy_gguf.expert_group(il);
                const int k_used = (eg && eg->n_expert_used > 0) ? eg->n_expert_used
                                   : (lazy_gguf.n_expert_used() > 0 ? lazy_gguf.n_expert_used()
                                                                    : std::min(E, 16));
                std::vector<float> w_exp, mask_sel, gx, gw;
                if (!gputtt_assign(gx, (size_t) N * d_model, 0.0f, "gx") ||
                    !gputtt_assign(gw, (size_t) N * E, 0.0f, "gw")) { gpu_ok = false; break; }
                std::vector<std::vector<int>> exp_toks;
                if (!ag_router_host(lazy_gguf, il, N, (int) D, E, k_used, xn2,
                                    w_exp, mask_sel, exp_toks)) {
                    fprintf(stderr, "[gpu-ttt] layer %d: router host forward failed\n", il);
                    gpu_ok = false; break;
                }
                std::vector<int> ids;
                for (int e = 0; e < E; ++e) if (!exp_toks[(size_t) e].empty()) ids.push_back(e);
                for (size_t i0 = 0; i0 < ids.size() && gpu_ok; i0 += GROUP) {
                    gputtt_stage("expert group il=%d i0=%zu rss=%ldMB", il, i0, gputtt_rss_mb());
                    std::vector<int> grp(ids.begin() + (long) i0,
                                         ids.begin() + (long) std::min(ids.size(), i0 + GROUP));
                    if (!ag_expert_group_graph(ag, lazy_gguf, il, N, (int) D, (int) F, E,
                                               grp, exp_toks, xn2, dH, w_exp, gx, gw)) {
                        fprintf(stderr, "[gpu-ttt] layer %d: expert group failed\n", il);
                        gpu_ok = false; break;
                    }
                }
                if (!gpu_ok) break;
                ok = ag_layer_graph(ag, lazy_gguf, il, N, pos_abs, x_in, dH, lp, cfg.lora_scale,
                                    true, E, &gx, &gw, &mask_sel, lg,
                                    dbg ? &dbg_h1 : nullptr,
                                    dbg ? &dbg_xn2 : nullptr,
                                    dbg ? &dbg_lout : nullptr);
            } else {
                ok = ag_layer_graph(ag, lazy_gguf, il, N, pos_abs, x_in, dH, lp, cfg.lora_scale,
                                    false, 0, nullptr, nullptr, nullptr, lg,
                                    dbg ? &dbg_h1 : nullptr,
                                    dbg ? &dbg_xn2 : nullptr,
                                    dbg ? &dbg_lout : nullptr);
            }
            if (!ok || !lg.ok) {
                fprintf(stderr, "[gpu-ttt] layer %d: autograd layer failed\n", il);
                gpu_ok = false; break;
            }

            dH = std::move(lg.gx_in); /* no duplicate gx_in retained per layer */
            for (int j = 4; j < 7; ++j) { /* gate/up/down grads never stepped */
                gputtt_release(lg.gxA[j]); gputtt_release(lg.gxB[j]);
            }
            all_grads[(size_t) (il - lo)] = std::move(lg);
            gputtt_stage("sweep layer end il=%d rss=%ldMB", il, gputtt_rss_mb());
        }
        if (!gpu_ok) break;
        {
            double sq = 0.0;
            for (auto & lg : all_grads) {
                for (int j = 0; j < 4; ++j) {
                    for (float v : lg.gxA[j]) sq += (double) v * v;
                    for (float v : lg.gxB[j]) sq += (double) v * v;
                }
            }
            const double gnorm = sqrt(sq);
            const float gscale = (cfg.grad_clip > 0.0f && gnorm > cfg.grad_clip)
                ? (float) (cfg.grad_clip / gnorm) : 1.0f;
            if (gscale != 1.0f) {
                for (auto & lg : all_grads) {
                    for (int j = 0; j < 4; ++j) {
                        for (float & v : lg.gxA[j]) v *= gscale;
                        for (float & v : lg.gxB[j]) v *= gscale;
                    }
                }
            }
            for (int il = lo; il <= hi && gpu_ok; ++il) {
                LayerProjs & lp = layers[(size_t) (il - lo)];
                LayerGrads & lg = all_grads[(size_t) (il - lo)];
                ProjEntry * pes[4] = { &lp.q, &lp.k, &lp.v, &lp.o };
                for (int j = 0; j < 4; ++j) {
                    clsv2_lora_adapter_t * ad = &pes[j]->adapter;
                    if (clsv2_adamw_step_f32(ad, lg.gxA[j].data(), lg.gxB[j].data(),
                                             step_lr, cfg.weight_decay, 0.9f, 0.999f, 1e-8f,
                                             0.0f) != CLSV2_OK) {
                        fprintf(stderr, "[gpu-ttt] layer %d proj %d: adamw failed\n", il, j);
                        gpu_ok = false; break;
                    }
                    float fn = 0.0f;
                    if (clsv2_lora_clamp_trust_region(ad->A, ad->B, ad->rank, ad->d_in, ad->d_out,
                                                      cfg.lora_scale, cfg.trust_max_norm, &fn)) {
                        ++trust_clamps;
                    }
                    if (fn > max_fro) max_fro = fn;
                }
            }
            if (!gpu_ok) break;
        }
        gpu_bwd_ms += (gputtt_now_ms() - tg0);

        ++chunks_trained;
        if (chunks_trained == 1) first_loss = chunk_nll;
        last_loss = chunk_nll;
    }

    /* Free unified KV cells held by the scratch sequence. */
    llama_memory_seq_rm(mem, (llama_n_seq_max(bridge->ctx) > 1) ? 1 : 0, 0, -1);
    const double wall_ms = gputtt_now_ms() - t_wall0;

    bool ext_copy_ok = true;
    if (ext_mode) {
        size_t k = 0;
        for (const auto & lp : layers) {
            const ProjEntry * pes[4] = { &lp.q, &lp.k, &lp.v, &lp.o };
            for (int j = 0; j < 4; ++j) {
                const ProjEntry & pe = *pes[j];
                if (!pe.valid) { ext_copy_ok = false; ++k; continue; }
                clsv2_lora_adapter_t & dst = cfg.adapters[k];
                if (dst.A && dst.B && dst.rank == pe.adapter.rank &&
                    dst.d_in == pe.adapter.d_in && dst.d_out == pe.adapter.d_out) {
                    memcpy(dst.A, pe.adapter.A, (size_t) pe.adapter.rank * pe.adapter.d_in * sizeof(float));
                    memcpy(dst.B, pe.adapter.B, (size_t) pe.adapter.d_out * pe.adapter.rank * sizeof(float));
                    if (dst.mA && pe.adapter.mA) memcpy(dst.mA, pe.adapter.mA, (size_t) pe.adapter.rank * pe.adapter.d_in * sizeof(float));
                    if (dst.vA && pe.adapter.vA) memcpy(dst.vA, pe.adapter.vA, (size_t) pe.adapter.rank * pe.adapter.d_in * sizeof(float));
                    if (dst.mB && pe.adapter.mB) memcpy(dst.mB, pe.adapter.mB, (size_t) pe.adapter.d_out * pe.adapter.rank * sizeof(float));
                    if (dst.vB && pe.adapter.vB) memcpy(dst.vB, pe.adapter.vB, (size_t) pe.adapter.d_out * pe.adapter.rank * sizeof(float));
                    dst.step = pe.adapter.step;
                } else {
                    ext_copy_ok = false;
                }
                ++k;
            }
        }
        if (!ext_copy_ok) fprintf(stderr, "[gpu-ttt] adapters mode: copy-back shape mismatch\n");
    }

    bool ok = false;
    if (ext_mode && cfg.out_gguf_path.empty()) {
        ok = gpu_ok && ext_copy_ok;
    } else {
        char arch[64] = "minicpm5_moe";
        llama_model_meta_val_str(bridge->model, "general.architecture", arch, sizeof(arch));
        struct gguf_context * gctx = gguf_init_empty();
        gguf_set_val_str(gctx, "general.type", "adapter");
        gguf_set_val_str(gctx, "general.architecture", arch);
        gguf_set_val_str(gctx, "adapter.type", "lora");
        gguf_set_val_f32(gctx, "adapter.lora.alpha", (float) r * cfg.lora_scale);
        size_t mem_bytes = 0;
        auto acc_bytes = [&](const ProjEntry & pe) {
            if (!pe.valid) return;
            mem_bytes += ((size_t) pe.adapter.rank * pe.adapter.d_in +
                          (size_t) pe.adapter.d_out * pe.adapter.rank) * sizeof(float) + 2048;
        };
        for (const auto & lp : layers) {
            acc_bytes(lp.q); acc_bytes(lp.k); acc_bytes(lp.v); acc_bytes(lp.o);
            acc_bytes(lp.gate); acc_bytes(lp.up); acc_bytes(lp.down);
        }
        struct ggml_init_params gp = { mem_bytes, nullptr, false };
        struct ggml_context * ctx_t = ggml_init(gp);
        if (!ctx_t || !gctx) {
            fprintf(stderr, "[gpu-ttt] OOM export ctx %zu bytes rss=%ldMB\n", mem_bytes, gputtt_rss_mb());
            if (gctx) gguf_free(gctx);
            ok = false;
            /* fall through to adapter free + stats with ok=false */
            goto export_done;
        }
        auto add_pair = [&](const ProjEntry & pe) {
            if (!pe.valid) return;
            const auto & ad = pe.adapter;
            struct ggml_tensor * ta = ggml_new_tensor_2d(ctx_t, GGML_TYPE_F32, ad.d_in, ad.rank);
            if (!ta) return;
            std::string na = pe.name + ".lora_a";
            ggml_set_name(ta, na.c_str());
            memcpy(ta->data, ad.A, (size_t) ad.rank * ad.d_in * sizeof(float));
            gguf_add_tensor(gctx, ta);
            struct ggml_tensor * tb = ggml_new_tensor_2d(ctx_t, GGML_TYPE_F32, ad.rank, ad.d_out);
            if (!tb) return;
            std::string nb = pe.name + ".lora_b";
            ggml_set_name(tb, nb.c_str());
            memcpy(tb->data, ad.B, (size_t) ad.d_out * ad.rank * sizeof(float));
            gguf_add_tensor(gctx, tb);
        };
        for (const auto & lp : layers) {
            add_pair(lp.q); add_pair(lp.k); add_pair(lp.v); add_pair(lp.o);
            add_pair(lp.gate); add_pair(lp.up); add_pair(lp.down);
        }
        const std::string tmp_path = cfg.out_gguf_path + ".tmp." + std::to_string((long) getpid());
        bool wrote = gguf_write_to_file(gctx, tmp_path.c_str(), false);
        bool renamed = false;
        if (wrote && gpu_ok) {
            int tfd = ::open(tmp_path.c_str(), O_RDONLY);
            if (tfd >= 0) { fsync(tfd); ::close(tfd); }
            if (::rename(tmp_path.c_str(), cfg.out_gguf_path.c_str()) == 0) renamed = true;
            else fprintf(stderr, "[gpu-ttt] atomic rename failed: %s\n", strerror(errno));
        }
        if (!renamed) ::unlink(tmp_path.c_str());
        ok = wrote && gpu_ok && renamed;
        gguf_free(gctx);
        ggml_free(ctx_t);
    }
export_done:;

    for (auto & lp : layers) {
        lora_adapter_free_local(lp.q); lora_adapter_free_local(lp.k); lora_adapter_free_local(lp.v);
        lora_adapter_free_local(lp.o); lora_adapter_free_local(lp.gate); lora_adapter_free_local(lp.up);
        lora_adapter_free_local(lp.down);
    }

    if (out_stats) {
        out_stats->vk_device         = vk_desc;
        out_stats->chunks_total      = n_chunks;
        out_stats->chunks_trained    = chunks_trained;
        out_stats->chunks_habituated = chunks_habituated;
        out_stats->layers_adapted    = n_adapted_layers;
        out_stats->tensors_adapted   = total_tensors;
        out_stats->rank              = (int) r;
        out_stats->npu_fwd_ms        = npu_fwd_ms;
        out_stats->gpu_bwd_ms        = gpu_bwd_ms;
        out_stats->wall_ms           = wall_ms;
        out_stats->overlap_ratio     = (wall_ms > 0.0) ? ((npu_fwd_ms + gpu_bwd_ms) / wall_ms) : 0.0;
        out_stats->ssd_mb_written    = 0.0;
        out_stats->first_loss        = first_loss;
        out_stats->last_loss         = last_loss;
        out_stats->max_fro_norm      = max_fro;
        out_stats->trust_clamps      = trust_clamps;
        out_stats->leftover_slabs    = 0;
        out_stats->init_resumed      = (init_cnt.loaded_projs > 0) ? 1 : 0;
        out_stats->init_tensors      = init_cnt.loaded_tensors;
        out_stats->init_projs        = init_cnt.loaded_projs;
        out_stats->init_fallback     = init_cnt.fallback_projs;
        out_stats->init_max_fro_norm = init_cnt.max_fro;
    }
    return ok;
}

/* Any remaining host allocation (vectors in router/taps/grads) must fail
 * clean with a log line, not std::terminate looking like a segfault. */
bool llama_clsv2_gputtt_run(llama_clsv2_bridge * bridge,
                            llama_clsv2_tap_ctx * tap,
                            const std::vector<int32_t> & tokens,
                            const llama_clsv2_gputtt_config & cfg,
                            llama_clsv2_gputtt_stats * out_stats) {
    try {
        return llama_clsv2_gputtt_run_impl(bridge, tap, tokens, cfg, out_stats);
    } catch (const std::bad_alloc &) {
        fprintf(stderr, "[gpu-ttt] OOM bad_alloc rss=%ldMB, consolidation aborted cleanly\n",
                gputtt_rss_mb());
        return false;
    }
}
