#include "llama-moe-slot.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama-moe-experts.h"
#include "llama-hparams.h"

#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <deque>
#include <cerrno>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#endif


int32_t llama_moe_decode_k(const llama_hparams & hparams, int layer, int32_t n_default) {
    if (n_default <= 0) {
        return n_default;
    }
    if (layer < 0 || (uint32_t) layer >= hparams.n_layer) {
        return n_default;
    }
    static const std::vector<std::pair<int16_t, int16_t>> tab = []() {
        std::vector<std::pair<int16_t, int16_t>> out;
        const char * s = std::getenv("LLAMA_MOE_DECODE_TOPK_LAYERS");
        if (!s || !*s) {
            return out;
        }
        const char * p = s;
        while (*p) {
            while (*p == ' ' || *p == ',') ++p;
            if (!*p) break;
            char * end = nullptr;
            const long l = std::strtol(p, &end, 10);
            if (end == p || *end != ':') break;
            p = end + 1;
            const long v = std::strtol(p, &end, 10);
            if (end == p) break;
            p = end;
            if (l >= 0 && l < 4096 && v > 0 && v < 4096) {
                out.emplace_back((int16_t) l, (int16_t) v);
            }
        }
        return out;
    }();
    for (const auto & kv : tab) {
        if (kv.first == layer) {
            return std::min<int32_t>(kv.second, n_default);
        }
    }
    static const int32_t kd_override = []() -> int32_t {
        const char * s = std::getenv("LLAMA_MOE_DECODE_TOPK");
        if (!s || !*s) return 0;
        const long v = std::strtol(s, nullptr, 10);
        return v > 0 ? (int32_t) v : 0;
    }();
    if (kd_override > 0) {
        return std::min<int32_t>(kd_override, n_default);
    }
    const int32_t n = hparams.moe_expert_prun[(size_t) layer];
    if (n <= 0) {
        return n_default;
    }
    return std::min<int32_t>(n, n_default);
}

namespace {
// Parallel pread threads per layer wave.
//
// This path is bandwidth-bound (measured: on-device decode time tracks total bytes
// read, not critical-path bytes), so whether the storage can serve more concurrent
// reads decides whether raising this helps at all. It is a tunable rather than a
// constant so it can be swept on device without a rebuild -- set
// LLAMA_MOE_IO_THREADS.
//
// Device sweep on iPhone 18 Pro Max (F_NOCACHE, cold 1008 KiB blocks): 8 threads peak ~4.99 GB/s.
constexpr int kLesIoThreadsDefault = 8;

static int les_io_threads() {
    static const int n = []() {
        const char * s = std::getenv("LLAMA_MOE_IO_THREADS");
        const int v = s ? std::atoi(s) : 0;
        return (v > 0 && v <= 64) ? v : kLesIoThreadsDefault;
    }();
    return n;
}

// Default on unless explicitly set to 0.
static bool moe_env_on(const char * name, bool default_on) {
    const char * s = std::getenv(name);
    if (!s || !*s) {
        return default_on;
    }
    return s[0] != '0';
}

// Prefill prefetch concurrency, capped by the I/O thread count.
static int moe_prefill_prefetch_concurrency() {
    const int io = les_io_threads();
    const char * s = std::getenv("LLAMA_MOE_PREFETCH_CONCURRENCY");
    if (!s || !*s) {
        return std::min(2, io);
    }
    const int v = std::atoi(s);
    if (v <= 0) {
        return std::min(2, io);
    }
    return std::max(1, std::min(v, io));
}

// slot_to_expert 的哨兵值。
//   kSlotFree    -1：空位，可分配
//   kSlotPending -2：已被预读 worker **认领**、内容尚未写完。主路径必须跳过它
//                    （既不能覆盖，也不能当成有效缓存条目）。
constexpr int32_t kSlotFree    = -1;
constexpr int32_t kSlotPending = -2;

// One I/O wave per layer. A layer's unique set never exceeds n_slots (<= 256), so this is
// always a single wave: the wave loop only adds a join + thread respawn per boundary, and
// the disk idles across it. Measured 2026-09-12 (paired A/B, 8/8 reps positive): 13 waves ->
// 1 wave is worth +3.65% prefill (261.9 -> 271.2 t/s), at zero memory cost.
// Kept as a named constant (rather than deleting the loop) so the cap stays explicit.
constexpr int kLesIoChunk = 256;

// Persistent worker pool for parallel preads (avoids per-layer thread creation).
class LesIoPool {
public:
    static LesIoPool & get() {
        static LesIoPool pool;
        return pool;
    }

    template <typename Fn>
    void run(int n, int n_th, Fn && fn) {
        if (n <= 0) {
            return;
        }
        n_th = std::max(1, std::min(n_th, n));
        if (n_th == 1) {
            for (int i = 0; i < n; ++i) {
                fn(i);
            }
            return;
        }

        std::lock_guard<std::mutex> submit(submit_mtx);

        ensure_workers(n_th - 1);

        const int helpers = std::min(n_th - 1, (int) workers.size());
        using FnT = std::remove_reference_t<Fn>;
        cur_ctx     = (const void *) &fn;
        cur_invoke  = &invoke_impl<FnT>;
        cur_n      = n;
        cur_next.store(0, std::memory_order_relaxed);
        cur_left.store(helpers, std::memory_order_relaxed);

        {
            std::lock_guard<std::mutex> lk(go_mtx);
            ++generation;
            cur_active = helpers;
        }
        go_cv.notify_all();

        work();

        while (cur_left.load(std::memory_order_acquire) > 0) {
            std::this_thread::yield();
        }
        cur_ctx    = nullptr;
        cur_invoke = nullptr;
    }

    ~LesIoPool() {
        {
            std::lock_guard<std::mutex> lk(go_mtx);
            stop = true;
            ++generation;
        }
        go_cv.notify_all();
        for (auto & t : workers) {
            if (t.joinable()) {
                t.join();
            }
        }
    }

private:
    LesIoPool() = default;
    LesIoPool(const LesIoPool &) = delete;
    LesIoPool & operator=(const LesIoPool &) = delete;

    template <typename Fn>
    static void invoke_impl(const void * ctx, int i) {
        (*static_cast<const std::remove_reference_t<Fn> *>(ctx))(i);
    }

    void ensure_workers(int want) {
        while ((int) workers.size() < want) {
            const int id = (int) workers.size();
            workers.emplace_back([this, id] { worker_loop(id); });
        }
    }

    void work() {
        if (cur_invoke == nullptr) {
            return;
        }
        for (;;) {
            const int i = cur_next.fetch_add(1, std::memory_order_relaxed);
            if (i >= cur_n) {
                return;
            }
            cur_invoke(cur_ctx, i);
        }
    }

    /// Workers have fixed ids; only ids < cur_active join the current run.
    void worker_loop(int id) {
        uint64_t seen = 0;
        for (;;) {
            int active = 0;
            {
                std::unique_lock<std::mutex> lk(go_mtx);
                go_cv.wait(lk, [&] { return stop || generation != seen; });
                if (stop) {
                    return;
                }
                seen   = generation;
                active = cur_active;
            }
            if (id >= active) {
                continue;   // not needed this round
            }
            work();
            cur_left.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    std::mutex              submit_mtx;
    std::mutex              go_mtx;
    std::condition_variable go_cv;
    uint64_t                generation = 0;
    bool                    stop       = false;
    int                     cur_active = 0;

    const void * cur_ctx    = nullptr;
    void (*cur_invoke)(const void *, int) = nullptr;
    int              cur_n  = 0;
    std::atomic<int> cur_next{0};
    std::atomic<int> cur_left{0};

    std::vector<std::thread> workers;
};
static int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Xcode 能抓住 stderr（和 [MBMtmd] 一样）。llama-cli 的 callback 会吞掉纯 LLAMA_LOG_INFO。
static void moe_log(const char * fmt, ...) {
    char buf[768];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    // stderr only: Jerry's llama log callback also writes to stderr, so
    // emitting through LLAMA_LOG_INFO as well duplicated every [les] line.
    fprintf(stderr, "[les] %s\n", buf);
    fflush(stderr);
}

static bool park_window_enabled() {
    const char * e = std::getenv("LLAMA_MOE_PARK_WINDOW");
    if (!e || !*e) {
        return true;
    }
    return e[0] != '0';
}

using metal_buf_fn = bool (*)(ggml_backend_buffer_t);

static metal_buf_fn lookup_metal_buf_fn(ggml_backend_buffer_t buf, const char * name) {
    if (!buf) {
        return nullptr;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
    if (!buft) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (!dev) {
        return nullptr;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) {
        return nullptr;
    }
    return (metal_buf_fn) ggml_backend_reg_get_proc_address(reg, name);
}
} // namespace

// Persistent lightweight thread pool for LES parallel expert I/O + NEON repacking.
// Keeps worker threads and their thread-local O_DIRECT staging buffers alive across layers/tokens
// to eliminate per-layer pthread_create/join and repeated 1.3 MiB buffer page-fault overhead.
struct les_io_pool {
    std::vector<std::thread> workers;
    std::mutex mtx;
    std::condition_variable cv_go;
    std::condition_variable cv_done;
    std::function<void()> fn;
    uint64_t gen = 0;
    int active = 0;
    int target_workers = 0;
    bool quit = false;

    void ensure(int n_workers) {
        if ((int) workers.size() >= n_workers) {
            return;
        }
        std::lock_guard<std::mutex> lk(mtx);
        while ((int) workers.size() < n_workers) {
            const int id = (int) workers.size();
            workers.emplace_back([this, id]() {
                uint64_t seen = 0;
                for (;;) {
                    std::function<void()> task;
                    {
                        std::unique_lock<std::mutex> ul(mtx);
                        cv_go.wait(ul, [&]() { return quit || (gen != seen && id < target_workers); });
                        if (quit) {
                            return;
                        }
                        seen = gen;
                        task = fn;
                    }
                    task();
                    {
                        std::lock_guard<std::mutex> ul(mtx);
                        if (--active == 0) {
                            cv_done.notify_one();
                        }
                    }
                }
            });
        }
    }

    // Runs `task` across `n_threads` threads (calling thread + n_threads - 1 persistent workers).
    void run(int n_threads, std::function<void()> task) {
        if (n_threads <= 1) {
            task();
            return;
        }
        const int helpers = n_threads - 1;
        ensure(helpers);
        {
            std::lock_guard<std::mutex> lk(mtx);
            fn = std::move(task);
            target_workers = helpers;
            active = helpers;
            gen++;
        }
        cv_go.notify_all();
        fn();
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv_done.wait(lk, [&]() { return active == 0; });
            fn = nullptr;
        }
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (quit) {
                return;
            }
            quit = true;
        }
        cv_go.notify_all();
        for (auto & w : workers) {
            if (w.joinable()) {
                w.join();
            }
        }
        workers.clear();
    }

    ~les_io_pool() { stop(); }
};

struct les_aligned_buf {
    uint8_t * ptr = nullptr;
    size_t    cap = 0;

    uint8_t * ensure(size_t need) {
        const size_t want = (need + 4095ull) & ~4095ull;
        if (want <= cap && ptr) {
            return ptr;
        }
        if (ptr) {
            free(ptr);
            ptr = nullptr;
            cap = 0;
        }
#if defined(_WIN32)
        ptr = (uint8_t *) _aligned_malloc(want, 4096);
#else
        void * p = nullptr;
        if (posix_memalign(&p, 4096, want) == 0) {
            ptr = (uint8_t *) p;
        }
#endif
        if (!ptr) {
            throw std::bad_alloc();
        }
        cap = want;
        return ptr;
    }

    ~les_aligned_buf() {
        if (ptr) {
#if defined(_WIN32)
            _aligned_free(ptr);
#else
            free(ptr);
#endif
        }
    }
};

// Next-layer router × current hidden (attn_post_norm). Decode only. LLAMA_MOE_LOOKAHEAD_PREFETCH=1.
// Predicted ids are preadv'd into a ping-pong tail of the shared bank after install, overlapping
// the current layer's GPU work. Hits remap for free; misses still install on the critical path.
struct lookahead_expert_prefetch {
    static constexpr int32_t kMaxDepth = 16;

    struct hit {
        int32_t expert;
        int32_t slot;
    };

    les_io_pool pf_pool;

    bool enabled = false;
    int32_t depth = 8;
    /// 真正**读盘**的专家数；0 = 只算预测、不读盘（把预测用来指导淘汰）。
    /// 由 LLAMA_MOE_PREFETCH_READ 控制，默认 = depth（旧行为）。
    int32_t read_n = 0;
    int32_t n_slots = 0;
    int32_t n_expert = 0;
    int32_t first_moe_layer = 0;
    int32_t last_moe_layer = -1;

    int32_t slot_floor() const { return n_slots - 2 * depth; }
    int32_t bank_base(int k) const { return slot_floor() + depth * (k & 1); }

    std::thread th;
    std::mutex mtx;
    std::condition_variable cv_go;
    std::condition_variable cv_done;
    std::atomic<int32_t> cur_layer{-1};
    std::atomic<int32_t> fg_active{0};
    std::atomic<bool> quit_atomic{false};
    bool quit = false;

    struct fg_guard {
        std::atomic<int32_t> & flag;
        bool active;
        fg_guard(std::atomic<int32_t> & f, bool on) : flag(f), active(on) {
            if (active) {
                flag.fetch_add(1, std::memory_order_acq_rel);
            }
        }
        ~fg_guard() {
            if (active) {
                flag.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    };

    bool is_stale_layer(int32_t target_layer) const {
        const int32_t cl = cur_layer.load(std::memory_order_acquire);
        if (cl < 0) {
            return false;
        }
        // Wrap-around from last MoE layer to first MoE layer (next token) is NOT stale.
        if (cl == last_moe_layer && target_layer == first_moe_layer) {
            return false;
        }
        return cl >= target_layer;
    }
    bool job_pending = false;
    bool job_running = false;
    int32_t job_layer = -1;
    int32_t job_bank = -1;
    int32_t job_n = 0;
    int32_t job_expert[kMaxDepth] = {};
    std::vector<int32_t> job_keep;
    int32_t arm_layer = -1;
    int32_t arm_bank = -1;
    int32_t arm_n = 0;
    int32_t arm_expert[kMaxDepth] = {};

    using read_expert_fn = std::function<bool(int, int, int, const std::vector<int32_t> &)>;
    read_expert_fn read_fn;
    // 窗口模式下 slot 由窗口 LRU 决定，不由乒乓区算出来 —— 此时传给 read_fn 的
    // slot 用 -1 作哨兵（表示「你按窗口自己挑」）。见 impl 的那个 lambda。
    bool window_mode = false;
    std::atomic<uint64_t> n_hits{0};
    std::atomic<uint64_t> n_armed{0};
    // 诊断：预读到底有没有在工作。见 arm()/take()。
    std::atomic<uint64_t> n_arm_skipped{0};   // 因上一个 job 未完成而放弃的次数
    std::atomic<uint64_t> n_waits{0};         // take() 里真的阻塞等待的次数
    std::atomic<int64_t>  n_wait_ns{0};       // 阻塞等待的总时长
    std::atomic<uint64_t> n_pred_read{0};     // worker 实际读进去的专家数
    std::atomic<uint64_t> n_pred_published{0};// 预读发布进窗口（真正变成缓存条目）的次数
    std::atomic<uint64_t> n_predict_only{0};  // 只预测不读盘的次数（轻量组合模式）
    std::atomic<uint64_t> n_evict_saved{0};   // 因「预测会用」而被跳过的淘汰次数
    std::atomic<uint64_t> n_evict_forced{0};  // pass0 找不到非预测候选、被迫进入 pass1 的次数
    std::atomic<uint64_t> n_pred_cached{0};   // arm 时因「目标层已有」而被过滤掉的预测数
    std::atomic<uint64_t> n_used_from_pf{0};  // 主路径用到的专家里，落在**预读区**的次数
                                              // （用完不保留，本层结束就被重填冲掉）
    std::atomic<uint64_t> n_evict_total{0};   // 淘汰总次数
    std::atomic<uint64_t> n_pred_bytes{0};    // worker 实际读进去的字节
    bool ready = false;

    void init(int32_t slots, int32_t experts, int32_t first_moe, int32_t last_moe, int32_t model_prefetch_k, read_expert_fn fn) {
        n_slots = slots;
        n_expert = experts;
        first_moe_layer = first_moe >= 0 ? first_moe : 0;
        last_moe_layer = last_moe;
        read_fn = std::move(fn);
        ready = true;

        int want = model_prefetch_k;
        if (want <= 0) {
            const char * on = std::getenv("LLAMA_MOE_LOOKAHEAD_PREFETCH");
            if (std::getenv("LLAMA_MOE_FATE") || std::getenv("LLAMA_MOE_FATE_DEPTH")) {
                moe_log("lookahead-prefetch: off, and LLAMA_MOE_FATE* is no longer read; "
                        "use --moe-prefetch-k or LLAMA_MOE_LOOKAHEAD_PREFETCH[=_DEPTH]");
            } else {
                moe_log("lookahead-prefetch: off (k=0, env=%s)", on ? on : "unset");
            }
        }
        {
            const char * rs = std::getenv("LLAMA_MOE_PREFETCH_READ");
            read_n = rs ? std::atoi(rs) : -1;   // -1 = 跟随 depth
        }
        set_depth(want);
        if (read_n < 0 || read_n > depth) {
            read_n = depth;                     // 默认与 depth 一致（旧行为）
        }
    }

    void set_depth(int32_t want) {
        if (!ready) {
            return;
        }
        if (want < 0) {
            want = 0;
        }
        if (want > kMaxDepth) {
            want = kMaxDepth;
        }
        if (want > 0 && n_slots < 2 * want + 8) {
            moe_log("lookahead-prefetch: off, bank %d too small for depth %d", (int) n_slots, (int) want);
            want = 0;
        }
        const int32_t cur = enabled ? depth : 0;
        if (want == cur && (want == 0 || th.joinable())) {
            return;
        }

        {
            std::unique_lock<std::mutex> lk(mtx);
            if (job_running) {
                cv_done.wait(lk, [this]() { return !job_running; });
            }
            job_pending = false;
            arm_layer = -1;
            arm_n = 0;
            if (want > 0) {
                depth = want;
                enabled = true;
            } else {
                enabled = false;
            }
        }

        if (enabled && !th.joinable()) {
            quit = false;
            quit_atomic.store(false, std::memory_order_release);
            th = std::thread([this]() { worker(); });
        }

        if (enabled) {
            moe_log("lookahead-prefetch: on depth=%d reserved=[%d,%d)", (int) depth, (int) slot_floor(), (int) n_slots);
        } else {
            moe_log("lookahead-prefetch: off (depth=0)");
        }
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            quit = true;
            quit_atomic.store(true, std::memory_order_release);
        }
        cv_go.notify_all();
        if (th.joinable()) {
            th.join();
        }
        enabled = false;
    }

    void drain() {
        if (!enabled) {
            return;
        }
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [this]() { return !job_running && !job_pending; });
        arm_layer = -1;
        arm_n = 0;
    }

    void report() const {
        if (n_armed.load(std::memory_order_relaxed) == 0) {
            return;
        }
        const uint64_t armed = n_armed.load(std::memory_order_relaxed);
        const uint64_t hits = n_hits.load(std::memory_order_relaxed);
        const uint64_t preds = armed * (uint64_t) depth;
        moe_log("lookahead-prefetch: armed=%llu hits=%llu (%.1f%% of predictions)",
            (unsigned long long) armed,
            (unsigned long long) hits,
            preds ? 100.0 * (double) hits / (double) preds : 0.0);
    }

    void reset() {
        std::lock_guard<std::mutex> lk(mtx);
        arm_layer = -1;
        arm_n = 0;
    }

    void take(int32_t layer, std::vector<hit> & out) {
        if (!enabled) {
            return;
        }
        std::unique_lock<std::mutex> lk(mtx);

        if (window_mode) {
            // 窗口模式：worker 与缓存**共用同一片 slot**，但**不需要等它**。
            //
            // 为什么可以不等（这是「缓存 + 预读结合」的关键）：
            //   1. worker 认领 slot 时标 `kSlotPending`，主路径分配/淘汰都跳过它 ——
            //      既不会覆盖 worker 正在写的位置，也不会把半成品当成有效条目；
            //   2. 主路径要的专家如果 worker 已经**发布**完成，`expert_to_slot` 里就有，
            //      自然算命中；没发布就按未命中自己读（最多重复读一次，代价有界）；
            //   3. worker 读盘时**不持锁**（见 install_prefetch_into_window），
            //      所以不会把主线程挡在 mutex 上。
            //
            // 以前这里无条件等整批 K 个读完，实测每 token 白等 43ms ——
            // 那才是「缓存与预读互斥」的真正原因，不是两者本质冲突。
            arm_layer = -1;
            arm_n = 0;
            return;
        }

        // 乒乓模式：worker 写尾部专用区 [slot_floor, n_slots)，主路径只用
        // [0, slot_floor)（见 process() 里 alloc_hi = slot_floor），两者**不重叠**，
        // 所以不需要等 worker。
        //
        // 以前这里无条件 cv_done.wait()，等的是**整批 K 个专家**（含主路径根本
        // 不需要的那些）。实测代价很大：K=8 时每 token 白等 54.6ms、K=16 时 259ms
        // —— 比整步还长，直接把预读的收益吃光。
        // 现在改成：**只接受已经完成、且正是本层**的预读结果；没好的就跳过，
        // 主路径按未命中正常读（本来也要读）。
        if (job_running) {
            // 结果还没好。arm_layer 仍是上一次的值，下面的一致性检查会拦住它。
            return;
        }
        if (arm_layer != layer || arm_n <= 0) {
            arm_layer = -1;
            arm_n = 0;
            return;
        }
        const int32_t base = bank_base(arm_bank);
        for (int k = 0; k < arm_n; ++k) {
            out.push_back({ arm_expert[k], base + k });
        }
        arm_layer = -1;
        arm_n = 0;
    }

    void arm(int32_t layer_next, const std::vector<int32_t> & candidates,
             const std::vector<int32_t> & keep) {
        if (!enabled || layer_next < first_moe_layer || layer_next > last_moe_layer || candidates.empty()) {
            return;
        }

        // read_n == 0：只要预测、不读盘。这是「缓存 + 预测」的轻量组合形态。
        // 预测本身由调用方（impl::process）存下来供淘汰参考。
        if (read_n <= 0) {
            n_predict_only.fetch_add(1, std::memory_order_relaxed);
            return;
        }

        std::lock_guard<std::mutex> lk(mtx);
        if (job_pending) {
            // Overwrite unstarted pending job with newer layer target
            n_arm_skipped.fetch_add(1, std::memory_order_relaxed);
        }
        job_layer = layer_next;
        job_bank = layer_next & 1;
        job_n = 0;
        std::vector<uint8_t> seen((size_t) n_expert, 0);
        for (int32_t e : candidates) {
            if (job_n >= read_n) {   // 只读 read_n 个（<= depth）；read_n==0 已在上面返回
                break;
            }
            if (e < 0 || e >= n_expert || seen[(size_t) e]) {
                continue;
            }
            seen[(size_t) e] = 1;
            job_expert[job_n++] = e;
        }
        if (job_n <= 0) {
            return;
        }
        for (int k = job_n; k < kMaxDepth; ++k) {
            job_expert[k] = -1;
        }
        if (window_mode) {
            job_keep = keep;
        }
        job_pending = true;
        n_armed.fetch_add(1, std::memory_order_relaxed);
        cv_go.notify_one();
    }

    void worker() {
        for (;;) {
            int32_t layer = -1;
            int32_t bank = -1;
            int32_t n = 0;
            int32_t ex[kMaxDepth];
            std::vector<int32_t> keep;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_go.wait(lk, [this]() { return quit || job_pending; });
                if (quit) {
                    return;
                }
                job_pending = false;
                job_running = true;
                layer = job_layer;
                bank = job_bank;
                n = job_n;
                memcpy(ex, job_expert, sizeof(ex));
                keep = std::move(job_keep);
            }
            if (window_mode) {
                if (is_stale_layer(layer)) {
                    std::lock_guard<std::mutex> lk(mtx);
                    job_running = false;
                    cv_done.notify_all();
                    continue;
                }
            }
            const int32_t base = bank_base(bank);
            static const int pf_th_cap = []() {
                const char * s = std::getenv("LLAMA_MOE_PF_THREADS");
                const int v = s ? std::atoi(s) : 2;
                return (v > 0 && v <= 16) ? v : 2;
            }();
            const int n_th = std::max(1, std::min(std::min(les_io_threads(), pf_th_cap), n));
            // The prefetch worker yields while the foreground installs its own misses:
            // the UFS is bandwidth-saturated, so reading alongside the foreground just steals
            // its bandwidth (measured ~5% slower when disabled). LLAMA_MOE_PF_YIELD_FG=0
            // disables the yield for experiments.
            static const int pf_yield_fg = []() {
                const char * e = std::getenv("LLAMA_MOE_PF_YIELD_FG");
                return (e && *e && *e == '0') ? 0 : 1;
            }();
            std::atomic<int> next{0};
            auto read_one = [&]() {
                for (;;) {
                    // Mid-batch cancellation: yield immediately when main thread has reached `layer`
                    // (and, optionally, when foreground UFS reads are active).
                    if (quit_atomic.load(std::memory_order_acquire) ||
                        (pf_yield_fg && fg_active.load(std::memory_order_acquire) > 0) ||
                        (window_mode && is_stale_layer(layer))) {
                        break;
                    }
                    const int k = next.fetch_add(1, std::memory_order_relaxed);
                    if (k >= n) {
                        break;
                    }
                    if (ex[k] < 0) {
                        continue;
                    }
                    try {
                        // 窗口模式传 -1：让 impl 按目标层的窗口 LRU 挑 slot。
                        // 预读写进**目标层自己的窗口**，而不是尾部乒乓区 ——
                        // 这样预读成果直接变成那层的缓存命中，不需要再搬一次。
                        if (read_fn(layer, ex[k], window_mode ? -1 : (base + k), keep)) {
                            n_pred_read.fetch_add(1, std::memory_order_relaxed);
                            n_pred_published.fetch_add(1, std::memory_order_relaxed);
                        }
                    } catch (...) {
                        ex[k] = -1;
                    }
                }
            };
            pf_pool.run(n_th, read_one);
            {
                std::lock_guard<std::mutex> lk(mtx);
                arm_layer = layer;
                arm_bank = bank;
                arm_n = n;
                memcpy(arm_expert, ex, sizeof(arm_expert));
                job_running = false;
            }
            cv_done.notify_all();
        }
    }
};

// Access is serialized by the model mutex. A new context must fence writes into
// the shared tensors even if its own private decode windows are disabled.
struct llama_model::moe_window_group {
    bool exclusive = true;
    std::future<void> prefill_reads;
    std::atomic<bool> stop_prefill{false};

    void drain_prefill() {
        if (prefill_reads.valid()) {
            stop_prefill.store(true, std::memory_order_relaxed);
            prefill_reads.wait();
        }
    }
};

struct llama_moe_slot_runtime::impl {
    using repack_slot_fn_t      = bool   (*)(ggml_tensor * tensor, int64_t slot, const void * data, size_t size);
    using tiled_slice_size_fn_t = size_t (*)(const ggml_tensor * tensor);
    using repack_to_buf_fn_t    = bool   (*)(const ggml_tensor * tensor, void * dst, const void * src, size_t src_size);

    struct binding {
        ggml_tensor * tensor = nullptr;
        const llama_moe_experts_entry * entry = nullptr;
        repack_slot_fn_t repack_slot = nullptr;
        repack_to_buf_fn_t repack_to_buf = nullptr;
        size_t tiled_slice_bytes = 0;
    };

    // Bytes actually occupied by one expert slot in a bound tensor. Tiled
    // backends (Hexagon NPU) pad each slot to whole 32x32 tiles, so the
    // GGUF flat bytes_per_expert is NOT the slot stride there.
    static size_t binding_slot_bytes(const binding & b) {
        return b.tiled_slice_bytes ? b.tiled_slice_bytes : (size_t) b.entry->bytes_per_expert;
    }

    struct htp_tiled_layer_meta {
        uint64_t base_offset;
        uint64_t expert_stride;
        uint32_t n_fams;
        uint32_t fam_tiled_bytes[4];
    };

    struct htp_tiled_header {
        char     magic[8];
        uint32_t version;
        uint32_t n_layers;
        uint32_t n_experts;
        uint32_t n_fams_max;
        uint64_t src_file_size;
        htp_tiled_layer_meta layers[128];
    };
    static constexpr size_t kTiledHeaderBytes = 8192;

    // 一次读取要用的「打包视图」：prefill 和 decode 各有自己的一套张量与文件布局。
    // 抽出来是为了让 read_expert_directv 能按阶段选，不用复制读取逻辑。
    struct pack_view {
        const std::vector<binding> * bindings = nullptr;
        const std::vector<size_t>  * order    = nullptr;
        size_t base = 0;
        size_t stride = 0;
        std::string path;
        bool ok = false;

        bool valid() const { return ok && bindings && order; }
    };

    struct layer_state {
        bool enabled = false;
        bool pack_ok = false;
        int32_t window_start = 0;   // 本层 decode 窗口的起始 slot（0 表示未启用窗口）
        /// 本层窗口的**总宽度**（缓存区 c_il + 预读暂存区 K）。各层可不同 ——
        /// 见 llama_model::moe_layer_windows()：热层给大、冷层给小。
        /// window_start 恒为 0（每层有自己的 decode 张量，slot 空间就是 [0, width)）。
        int32_t window_width = 0;
        int32_t dec_slot_base = -2;
        int32_t dec_width = 0;
        size_t pack_base = 0;
        size_t pack_bytes = 0;
        size_t pack_stride = 0;
        std::string pack_path;
        std::vector<binding> bindings;
        std::vector<size_t> pack_order; // bindings sorted by file offset, i.e. experts packed order

        // decode 专用的一套（每层独立窗口，ne[2] = c）。prefill 用上面那套。
        bool dec_pack_ok = false;
        bool same_window_pack = false;
        int32_t previous_prefill_rows = 0;
        std::vector<int32_t> ranked_experts;
        size_t dec_pack_base = 0;
        size_t dec_pack_stride = 0;
        std::string dec_pack_path;
        std::vector<binding> dec_bindings;
        std::vector<size_t> dec_pack_order;

        // Pre-tiled sidecar metadata for this layer (when loaded from <model>.htp-tiled)
        bool     tiled_ok = false;
        uint64_t tiled_base = 0;
        uint64_t tiled_stride = 0;
        uint32_t tiled_fam_bytes[4] = {};

        ///
        std::vector<uint8_t> promoted;

        /// 预读成功发布进本窗口的次数（诊断用；与 n_hits 的区别是后者统计的是
        /// 主路径命中，这里统计 worker 的产出）。
        uint64_t n_prefetch_published = 0;
        std::vector<int32_t> slot_to_expert;
        std::vector<int32_t> expert_to_slot;
        std::vector<uint64_t> slot_age;
        std::vector<uint8_t> slot_prefetched;   // 1 = unused speculative prefetch (evict before used cache slots)
        std::vector<int32_t> inflight_slot;     // expert -> kSlotPending slot currently being read by prefetch worker (-1 if none)
        std::condition_variable inflight_cv;
        bool fg_busy = false;                   // true while process() holds this layer (prevents prefetch claims during cv waits)
        bool split_built = false;               // true when graph built matmul_split deferred trigger for this layer
        uint64_t age = 0;
        std::mutex mutex;
    };
    struct map_userdata {
        llama_moe_slot_runtime * runtime = nullptr;
        int layer = -1;
    };

    struct pending_install {
        int32_t expert = -1;
        int32_t slot = -1;
    int32_t window_slot = -1;
    bool wait_inflight = false;
    };

    struct install_timing {
        int n = 0;
        int n_win = 0;   // copied from decode window, no disk read
        int n_th = 0;
        bool pack = false;
        int64_t wall_ns = 0;
        int64_t pread_sum_ns = 0;
        int64_t pread_max_ns = 0;
        size_t bytes = 0;
    };

    // 「合并相邻专家读」可行性统计。见 accumulate_runs() 的注释。
    struct run_stats {
        int n          = 0;   // 连续段总数（仅按 expert id 连续划分）
        int experts    = 0;   // 落在段里的专家数（应等于 miss 总数）
        int max        = 0;   // 最长段
        int ok_n       = 0;   // 段内 slot 也连号的段数（可零拷贝合并）
        int ok_ex      = 0;   // 这些段覆盖的专家数
        int scatter_n  = 0;   // slot 不连号、需 scratch 中转的段数
        int scatter_ex = 0;
    };

    struct ubatch_acc {
        int n_tokens = 0;
        int n_used = 0;
        int n_layers = 0;
        int unique_sum = 0;
        int miss_sum = 0;
        int win_sum = 0;   // experts copied from decode window this ubatch
        int n_th = 0;
        int pack_layers = 0;
        int64_t wall_ns = 0;
        int64_t pread_sum_ns = 0;
        size_t bytes = 0;
        run_stats runs;
        // LES2 filter diagnostics (decode only)
        int filter_calls = 0;
        int filter_pred_sum = 0;
        int filter_hit_sum = 0;
        int filter_fb_sum = 0;
        int filter_used_sum = 0;
        int filter_k_sum = 0;
    };

    struct io_stats {
        std::atomic<uint64_t> n_miss{0};
        std::atomic<uint64_t> n_bytes{0};
        std::atomic<int64_t>  pread_ns{0};
        std::atomic<int64_t>  io_read_ns{0};
        std::atomic<int64_t>  io_repack_ns{0};
    };

    /// 每层「下一步预测会用到的专家」列表，由上一层 arm() 写入、本层 process() 消费。
    /// 用途是**零 I/O 成本**地改进淘汰：预测会用的条目不该被换出去。
    std::vector<std::vector<int32_t>> predicted;
    std::mutex pred_mtx;
    // Reused scratch for the LES2 decode filter (main thread only).
    std::vector<uint8_t> filter_pred_flag;
    std::vector<uint8_t> filter_chosen;

    // 整个进程的完整 I/O 计量（主路径 + 预读），见 readv_span。
    std::atomic<uint64_t> io_bytes_all{0};
    std::atomic<uint64_t> io_calls_all{0};
    uint64_t last_io_bytes = 0;
    uint64_t last_io_calls = 0;
    // 「图执行期间的专家管理耗时」累计，见 add_process_ns。
    std::atomic<int64_t> process_ns{0};
    // 诊断：把 process() 内部再拆三层，用来定位「记账 3.5 → 19.5 ms」那笔异常。
    // 三者的和是 process_ns 的子集，差值就是其余部分（分配、淘汰、统计等）。
    std::atomic<int64_t> readids_ns{0};
    std::atomic<int64_t> install_ns{0};
    std::atomic<int64_t> writeids_ns{0};
    // 诊断：各层「用到的专家并集」大小之和（= 图里真正要做的 (行,专家) matvec 次数）。
    // 用来区分 ε 是「按并集大小（kernel 次数）」还是「按字节」增长。
    std::atomic<int64_t> unique_sum{0};
    // 诊断：逐层 miss 累计（只统计 decode 步）。用来判断「每层均匀 1.x 个」还是
    // 「少数层很多」—— 前者意味着 40 次串行等待，后者只需解决几层。
    std::vector<uint64_t> miss_per_layer;
    std::vector<uint64_t> prefill_bytes_per_layer;
    /// miss 在 selected_experts（按分数降序）里的**位置**直方图。
    /// 用来判断能否用「固定尾部预留」代替排序：
    /// 若 miss 集中在末尾几位，就把末尾几位划成第二组，求和顺序不变（可保逐字节一致）。
    /// A2：每层 MoE 的 n_expert_used 里，**末尾**这么多位置允许延后读取。
    ///
    /// 动机：miss 高度集中在分数顺序的末尾（实测 0:0.03 ... 7:0.22）。把这些位置
    /// 的缺失专家延后到「前面那些已驻留专家算完之后」再读，读就与 GPU 计算重叠了。
    /// 固定按位置切（而不是按是否驻留排序切）能保持求和顺序不变 → 输出逐字节一致。
    int32_t matmul_split = 0;

    /// 每层被延后读取的 (expert, slot)，由 phase A 写入、phase B 消费。
    std::vector<std::vector<pending_install>> deferred;
    /// Hit-First 重排的逆置换（单 token decode），由 phase A 写入、phase B 零同步 CPU op 写出。
    std::vector<std::vector<int32_t>> inv_perm;

    uint64_t miss_pos[16] = {};
    uint64_t miss_pos_steps = 0;
    uint64_t miss_per_layer_steps = 0;
    int64_t last_process_ns = 0;
    uint64_t last_flush_idx = 0;
    // 预读诊断字段的增量基线，见 flush_ubatch。
    uint64_t last_arm_skipped = 0;
    uint64_t last_wait_count = 0;
    int64_t  last_wait_ns = 0;
    uint64_t last_pred_read = 0;
    uint64_t last_pf_hits = 0;
    uint64_t last_pf_pub = 0;
    uint64_t pf_unique = 0;
    uint64_t pf_disk = 0;
    uint64_t pf_win = 0;

    explicit impl(const llama_model & model) :
        predicted(model.layers.size()),
        miss_per_layer(model.layers.size(), 0),
        deferred(model.layers.size()),
        inv_perm(model.layers.size()),
        model(model),
        n_expert((int32_t) model.hparams.n_expert),
        n_slots(model.moe_slot_bank_size()),
        layers(model.layers.size()),
        prefill_bytes_per_layer(model.layers.size(), 0),
        userdata(model.layers.size()) {
        for (size_t il = 0; il < model.layers.size(); ++il) {
            auto & state = layers[il];
            const auto & layer = model.layers[il];

            // expect_slots=0: derive the slot count from the tensor ne[2].
            bind(state, layer.ffn_gate_up_exps, 0);
            bind(state, layer.ffn_gate_exps,    0);
            bind(state, layer.ffn_up_exps,      0);
            bind(state, layer.ffn_down_exps,    0);

            if (state.bindings.empty()) {
                continue;
            }
            if (!layer.ffn_down_exps ||
                (!layer.ffn_gate_up_exps && (!layer.ffn_gate_exps || !layer.ffn_up_exps))) {
                throw std::runtime_error(format("incomplete MoE slot bindings for layer %zu", il));
            }

            state.enabled = true;
            finalize_pack(state);
            state.slot_to_expert.assign(n_slots, kSlotFree);
            state.expert_to_slot.assign(n_expert, kSlotFree);
            state.slot_age.assign(n_slots, 0);
            state.slot_prefetched.assign(n_slots, 0);
            state.inflight_slot.assign(n_expert, -1);
            state.promoted.assign(n_slots, 0);
            // window_start 不在这里算 —— decode_window 要到 resolve_decode_window()
            // 才确定，此处还是 0。在那边统一赋值，否则所有层会共用窗口起点 [0, W)，
            // 层间互相覆盖（曾经的实际 bug）。
            userdata[il] = { nullptr, (int) il };
            n_enabled++;
            if (first_moe_layer < 0) {
                first_moe_layer = (int) il;
            }
            last_moe_layer = (int) il;
            if (state.pack_ok) {
                n_pack_ok++;
            }
            for (const auto & b : state.bindings) {
                if (b.tensor && b.tensor->view_src) {
                    shared_bank = true;
                    break;
                }
            }
        }
        size_t stride0 = 0;
        if (last_moe_layer >= 0) {
            stride0 = layers[(size_t) last_moe_layer].pack_bytes;
            for (const auto & layer : layers) {
                if (layer.enabled && layer.pack_bytes > 0) {
                    stride0 = layer.pack_bytes;
                    break;
                }
            }
        }
        // Experts loading preadv's the packed expert span straight into its slot, which requires both a
        // packed layout and CPU-addressable slot tensors. Do not guess either, and do not silently fall
        // back to an upload path: private Metal buffers (non-unified memory) expose tensor->data as a
        // virtual address that is not writable from the CPU.
        for (const auto & layer : layers) {
            if (layer.enabled && !layer.pack_ok) {
                throw std::runtime_error(
                    "MoE experts layer is not packed; preadv loading requires gate/up/down contiguous per expert");
            }
            for (const auto & b : layer.bindings) {
                if (!b.tensor->buffer || !ggml_backend_buffer_is_host_addressable(b.tensor->buffer)) {
                    throw std::runtime_error(format(
                        "MoE slot tensor '%s' is not CPU-addressable; preadv loading requires host-visible slots",
                        ggml_get_name(b.tensor)));
                }
            }
        }

        moe_log("init pack=%s pack_layers=%d/%d bank=%d shared=%s experts=%d io_threads=%d stride0=%zu preadv=on park_window=%s",
            n_pack_ok == n_enabled && n_enabled > 0 ? "on" : (n_pack_ok > 0 ? "partial" : "off"),
            n_pack_ok, n_enabled, (int) n_slots, shared_bank ? "on" : "off",
            (int) n_expert, les_io_threads(), stride0,
            park_window_enabled() ? "on" : "off");

        lookahead.init((int32_t) n_slots, n_expert, first_moe_layer, last_moe_layer, model.moe_prefetch_slots(),
            [this](int layer, int expert, int slot, const std::vector<int32_t> & keep) {
                if (slot < 0) {
                    return install_prefetch_into_window(layer, expert, keep);
                }
                read_expert_directv(layers[(size_t) layer], expert, slot);
                return true;
            });
        resolve_decode_window();
        {
            const char * e = std::getenv("LLAMA_MOE_MATMUL_SPLIT");
            matmul_split = e ? std::atoi(e) : 0;
            if (matmul_split > 0) {
                moe_log("matmul-split: 末尾 %d 个位置的缺失专家延后读取（读与算重叠）",
                        (int) matmul_split);
            }
        }

        // decode 窗口那一套绑定要等 resolve_decode_window() —— 它依赖 shared_bank
        // 和 last_moe_layer，两者都在上面的层循环里才确定。
        if (decode_window > 0) {
            // 模型侧每层张量的宽度是 c_il + K（缓存区 + 预读暂存区），**按层不同**。
            // 见 qwen35moe.cpp 与 install_prefetch_into_window 的分区说明。
            int n_dec = 0;
            int n_dec_pack_ok = 0;
            std::string fail;
            for (size_t il = 0; il < model.layers.size() && fail.empty(); ++il) {
                auto & state = layers[il];
                if (!state.enabled) {
                    continue;
                }
                const auto & layer = model.layers[il];
                const std::pair<ggml_tensor *, const char *> fam[4] = {
                    { layer.ffn_gate_up_exps_dec, "gate_up" },
                    { layer.ffn_gate_exps_dec,    "gate"    },
                    { layer.ffn_up_exps_dec,      "up"      },
                    { layer.ffn_down_exps_dec,    "down"    },
                };
                for (int k = 0; k < 4 && fail.empty(); ++k) {
                    if (!fam[k].first) {
                        continue;
                    }
                    try {
                        const int32_t expect = layer_width[il] > 0 ? layer_width[il]
                                                                   : decode_window + prefetch_slots;
                        bind(state, fam[k].first, expect, &state.dec_bindings);
                    } catch (const std::exception & e) {
                        ggml_tensor * t = fam[k].first;
                        fail = format("layer %zu family %s: name=%s ne2=%lld nbytes=%zu "
                                      "win=%d :: %s",
                                      il, fam[k].second, ggml_get_name(t),
                                      (long long) t->ne[2], ggml_nbytes(t),
                                      (int) decode_window, e.what());
                    }
                }
                if (fail.empty() && state.dec_bindings.empty()) {
                    fail = format("layer %zu has no decode tensors", il);
                }
                if (fail.empty()) {
                    state.dec_slot_base = -1;
                    state.dec_width = 0;
                    for (const auto & nb : state.dec_bindings) {
                        if (!nb.tensor || !nb.tensor->view_src || nb.entry->bytes_per_expert == 0) {
                            state.dec_slot_base = -2;
                            break;
                        }
                        const int32_t sb = (int32_t) (nb.tensor->view_offs / nb.entry->bytes_per_expert);
                        if (state.dec_slot_base == -1) {
                            state.dec_slot_base = sb;
                        } else if (state.dec_slot_base != sb) {
                            state.dec_slot_base = -2;
                            break;
                        }
                        const int32_t dw = (int32_t) nb.tensor->ne[2];
                        if (state.dec_width == 0) {
                            state.dec_width = dw;
                        } else if (state.dec_width != dw) {
                            state.dec_width = -1;
                        }
                    }
                    finalize_pack(state.dec_bindings, state.dec_pack_order, state.dec_pack_ok,
                                  state.dec_pack_base, state.dec_pack_stride, state.dec_pack_path);
                    state.same_window_pack = state.pack_ok && state.dec_pack_ok &&
                        state.pack_order.size() == state.dec_pack_order.size() &&
                        std::equal(state.pack_order.begin(), state.pack_order.end(), state.dec_pack_order.begin(),
                            [&](size_t a, size_t b) { return state.bindings[a].entry == state.dec_bindings[b].entry; });
                    n_dec++;
                    n_dec_pack_ok += state.dec_pack_ok;
                }
            }
            if (!fail.empty()) {
                // 绑不上就退回共享 bank（那是正确路径），但必须**大声**报出来 ——
                // 静默回退会让人以为窗口生效了，测出来的数是假的。
                // Model and runtime widths must agree (decode_window + prefetch slots).
                moe_log("decode-cache: 绑定失败，回退到共享 bank（窗口关闭）。原因: %s",
                        fail.c_str());
                moe_log("decode-cache: expected width %d = decode_window %d + prefetch %d; "
                        "mismatch with tensor ne2 means LLAMA_MOE_DECODE_WINDOW / "
                        "LLAMA_MOE_LOOKAHEAD_PREFETCH[_DEPTH] differ between model load and runtime",
                        (int) (decode_window + prefetch_slots), (int) decode_window,
                        (int) prefetch_slots);
                for (auto & st : layers) {
                    st.dec_bindings.clear();
                    st.dec_pack_order.clear();
                    st.dec_pack_ok = false;
                }
                decode_window = 0;
            } else {
                moe_log("decode-cache: %d 层绑定 decode 张量（基础 cache %d + prefetch %d slot，pack %d/%d）",
                        n_dec, (int) decode_window, (int) prefetch_slots, n_dec_pack_ok, n_dec);
            }
        }
        zero_copy_prefill = [] {
            const char * z = std::getenv("OMNI_P_ZEROCOPY");
            return z && *z && *z != '0';
        }();
        if (zero_copy_prefill) {
            int ok = 0;
            for (const auto & st : layers) {
                if (!st.enabled || st.dec_slot_base < 0 || st.dec_width <= 0) {
                    continue;
                }
                bool addr_ok = st.dec_slot_base >= n_slots;
                for (const auto & b : st.bindings) {
                    if (!b.tensor || st.dec_slot_base + st.dec_width > (int32_t) b.tensor->ne[2]) {
                        addr_ok = false;
                        break;
                    }
                }
                if (addr_ok) {
                    ++ok;
                }
            }
            moe_log("prefill-zero-copy: %s (%d/%zu layers reference decode window slots, bank=%d)",
                    ok > 0 ? "on" : "unavailable", ok, layers.size(), (int) n_slots);
            if (ok == 0) {
                zero_copy_prefill = false;
            }
        }
        sweep_init();
        if (shared_bank) {
            std::lock_guard<std::mutex> lock(model.moe_window_users_mutex);
            window_users = model.moe_window_users.lock();
            if (window_users) {
                window_users->drain_prefill();
                window_users->exclusive = false;
            } else {
                window_users = std::make_shared<llama_model::moe_window_group>();
                model.moe_window_users = window_users;
            }
        }
        prewarm_init();
        prewarm_init();
        tiled_sidecar_init();
        pf_init();
        if (lookahead.enabled) {
            // Prefill lookahead is only valid with a shared bank (pf_k < 2).
            const bool prefill_pf = shared_bank && decode_window > 0 && pf_k < 2 && lookahead.read_n > 0;
            moe_log("lookahead-split: read=%d predict=%d prefill_conc=%d prefill_prefetch=%s io_threads=%d",
                    (int) lookahead.read_n,
                    moe_env_on("LLAMA_MOE_PREFETCH_PREDICT", true) ? 1 : 0,
                    moe_prefill_prefetch_concurrency(),
                    prefill_pf ? "on" : "off",
                    les_io_threads());
        }
    }

    /// 预读专用：把一个 expert 读进**目标层自己的窗口**（按窗口 LRU 挑 slot）。
    ///
    /// 与 process() 的安装路径共用同一套 slot 选择规则，所以预读的成果对那层来说
    /// 就是一次普通的缓存命中 —— 不需要乒乓区、也不需要事后搬运。
    ///
    /// 调用时机保证安全：预读在层 L-1 的 process() 里 arm、在层 L 的 process()
    /// 开头 take() 处等它结束，所以 worker 动层 L 的窗口时，层 L 没有在跑。
    /// 清空一层缓存的映射表。
    ///
    /// 保留 `kSlotPending`：那是预读 worker 已认领、正在写的 slot。正常路径上
    /// 清空只发生在 prefill→decode 边界（那时没有 worker 在飞），但保留判断更安全
    /// —— 否则会把 worker 的位置标成空闲，主路径分配过去就撞车了。
    ///
    static void clear_layer_cache(layer_state & st, bool keep_promoted = false) {
        std::vector<std::pair<int32_t, int32_t>> keep;
        if (keep_promoted) {
            for (size_t slot = 0; slot < st.slot_to_expert.size(); ++slot) {
                const int32_t resident = st.slot_to_expert[slot];
                if (resident >= 0 && slot < st.promoted.size() && st.promoted[slot]) {
                    keep.emplace_back(resident, (int32_t) slot);
                }
            }
        }
        for (size_t s = 0; s < st.slot_to_expert.size(); ++s) {
            if (st.slot_to_expert[s] != kSlotPending) {
                st.slot_to_expert[s] = kSlotFree;
                if (s < st.slot_prefetched.size()) {
                    st.slot_prefetched[s] = 0;
                }
            }
        }
        // expert_to_slot 不能整体清：pending 的专家此时还没登记，所以直接全清是安全的。
        std::fill(st.expert_to_slot.begin(), st.expert_to_slot.end(), kSlotFree);
        for (const auto & p : keep) {
            st.slot_to_expert[(size_t) p.second] = p.first;
            st.expert_to_slot[(size_t) p.first]  = p.second;
        }
    }

    /// 预读：把一个预测专家读进**目标层自己的窗口**，与缓存共用同一片 slot 池。
    ///
    /// 关键设计：**锁内只做「认领 slot」，读盘在锁外，读完再锁内「发布」**。
    ///
    /// 为什么必须这样：以前这个函数从头到尾持着 `st.mutex` 读盘（每次读 ~1ms），
    /// 而主线程的 `process()` 要拿同一把锁 —— 于是主线程被 worker 的读盘挡住，
    /// 实测每 token 白等 43ms。**这才是「缓存与预读互斥」的真正原因**，
    /// 不是两者本质上冲突。
    ///
    /// 认领期间该 slot 标成 `kSlotPending`：主路径分配/淘汰都会跳过它，
    /// 所以主线程既不会覆盖它、也不会误用未写完的内容。
    /// 认领一个槽位并标 `kSlotPending`（内容尚未写入）。**调用方必须已持 st.mutex**。
    ///
    /// `cache_only` 决定从哪一段挑：
    ///   true  → 只在**缓存区** [window_start, window_start + c_il) 里挑（预热用；
    ///           预热的是「会跨 token 复用」的专家，本就该进缓存区）
    ///   false → 在**预读区**里挑（预读用；统一模式下就是整层窗口）
    ///
    /// 返回 -1 = 该专家已在窗口里，或无处可放。
    static bool is_promoted_slot(const layer_state & st, int32_t slot) {
        return slot >= 0 && (size_t) slot < st.promoted.size() && st.promoted[(size_t) slot];
    }

    int32_t claim_slot_in_window(layer_state & st, int32_t expert, bool cache_only,
                                 const std::vector<int32_t> * keep = nullptr,
                                 bool mark_inflight = false) {
        if (decode_window <= 0 || expert < 0 || expert >= n_expert) {
            return -1;
        }
        if (mark_inflight && st.fg_busy) {
            return -1;   // main thread owns this layer right now
        }
        if (st.expert_to_slot[(size_t) expert] >= 0 || st.inflight_slot[(size_t) expert] >= 0) {
            return -1;   // already cached or already being read by another prefetch thread
        }
        const int32_t w_il = st.window_width > 0 ? st.window_width : (decode_window + prefetch_slots);
        const int32_t c_il = std::max<int32_t>(1, w_il - prefetch_slots);
        const int32_t lo = st.window_start;
        const int32_t hi = cache_only ? st.window_start + c_il
                                      : st.window_start + w_il;
        const int32_t from = cache_only ? lo
                                        : (prefetch_unified ? lo : st.window_start + c_il);

        int32_t slot = -1;
        for (int32_t cand = from; cand < hi; ++cand) {
            if (st.slot_to_expert[(size_t) cand] == kSlotFree) {
                slot = cand;
                break;
            }
        }
        if (slot < 0) {
            // Prefer evicting unused speculative prefetched slots (slot_prefetched == 1)
            // before genuinely used cache slots (slot_prefetched == 0), breaking ties by oldest age.
            bool best_is_pf = false;
            uint64_t oldest = UINT64_MAX;
            for (int32_t cand = from; cand < hi; ++cand) {
                const int32_t resident = st.slot_to_expert[(size_t) cand];
                if (resident == kSlotPending) {
                    continue;
                }
                // A speculative read may only evict an unprotected resident.
                if (keep && std::find(keep->begin(), keep->end(), resident) != keep->end()) {
                    continue;
                }
                if (is_promoted_slot(st, cand)) {
                    continue;
                }
                const bool cand_pf = st.slot_prefetched[(size_t) cand] != 0;
                const uint64_t cand_age = st.slot_age[(size_t) cand];
                if (slot < 0 ||
                    (cand_pf && !best_is_pf) ||
                    (cand_pf == best_is_pf && cand_age < oldest)) {
                    best_is_pf = cand_pf;
                    oldest = cand_age;
                    slot = cand;
                }
            }
        }
        if (slot < 0) {
            return -1;
        }
        const int32_t evicted = st.slot_to_expert[(size_t) slot];
        if (evicted >= 0) {
            st.expert_to_slot[(size_t) evicted] = kSlotFree;
        }
        st.slot_prefetched[(size_t) slot] = 0;
        st.slot_to_expert[(size_t) slot] = kSlotPending;   // 认领，内容尚未写入
        if (mark_inflight) {
            st.inflight_slot[(size_t) expert] = slot;
        }
        if ((size_t) slot < st.promoted.size()) {
            st.promoted[(size_t) slot] = 0;                // no longer promoted
        }
        return slot;
    }

    /// 读完后登记为有效缓存条目。**调用方必须已持 st.mutex**。
    /// 返回是否真的登记（专家在读盘期间被主路径抢先装好时不登记，丢弃这份）。
    bool publish_slot_in_window(layer_state & st, int32_t expert, int32_t slot, bool is_prefetch = false) {
        // 读盘期间主路径可能已经把同一个专家装好了（它自己读的），那就丢弃这份。
        if (st.expert_to_slot[(size_t) expert] >= 0) {
            st.slot_to_expert[(size_t) slot] = kSlotFree;
            st.slot_prefetched[(size_t) slot] = 0;
            return false;
        }
        st.slot_to_expert[(size_t) slot] = expert;
        st.expert_to_slot[(size_t) expert] = slot;
        st.slot_prefetched[(size_t) slot] = is_prefetch ? 1 : 0;
        st.slot_age[(size_t) slot] = ++st.age;
        st.n_prefetch_published++;
        return true;
    }

    bool install_prefetch_into_window(int layer, int32_t expert, const std::vector<int32_t> & keep) {
        if (layer < 0 || layer >= (int) layers.size() || decode_window <= 0 || prefetch_slots <= 0) {
            return false;
        }
        auto & st = layers[(size_t) layer];
        if (!st.enabled || expert < 0 || expert >= n_expert) {
            return false;
        }

        // 只在**预读暂存区** [window_start + c, window_start + c + K) 里分配。
        // 这一块每步重填，不参与跨 token 的 LRU 淘汰 —— 所以预读**不会**把缓存的
        // 条目换出去。这是「缓存 + 预读」并集覆盖的前提：
        //   预测到的专家已在缓存区 -> 白读（跳过，见下面的检查）
        //   不在缓存区 -> 读进暂存区，本层用时不落关键路径
        // 统一模式下预读可写在整层窗口里（见 prefetch_unified 的说明）。
        int32_t slot = -1;
        {
            std::lock_guard<std::mutex> lock(st.mutex);
            slot = claim_slot_in_window(st, expert, /*cache_only=*/false, &keep, /*mark_inflight=*/true);
        }
        if (slot < 0) {
            return false;
        }

        // 锁外读盘：这一步不再阻塞主线程。
        bool ok = false;
        try {
            read_expert_directv(st, expert, slot, true);
            ok = true;
        } catch (...) {
            ok = false;
        }

        bool published = false;
        {
            std::lock_guard<std::mutex> lock(st.mutex);
            if (st.inflight_slot[(size_t) expert] == slot) {
                st.inflight_slot[(size_t) expert] = -1;
            }
            if (ok) {
                published = publish_slot_in_window(st, expert, slot, /*is_prefetch=*/true);
            } else {
                st.slot_to_expert[(size_t) slot] = kSlotFree;
                st.slot_prefetched[(size_t) slot] = 0;
            }
        }
        st.inflight_cv.notify_all();
        return published;
    }

    /// ── 缓存预热（LLAMA_MOE_PREWARM）───────────────────────────────────
    ///
    // Shared-model runtimes reattach prewarmed slots after prefill. The caller
    // holds cur_layer's mutex when cur_layer is nonnegative.
    void prewarm_windows(int cur_layer) {
        if (!prewarm_enabled || decode_window <= 0) {
            return;
        }
        const int64_t t0 = now_ns();
        struct flat { int layer; int32_t expert; int32_t slot; };

        std::vector<std::vector<std::pair<int32_t, int32_t>>> tasks(layers.size());
        size_t n_req = 0;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (il >= prewarm_table.size() || prewarm_table[il].empty()) {
                continue;
            }
            auto & st = layers[il];
            if (!st.enabled) {
                continue;
            }
            n_req += prewarm_table[il].size();
            auto claim_all = [&]() {
                for (int32_t e : prewarm_table[il]) {
                    const int32_t s = claim_slot_in_window(st, e, /*cache_only=*/true);
                    if (s >= 0) {
                        tasks[il].push_back({ e, s });
                    }
                }
            };
            if ((int) il == cur_layer) {
                claim_all();
            } else {
                std::lock_guard<std::mutex> lk(st.mutex);
                claim_all();
            }
        }

        std::vector<flat> q;
        for (size_t il = 0; il < tasks.size(); ++il) {
            for (const auto & t : tasks[il]) {
                q.push_back({ (int) il, t.first, t.second });
            }
        }
        const int n = (int) q.size();
        const int n_th = std::max(1, std::min(les_io_threads(), n));
        std::atomic<int> n_read{0};
        std::atomic<int64_t> n_bytes{0};
        auto read_at = [&](int i) {
            if (i < 0 || i >= n) {
                return;
            }
            auto & st = layers[(size_t) q[i].layer];
            try {
                read_expert_directv(st, q[i].expert, q[i].slot, true);
                n_read.fetch_add(1, std::memory_order_relaxed);
                n_bytes.fetch_add((int64_t) st.pack_bytes, std::memory_order_relaxed);
            } catch (...) {
                q[i].slot = -1;
            }
        };
        if (n > 0) {
            if (n_th == 1) {
                for (int i = 0; i < n; ++i) {
                    read_at(i);
                }
            } else {
                LesIoPool::get().run(n, n_th, read_at);
            }
        }

        size_t n_pub = 0;
        std::vector<prewarm_place> placed;
        placed.reserve((size_t) n);
        for (size_t il = 0; il < tasks.size(); ++il) {
            if (tasks[il].empty()) {
                continue;
            }
            auto & st = layers[il];
            auto pub_all = [&]() {
                for (const auto & t : tasks[il]) {
                    if (t.second >= 0 && publish_slot_in_window(st, t.first, t.second)) {
                        placed.push_back({ (int32_t) il, t.first, t.second });
                        n_pub++;
                    }
                }
            };
            if ((int) il == cur_layer) {
                pub_all();
            } else {
                std::lock_guard<std::mutex> lk(st.mutex);
                pub_all();
            }
        }
        // 记下落位：阶段切换（prefill → decode）时用它们「重新发布」映射，不必重读盘。
        prewarm_placed = std::move(placed);
        prewarm_ready = !prewarm_placed.empty();

        moe_log("prewarm: 表 %zu 专家 -> 认领 %d / 读入 %d / 发布 %zu，%.1f MiB，wall=%.1f ms "
                "(%d 线程，缓存区)",
                n_req, n, (int) n_read.load(), n_pub,
                (double) n_bytes.load() / (1024.0 * 1024.0), ms_of(now_ns() - t0), n_th);
    }

    /// 阶段切换（prefill → decode）时用预热落位记录**重新发布**映射。
    ///
    /// 数据本身还在（decode 段与 prefill 段物理分离），只是切换时映射表被清了 ——
    /// 所以这里纯整数操作、不读盘。`cur_layer` 的锁已由调用方持有（同 prewarm_windows）。
    void publish_prewarm_placed(int cur_layer) {
        for (const auto & p : prewarm_placed) {
            if (p.layer < 0 || p.layer >= (int) layers.size()) {
                continue;
            }
            auto & st = layers[(size_t) p.layer];
            if (!st.enabled) {
                continue;
            }
            if (p.expert < 0 || p.expert >= n_expert ||
                p.slot < 0 || p.slot >= (int32_t) st.slot_to_expert.size()) {
                continue;
            }
            auto do_pub = [&]() {
                // 刚清过映射（全部 kSlotFree），这里直接登记。
                // 若该 slot/专家已被占用（理论上不会），跳过以免制造冲突。
                if (st.slot_to_expert[(size_t) p.slot] == kSlotFree &&
                    st.expert_to_slot[(size_t) p.expert] < 0) {
                    st.slot_to_expert[(size_t) p.slot] = p.expert;
                    st.expert_to_slot[(size_t) p.expert] = p.slot;
                    st.slot_age[(size_t) p.slot] = ++st.age;
                }
            };
            if ((int) p.layer == cur_layer) {
                do_pub();
            } else {
                std::lock_guard<std::mutex> lk(st.mutex);
                do_pub();
            }
        }
    }

    ///
    ///
    ///
    void promote_prefill_to_window(int layer, const std::vector<int32_t> & experts,
                                   const std::vector<int32_t> & slots) {
        if (promote_budget <= 0) {
            return;
        }
        auto & st = layers[(size_t) layer];
        if (!st.enabled || !st.same_window_pack || st.ranked_experts.empty()) {
            return;
        }
        const int32_t usable = prefetch_unified ? st.window_width : st.window_width - prefetch_slots;
        if (usable <= 0) {
            return;
        }

        std::vector<char> used_now((size_t) n_expert, 0);
        for (int32_t e : experts) {
            if (e >= 0 && e < n_expert) {
                used_now[(size_t) e] = 1;
            }
        }
        auto slot_of = [&](int32_t e) {
            const int32_t slot = st.expert_to_slot[(size_t) e];
            return (slot >= 0 && slot < usable && st.slot_to_expert[(size_t) slot] == e) ? slot : -1;
        };

        int32_t budget = promote_budget;
        int32_t moved = 0;
        size_t bytes = 0;
        for (int32_t e : st.ranked_experts) {
            if (budget <= 0) {
                break;
            }
            if (e < 0 || e >= n_expert) {
                continue;
            }
            const int32_t already = slot_of(e);
            if (already >= 0) {
                st.promoted[(size_t) already] = 1;
                --budget;
                continue;
            }
            int32_t src = -1;
            for (size_t i = 0; i < experts.size(); ++i) {
                if (experts[(size_t) i] == e) {
                    src = slots[i];
                    break;
                }
            }
            if (src < 0) {
                continue;
            }
            if (!promote_src_any && src < usable) {
                continue;
            }
            int32_t dst = -1;
            for (int32_t s = 0; s < usable; ++s) {
                if (st.slot_to_expert[(size_t) s] == kSlotFree) {
                    dst = s;
                    break;
                }
            }
            if (dst < 0) {
                uint64_t oldest = UINT64_MAX;
                for (int32_t s = 0; s < usable; ++s) {
                    const int32_t resident = st.slot_to_expert[(size_t) s];
                    if (resident == kSlotPending) {
                        continue;               // prefetch worker is writing
                    }
                    if (resident >= 0 && used_now[(size_t) resident]) {
                        continue;               // needed this frame
                    }
                    if (st.slot_age[(size_t) s] < oldest) {
                        oldest = st.slot_age[(size_t) s];
                        dst = s;
                    }
                }
            }
            if (dst < 0) {
                break;                          // no evictable slot in window
            }
            const int32_t evicted = st.slot_to_expert[(size_t) dst];
            if (evicted >= 0) {
                st.expert_to_slot[(size_t) evicted] = kSlotFree;
            }
            for (size_t k = 0; k < st.pack_order.size() && k < st.dec_pack_order.size(); ++k) {
                const binding & d = st.dec_bindings[st.dec_pack_order[k]];
                const binding & s = st.bindings[st.pack_order[k]];
                const size_t ds = binding_slot_bytes(d);
                const size_t ss = binding_slot_bytes(s);
                if (ds != ss) {
                    continue;   // incompatible slot layouts (tiled vs flat)
                }
                std::memcpy((uint8_t *) d.tensor->data + (size_t) dst * ds,
                            (const uint8_t *) s.tensor->data + (size_t) src * ss, ds);
                bytes += ds;
            }
            st.slot_to_expert[(size_t) dst] = e;
            st.expert_to_slot[(size_t) e] = dst;
            st.slot_age[(size_t) dst] = ++st.age;
            st.promoted[(size_t) dst] = 1;
            ++moved;
            --budget;
        }
        if (moved > 0) {
            promote_moved.fetch_add((uint64_t) moved, std::memory_order_relaxed);
            promote_bytes.fetch_add(bytes, std::memory_order_relaxed);
        }
    }

    /// 公开入口（`llama_moe_prewarm_experts`）：把静态表读进各层 decode 窗口并登记映射。
    /// 在 prefill 之前、空闲期调用（App：mmproj 卸载后）。调用期间不得有 decode 在飞。
    void prewarm_experts() {
        if (!prewarm_enabled) {
            return;
        }
        prewarm_windows(-1);   // -1 = 不持任何层锁，全部自取
    }

    ///
    bool windows_disjoint_from_bank() const {
        struct range { uintptr_t lo, hi; };
        std::vector<range> bank;
        std::vector<range> win;
        auto add = [](std::vector<range> & v, const binding & b, int32_t slots) {
            if (!b.tensor || !b.tensor->data || b.entry->bytes_per_expert == 0 || slots <= 0) {
                return;
            }
            const uintptr_t lo = (uintptr_t) b.tensor->data;
            v.push_back({ lo, lo + (uintptr_t) binding_slot_bytes(b) * (uintptr_t) slots });
        };
        for (const auto & st : layers) {
            if (!st.enabled) {
                continue;
            }
            for (const auto & b : st.bindings) {
                add(bank, b, n_slots);
            }
            for (const auto & b : st.dec_bindings) {
                add(win, b, st.window_width);
            }
        }
        for (const auto & a : bank) {
            for (const auto & b : win) {
                if (a.lo < b.hi && b.lo < a.hi) {
                    return false;
                }
            }
        }
        return true;
    }

    /// 决定 decode 缓存的窗口宽度，并把结果打出来。
    ///
    /// 为什么 prefill 用不了窗口：实测 prefill 一层要用 105~215 个专家（`unique/l`），
    /// 而窗口只有 bank/40 个 slot，根本装不下。所以 prefill 必须保持「整块 bank + 逐层清空」，
    /// decode 才切窗口 —— 两者是天然分离的阶段，在 `process()` 里按 `n_tokens == 1` 切换。
    ///
    void resolve_decode_window() {
        // 窗口宽度以**模型侧**为唯一来源（`moe_decode_window()`）。
        const int32_t want = model.moe_decode_window();
        if (want < 1) {
            moe_log("decode-cache: off (--moe-decode-window / LLAMA_MOE_DECODE_WINDOW not set)");
            return;
        }
        if (!shared_bank) {
            moe_log("decode-cache: off (per-layer window requires shared bank)");
            return;
        }
        decode_window = want;
        // 预读暂存区大小 = 预读深度（K）。没开预读就是 0，等于退回「只有缓存区」。
        prefetch_slots = lookahead.enabled ? std::max(0, (int32_t) lookahead.depth) : 0;
        {
            // 默认统一 LRU：预读与主路径共用整个窗口 (c+K)。
            // `LLAMA_MOE_PREFETCH_UNIFIED=0` 退回分区模式（只作 A/B 用）。
            const char * u = std::getenv("LLAMA_MOE_PREFETCH_UNIFIED");
            prefetch_unified = !(u && *u && *u == '0');
            moe_log("decode-cache: %s（窗口 %d slot，K=%d）",
                    prefetch_unified ? "预读与缓存共用一个 LRU 窗口" : "预读/缓存分区",
                    (int) (decode_window + prefetch_slots), (int) prefetch_slots);
        }

        // 各层窗口起点**不再是 il*c** —— 现在每层有自己的 decode 张量
        // （base 上的 view），它的 slot 空间就是 [0, 宽度)，所以起点恒为 0。
        // 这一点让运行时更简单：层间天然不冲突。
        //
        // **宽度按层**：模型侧已按 LLAMA_MOE_LAYER_WINDOWS 建好布局（base 容量是
        // 各层宽度之和），这里必须用**同一份**数据，否则张量对不上。
        {
            const std::vector<int32_t> per_layer_c = model.moe_layer_windows();
            layer_width.assign(layers.size(), 0);
            std::string dist;
            size_t moe_index = 0;
            for (size_t il = 0; il < layers.size(); ++il) {
                auto & st = layers[il];
                if (!st.enabled) {
                    continue;
                }
                // Configured widths are indexed by routed-layer ordinal. Runtime state
                // is indexed by model layer and also contains dense layers.
                const int32_t c_il = moe_index < per_layer_c.size() ? per_layer_c[moe_index] : decode_window;
                const int32_t w = c_il + prefetch_slots;
                st.window_start = 0;
                st.window_width = w;
                layer_width[il] = w;
                // Per-layer slot state is sized by the prefill bank; a decode window wider
                // than the bank (c + K > bank) would index past it in process().
                if ((size_t) w > st.slot_to_expert.size()) {
                    st.slot_to_expert.resize((size_t) w, kSlotFree);
                    st.slot_age.resize((size_t) w, 0);
                    st.slot_prefetched.resize((size_t) w, 0);
                    st.promoted.resize((size_t) w, 0);
                }
                if (moe_index < 6) {
                    dist += format("%zu:%d ", moe_index, (int) w);
                }
                ++moe_index;
            }
            moe_log("decode-cache: 按层宽度 %s（前几个 MoE 层 %s）",
                    (getenv("LLAMA_MOE_LAYER_WINDOWS") ? "on" : "off（均匀）"), dist.c_str());
        }

        // ── 窗口覆盖多大的批宽 ──────────────────────────────────────────────
        //
        // 单 token decode 之外，投机验证（DSpark）也会送进批宽 = n_max+1 的小批次。
        // 让它们走窗口，吃的是**跨轮**的专家复用（连续解码同一段文本，路由高度重合）。
        // 上限由**容量**决定：必须保证「该批宽在最坏情况下的专家并集」装得进缓存区。
        //   最坏并集 = min(行数 × top-k, n_expert)——每行最多 top-k 个，全库只有 n_expert 个。
        //
        // 取**各层里最窄的那个**来夹：窗口可逐层不同（LLAMA_MOE_LAYER_WINDOWS），
        // 夹紧必须对最窄的层也成立，否则那一层会在 process() 里抛异常。
        {
            // Default = let the capacity clamp below pick the widest batch that is
            // provably safe (`rows * n_used <= cache_min`), so speculative-verification
            // batches (DSpark, batch width = n_max + 1) stay in the window phase instead
            // of falling back to the prefill bank and re-reading every expert. Verified
            // bit-exact vs the single-row path. With the default 80-slot cache that is 5
            // rows; with a 104-slot cache, 6. (The earlier "terminal crash" was a 5.5 GiB
            // DMA-BUF allocation, fixed by the budget clamp in llama_model::moe_decode_window.)
            const char * rows_env = std::getenv("LLAMA_MOE_WINDOW_MAX_ROWS");
            const int32_t rows_want = std::max(1, rows_env && *rows_env ? atoi(rows_env) : 31);

            int32_t cache_min = 0;
            for (size_t il = 0; il < layer_width.size() && il < layers.size(); ++il) {
                if (!layers[il].enabled || layer_width[il] <= 0) {
                    continue;
                }
                const int32_t usable = layer_width[il] -
                    (prefetch_unified ? 0 : prefetch_slots);
                if (usable > 0 && (cache_min == 0 || usable < cache_min)) {
                    cache_min = usable;
                }
            }
            if (cache_min <= 0) {
                cache_min = decode_window;
            }

            const int32_t n_used = (int32_t) model.hparams.n_expert_used;
            const char * relax_env  = std::getenv("LLAMA_MOE_WINDOW_RELAX");
            const char * unsafe_env = std::getenv("LLAMA_MOE_WINDOW_MAX_ROWS_UNSAFE");
            const bool relax_off = (relax_env  && *relax_env  == '0') ||
                                   (unsafe_env && *unsafe_env == '0');
            const bool relax_on  = (relax_env  && *relax_env  && *relax_env  != '0') ||
                                   (unsafe_env && *unsafe_env && *unsafe_env != '0');
            // For DSpark multi-token verification (e.g. tok=8), real unique experts/layer is ~30-55
            // (well below worst-case rows * n_used). Allow relaxed window_max_rows when explicitly
            // requested via LLAMA_MOE_WINDOW_MAX_ROWS with cache_min >= 48 (or via *_RELAX=1/*_UNSAFE=1).
            const bool allow_relax = relax_on ||
                                     (!relax_off && rows_env && *rows_env && cache_min >= 48 && rows_want <= 16);

            int32_t rows = std::min<int32_t>(rows_want, 31);
            const int32_t worst_union = std::min(rows * n_used, n_expert);
            if (allow_relax && cache_min >= n_used) {
                if (cache_min < worst_union) {
                    moe_log("decode-cache: relaxed window_max_rows=%d (cache_min=%d < worst-case %d; "
                            "safe while unique/layer <= %d)",
                            (int) rows, (int) cache_min, (int) worst_union, (int) cache_min);
                }
            } else {
                while (rows > 1 && cache_min < std::min(rows * n_used, n_expert)) {
                    rows--;
                }
            }
            window_max_rows = rows;

            if (rows != rows_want) {
                moe_log("decode-cache: 缓存区只有 %d 格，装不下 %d 行的最坏并集（%d），"
                        "窗口适用的批宽从 %d 夹到 %d",
                        (int) cache_min, (int) rows_want,
                        (int) std::min(rows_want * n_used, n_expert), (int) rows_want, (int) rows);
            }
            moe_log("decode-cache: 窗口覆盖批宽 1..%d%s", (int) window_max_rows,
                    window_max_rows > 1 ? "（投机验证也走窗口）" : "（只服务单 token decode）");
        }

        // 预读**保留**，并改成写进目标层自己的窗口（见 install_prefetch_into_window）。
        //
        // 为什么不关掉它：预读的字节是在上一层计算期间并发读的，只要
        // `预读字节 / 带宽 <= 单层计算时间` 就完全被隐藏 —— 那部分是白赚的。
        // 真正加在耗时上的是**关键路径**字节（卡住下一层开始的那些）。
        // 缓存的另一个作用正是把预读从「超出预算、部分暴露」压回「完全隐藏」：
        //   无缓存 depth 8: 预读 14.2 MiB/层 → 8.2ms > 6ms 预算  ❌
        //   缓存 24 + K=8 : 预读 6.6 MiB/层 → 3.8ms < 6ms 预算  ✅
        // 所以两者是互补的，不该二选一。
        if (lookahead.enabled && !lookahead.window_mode) {
            lookahead.window_mode = true;
            moe_log("decode-cache: 预读保留，改为写进目标层窗口（depth=%d）",
                    (int) lookahead.depth);
        }

        //
        {
            promote_budget = model.moe_prefill_resident();
            promote_src_any = windows_disjoint_from_bank();
            if (promote_budget > 0 && !promote_src_any) {
                moe_log("prefill-resident: off (window overlaps prefill bank)");
                promote_budget = 0;
            }
            if (promote_budget > 0) {
                const int32_t usable_min = decode_window;
                promote_budget = std::min(promote_budget, usable_min);
                double per_expert = 0.0;
                for (const auto & st : layers) {
                    if (st.enabled && !st.pack_order.empty()) {
                        for (size_t k = 0; k < st.pack_order.size(); ++k) {
                            per_expert += (double) binding_slot_bytes(st.bindings[st.pack_order[k]]);
                        }
                        break;
                    }
                }
                const double mib = (double) promote_budget * per_expert *
                                   (double) model.moe_experts_layer_count() / 1024.0 / 1024.0;
                moe_log("prefill-resident: on max %d experts/layer promoted (%.0f MiB memcpy/frame, "
                        "~%.0f ms at 50 GB/s)", (int) promote_budget, mib,
                        mib / 1024.0 / 50.0 * 1000.0);
            }
        }

        const int32_t n_moe_layers = model.moe_experts_layer_count();
        // 每层宽度可能不同（LLAMA_MOE_LAYER_WINDOWS），base 按"各层宽度之和"分配。
        size_t total = 0;
        for (size_t il = 0; il < layer_width.size(); ++il) {
            total += (size_t) std::max(0, layer_width[il]);
        }
        const int64_t bytes_per_slot_all = model.moe_experts_bytes_per_slot();
        const double dmabuf_mib = n_moe_layers > 0
            ? (double) total / (double) n_moe_layers * (double) bytes_per_slot_all / 1048576.0
            : 0.0;
        moe_log("decode-cache: on cache=%d + prefetch=%d slots/layer × %d 层 = %zu slots "
                "(%.0f MiB DMA-BUF，与 %d-slot 的 prefill 共享 bank 同处一块 base)",
                (int) decode_window, (int) prefetch_slots, (int) n_moe_layers, total,
                dmabuf_mib, (int) n_slots);
    }

    // Cross-layer prefill page warming workers.
    void pf_init() {
        pf_state_n = (int) layers.size();
        pf_state = std::make_unique<std::atomic<int>[]>(pf_state_n);
        pf_remain = std::make_unique<std::atomic<int>[]>(pf_state_n);
        for (int i = 0; i < pf_state_n; ++i) {
            pf_state[i].store(0, std::memory_order_relaxed);
            pf_remain[i].store(0, std::memory_order_relaxed);
        }
        pf_k = (n_expert > 0 && n_slots > 0) ? (int) (n_slots / n_expert) : 1;
        if (pf_k < 1) {
            pf_k = 1;
        }
        // View width follows the bank layout (split into n_expert sub-segments when pf_k >= 2).
        pf_view_width = (pf_k >= 2) ? n_expert : n_slots;
        if (pf_k < 2) {
            pf_enabled = false;
            if (n_slots > 0) {
                moe_log("prefill-ahead: off (bank=%d < 2 x experts=%d; need --moe-slot-bank >= %d)",
                        (int) n_slots, (int) n_expert, (int) (2 * n_expert));
            }
            return;
        }
        const char * d = std::getenv("LLAMA_MOE_PREFILL_AHEAD");
        // Off by default: full-layer reads cost ~2.4x more I/O than needed.
        const bool want_pf = d && (*d == '1' || *d == '2');
        if (!want_pf) {
            pf_enabled = false;
            return;
        }
        if (last_moe_layer < 1) {
            pf_enabled = false;
            return;
        }
        pf_enabled = true;
        // AHEAD=2 enables the layout path without starting workers.
        if (*d == '2') {
            moe_log("prefill-ahead: layout-only (no worker) k=%d view=%d",
                    pf_k, pf_view_width);
            return;
        }
        // 8 workers keep enough NVMe requests in flight.
        pf_n_workers = 8;
        for (int i = 0; i < pf_n_workers; ++i) {
            pf_workers.emplace_back([this]() { pf_worker(); });
        }
        moe_log("prefill-ahead: on k=%d bank=%d experts=%d workers=%d (warm page cache %d layer(s) ahead)",
                pf_k, (int) n_slots, (int) n_expert, pf_n_workers, pf_k - 1);
    }

    void pf_stop() {
        if (!pf_enabled && pf_workers.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(pf_mtx);
            pf_quit = true;
            pf_queue.clear();
        }
        pf_go.notify_all();
        for (auto & t : pf_workers) {
            if (t.joinable()) {
                t.join();
            }
        }
        pf_workers.clear();
        pf_enabled = false;
    }

    /// Worker thread: pread one expert into thread-local scratch to warm the page cache.
    ///
    /// Only touches page cache, never slot buffers or GPU-visible memory.
    void pf_worker() {
        std::vector<uint8_t> buf;
        for (;;) {
            pf_req r;
            {
                std::unique_lock<std::mutex> lk(pf_mtx);
                pf_go.wait(lk, [this]() { return pf_quit || !pf_queue.empty(); });
                if (pf_queue.empty()) {
                    if (pf_quit) {
                        return;
                    }
                    continue;
                }
                r = pf_queue.front();
                pf_queue.pop_front();
            }
            if (r.len == 0 || r.fd < 0) {
                continue;
            }
            if (buf.size() < r.len) {
                buf.resize(r.len);
            }
            size_t done = 0;
            while (done < r.len) {
                const ssize_t got = ::pread(r.fd, buf.data() + done, r.len - done,
                                            (off_t) (r.off + done));
                if (got <= 0) {
                    break;
                }
                done += (size_t) got;
            }
            pf_warmed_bytes.fetch_add(done, std::memory_order_relaxed);
            if (r.layer >= 0 && r.layer < pf_state_n) {
                // Last expert of the layer done: mark the layer ready.
                if (pf_remain[r.layer].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    pf_state[r.layer].store(2, std::memory_order_release);
                    pf_armed_layers.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    }

    /// Queue all experts of layers [from, to) for page-cache warming.
    void pf_arm(int from, int to) {
        if (!pf_enabled || pf_workers.empty()) {
            return;
        }
        if (from < 0) from = 0;
        if (to > last_moe_layer + 1) to = last_moe_layer + 1;
        if (from >= to) {
            return;
        }
        std::vector<pf_req> batch;
        for (int l = from; l < to; ++l) {
            auto & st = layers[(size_t) l];
            if (!st.enabled || !st.pack_ok || st.pack_order.empty()) {
                continue;
            }
            int expect = 0;
            if (!pf_state[l].compare_exchange_strong(expect, 1)) {
                continue;   // already warmed or taken over
            }
            const int n = (int) st.pack_order.size();
            if (n <= 0 || n > 8) {
                pf_state[l].store(0, std::memory_order_release);
                continue;
            }
            size_t nbytes = 0;
            for (int i = 0; i < n; ++i) {
                nbytes += st.bindings[st.pack_order[(size_t) i]].entry->bytes_per_expert;
            }
            if (nbytes == 0) {
                pf_state[l].store(0, std::memory_order_release);
                continue;
            }
            const int fd = fd_for(st.pack_path);
            pf_remain[l].store((int) n_expert, std::memory_order_relaxed);
            for (int32_t e = 0; e < n_expert; ++e) {
                batch.push_back({ fd, st.pack_base + (size_t) e * st.pack_stride, nbytes, l });
            }
        }
        if (batch.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(pf_mtx);
            if (pf_quit) {
                return;
            }
            for (auto & r : batch) {
                pf_queue.push_back(r);
            }
        }
        pf_go.notify_all();
    }

    /// Non-blocking: the main path reads normally if warming is incomplete.
    void pf_wait_ready(int layer) {
        GGML_UNUSED(layer);
    }

    ~impl() {
        pf_stop();
        if (cur.n_layers > 0) {
            flush_ubatch(cur.n_tokens <= 1 ? "decode" : "prefill",
                cur.n_tokens <= 1 ? n_decode_step : n_prefill_ubatch);
        }
        lookahead.report();
        if (miss_pos_steps > 0) {
            std::string s;
            for (int i = 0; i < 16; ++i) {
                if (miss_pos[i] == 0 && i >= 8) break;
                s += format("%d:%.2f ", i, (double) miss_pos[i] / (double) miss_pos_steps);
            }
            moe_log("miss position (score order, avg over %llu steps): %s",
                    (unsigned long long) miss_pos_steps, s.c_str());
        }
        if (miss_per_layer_steps > 0 && decode_window > 0) {
            // 逐层 miss 分布：判断「每层都有几个」还是「少数层很多」。
            std::string s;
            for (size_t il = 0; il < miss_per_layer.size(); ++il) {
                if (miss_per_layer[il] == 0) continue;
                s += format("%zu:%.2f ", il, (double) miss_per_layer[il] / (double) miss_per_layer_steps);
            }
            moe_log("miss/layer (avg over %llu steps): %s",
                    (unsigned long long) miss_per_layer_steps, s.c_str());
        }
        if (std::getenv("LLAMA_MOE_LAYER_PROFILE")) {
            std::vector<std::pair<uint64_t, int>> v;
            for (size_t il = 0; il < prefill_bytes_per_layer.size(); ++il) {
                if (prefill_bytes_per_layer[il] > 0) {
                    v.emplace_back(prefill_bytes_per_layer[il], (int) il);
                }
            }
            std::sort(v.rbegin(), v.rend());
            std::string s;
            for (const auto & p : v) {
                s += format("%d:%.0f ", p.second, (double) p.first / 1024.0 / 1024.0);
            }
            moe_log("prefill bytes/layer (MiB, desc): %s", s.c_str());
        }
        lookahead.stop();
        log_io("final");
        report_merge();
        if (pf_unique > 0) {
            const uint64_t slot_pf = pf_unique - pf_disk - pf_win;
            moe_log("prefill-from-decode-window: unique=%llu disk=%llu wincopy=%llu (%.1f%%) slotprefetch=%llu (%.1f%%)",
                    (unsigned long long) pf_unique,
                    (unsigned long long) pf_disk,
                    (unsigned long long) pf_win,
                    100.0 * (double) pf_win / (double) pf_unique,
                    (unsigned long long) slot_pf,
                    100.0 * (double) slot_pf / (double) pf_unique);
        }
        if (sweep_fp) {
            fclose(sweep_fp);
            sweep_fp = nullptr;
        }
        if (tiled_fd >= 0) {
#ifdef _WIN32
            _close(tiled_fd);
#else
            close(tiled_fd);
#endif
            tiled_fd = -1;
        }
        if (tiled_fd_direct >= 0) {
#if !defined(_WIN32)
            close(tiled_fd_direct);
#endif
            tiled_fd_direct = -1;
        }
        for (const auto & item : fds) {
#ifdef _WIN32
            _close(item.second);
#else
            close(item.second);
#endif
        }
        for (const auto & item : direct_fds) {
#if !defined(_WIN32)
            if (item.second >= 0) {
                close(item.second);
            }
#endif
        }
    }

    /// Actual slots per layer view (n_expert when the bank is split into sub-segments).
    int prefill_split_point(int n_used) const {
        if (decode_window > 0 || matmul_split > 0 || n_expert <= 0) {
            return 0;
        }
        static const bool on = [] {
            const char * e = std::getenv("LLAMA_MOE_PREFILL_SPLIT");
            // Off by default: concurrent GPU compute and CPU slot writes race.
            return e && std::strcmp(e, "1") == 0;
        }();
        if (!on) {
            return 0;
        }
        if (n_used < 4 || (n_used % 2) != 0) {
            return 0;
        }
        return n_used / 2;
    }

    int32_t view_width() const {
        return (n_expert > 0 && n_slots >= 2 * n_expert) ? n_expert : n_slots;
    }

    void bind(layer_state & state, ggml_tensor * tensor, int32_t expect_slots,
              std::vector<binding> * out = nullptr) {
        if (!tensor) {
            return;
        }
        const auto * entry = model.moe_experts_entry(ggml_get_name(tensor));
        if (!entry) {
            throw std::runtime_error(format("missing experts entry for tensor '%s'", ggml_get_name(tensor)));
        }
        // expect_slots <= 0: use the tensor ne[2] as the slot count.
        const int32_t slots = expect_slots > 0 ? expect_slots : (int32_t) tensor->ne[2];
        if (tensor->ne[2] != slots ||
            ggml_nbytes(tensor) != entry->bytes_per_expert * (size_t) slots) {
            throw std::runtime_error(format("invalid virtual slot tensor '%s'", ggml_get_name(tensor)));
        }
        repack_slot_fn_t repack_fn = nullptr;
        repack_to_buf_fn_t repack_buf_fn = nullptr;
        size_t tiled_bytes = 0;
        if (tensor->buffer) {
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(tensor->buffer);
            ggml_backend_dev_t dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                repack_fn = (repack_slot_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_buft_repack_slot");
                repack_buf_fn = (repack_to_buf_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_buft_repack_to_buf");
                auto sz_fn = (tiled_slice_size_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_buft_tiled_slice_size");
                if (sz_fn) {
                    tiled_bytes = sz_fn(tensor);
                }
            }
        }
        (out ? *out : state.bindings).push_back({ tensor, entry, repack_fn, repack_buf_fn, tiled_bytes });
    }

    using pack_out = layer_state;

    static void finalize_pack(std::vector<binding> & bindings, std::vector<size_t> & order,
                              bool & ok, size_t & base, size_t & stride, std::string & path) {
        ok = false;
        if (bindings.empty()) {
            return;
        }
        const std::string & p = bindings[0].entry->path;
        const size_t st = bindings[0].entry->expert_stride;
        if (st == 0) {
            return;
        }
        size_t min_off = (size_t) -1;
        size_t max_end = 0;
        for (const auto & b : bindings) {
            if (b.entry->path != p || b.entry->expert_stride != st) {
                return;
            }
            min_off = std::min(min_off, b.entry->offset);
            max_end = std::max(max_end, b.entry->offset + b.entry->bytes_per_expert);
        }
        if (min_off == (size_t) -1 || max_end <= min_off || (max_end - min_off) > st) {
            return;
        }
        for (const auto & b : bindings) {
            if (b.entry->offset < min_off) {
                return;
            }
            if ((b.entry->offset - min_off) + b.entry->bytes_per_expert > st) {
                return;
            }
        }
        ok = true;
        base = min_off;
        stride = st;
        path = p;

        order.resize(bindings.size());
        for (size_t i = 0; i < bindings.size(); ++i) {
            order[i] = i;
        }
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return bindings[a].entry->offset < bindings[b].entry->offset;
        });
    }

    static void finalize_pack(layer_state & state) {
        finalize_pack(state.bindings, state.pack_order, state.pack_ok,
                      state.pack_base, state.pack_stride, state.pack_path);
        state.pack_bytes = state.pack_stride;
    }

    /// LLAMA_MOE_F_NOCACHE：experts 读是否绕过 page cache。
    ///   未设 / "0" → 全程不绕（默认）
    ///   "auto"     → 按阶段（prefill 绕、decode 不绕）
    ///   "1"        → 全程绕过
    static int nocache_mode() {
        static const int m = [] {
            const char * e = std::getenv("LLAMA_MOE_F_NOCACHE");
            // auto: bypass page cache in prefill, use it in decode.
            if (!e || !*e) {
                return -1;   // auto
            }
            if (std::strcmp(e, "0") == 0) {
                return 0;
            }
            return std::strcmp(e, "auto") == 0 ? -1 : 1;
        }();
        return m;
    }

    bool experts_nocache_desired() const {
        const int m = nocache_mode();
        return m < 0 ? want_nocache.load(std::memory_order_relaxed) : m != 0;
    }

    /// 把已打开的 experts fd 的 F_NOCACHE 拨到 `on`。只改缓存行为，不动数据。
    void apply_experts_nocache(bool on) {
#ifdef F_NOCACHE
#ifndef _WIN32
        std::lock_guard<std::mutex> lock(fd_mutex);
        for (const auto & kv : fds) {
            if (fcntl(kv.second, F_NOCACHE, on ? 1 : 0) != 0) {
                moe_log("F_NOCACHE 切换失败: %s", std::strerror(errno));
            }
        }
#endif
#else
        // 平台没有 F_NOCACHE，拨开关无意义，但仍要走完下面的日志逻辑。
        (void) on;
#endif
        // 只在每个方向各打一次，避免长会话刷屏。
        static bool logged[2] = { false, false };
        if (!logged[on ? 0 : 1]) {
            logged[on ? 0 : 1] = true;
            moe_log("experts 读%s page cache（%s 阶段）", on ? "绕过" : "经过",
                    on ? "prefill" : "decode");
        }
    }

    int fd_for(const std::string & path) {
        std::lock_guard<std::mutex> lock(fd_mutex);
        const auto found = fds.find(path);
        if (found != fds.end()) {
            return found->second;
        }
#ifdef _WIN32
        const int fd = _open(path.c_str(), _O_RDONLY | _O_BINARY);
#else
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
#ifdef F_NOCACHE
        if (experts_nocache_desired() && fcntl(fd, F_NOCACHE, 1) != 0) {
            moe_log("F_NOCACHE 设置失败: %s", std::strerror(errno));
        }
#endif
#endif
        if (fd < 0) {
            throw std::runtime_error(format("failed to open MoE experts file '%s': %s", path.c_str(), std::strerror(errno)));
        }
        fds.emplace(path, fd);
        return fd;
    }

    int fd_direct_for(const std::string & path) {
#if defined(__linux__) || defined(__ANDROID__)
        static const bool use_direct = [] {
            const char * s = std::getenv("LLAMA_MOE_DIRECT_IO");
            return !(s && *s == '0');
        }();
        if (!use_direct) {
            return -1;
        }
        std::lock_guard<std::mutex> lock(fd_mutex);
        const auto found = direct_fds.find(path);
        if (found != direct_fds.end()) {
            return found->second;
        }
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        direct_fds.emplace(path, fd);
        if (fd >= 0) {
            moe_log("experts O_DIRECT enabled for %s", path.c_str());
        }
        return fd;
#else
        (void) path;
        return -1;
#endif
    }

    // read one contiguous file span into several disjoint buffers, adjusting the iovecs on partial reads
    void readv_span(int fd, size_t offset, struct iovec * iov, int niov) {
        {
            size_t n = 0;
            for (int i = 0; i < niov; ++i) {
                n += iov[i].iov_len;
            }
            // 唯一能给出「完整 I/O」的埋点：主路径和预读 worker 都走这里。
            // 只看 decode 行里的 bytes= 会漏掉预读读的字节（实测那是大头）。
            io_bytes_all.fetch_add(n, std::memory_order_relaxed);
            io_calls_all.fetch_add(1, std::memory_order_relaxed);
        }
        size_t total = 0;
        for (int i = 0; i < niov; ++i) {
            total += iov[i].iov_len;
        }
        size_t done = 0;
        while (done < total) {
            struct iovec cur[8];
            int cn = 0;
            size_t skip = done;
            for (int i = 0; i < niov; ++i) {
                if (skip >= iov[i].iov_len) {
                    skip -= iov[i].iov_len;
                    continue;
                }
                cur[cn].iov_base = (uint8_t *) iov[i].iov_base + skip;
                cur[cn].iov_len  = iov[i].iov_len - skip;
                skip = 0;
                cn++;
            }
#ifdef _WIN32
            std::lock_guard<std::mutex> lock(io_mutex);
            if (_lseeki64(fd, (int64_t) (offset + done), SEEK_SET) < 0) {
                throw std::runtime_error("failed to seek MoE experts");
            }
            const ssize_t result = _read(fd, cur[0].iov_base, (unsigned int) cur[0].iov_len);
#else
            const ssize_t result = preadv(fd, cur, cn, (off_t) (offset + done));
#endif
            if (result < 0 && errno == EINTR) {
                continue;
            }
            if (result <= 0) {
                throw std::runtime_error(format(
                    "failed to read MoE experts at offset %zu", offset + done));
            }
            done += (size_t) result;
        }
    }

    // Reads the packed gate|up|down span (one contiguous run in the experts) with a single preadv,
    // writing each family straight into its own slot. One syscall, one write per byte: no staging
    // buffer and no second copy into the device buffer.
    int64_t read_expert_directv(const layer_state & state, int32_t expert, int32_t slot,
                                bool window_mode = false, les_io_pool * repack_pool = nullptr) {
        // 诊断：LLAMA_MOE_SKIP_READ=1 时走完所有记账但不真读盘。
        //
        // 目的是把「CPU 段 + 每层往返」的成本和「真读盘」的成本分开：
        //   step(真实) - step(空读) = I/O 落在关键路径上的部分
        //   step(空读) - 常驻基线     = 结构开销（40 次 GPU/CPU 往返 + 调度）
        // 输出会是错的（专家内容是垃圾），只用来看时间。
        // 诊断三态，用来把「读」与「写进 GPU 缓冲区」分开：
        //   0（默认）正常：preadv 直接写进 slot 张量（GPU 可见）
        //   1 dummy   ：preadv 读进一块 scratch —— 同样的 I/O，但不碰 GPU 缓冲区
        //   2 skip    ：完全不读
        // 判定：若 0 >> 1 ≈ 2 → 成本在「写 GPU 缓冲区」（缓存行失效）；
        //       若 0 ≈ 1 >> 2 → 单纯是 I/O 本身。
        static const int mode = [] {
            const char * d = std::getenv("LLAMA_MOE_DUMMY_READ");
            if (d && *d && *d != '0') return 1;
            const char * s = std::getenv("LLAMA_MOE_SKIP_READ");
            if (s && *s && *s != '0') return 2;
            return 0;
        }();

        // decode 阶段读进**本层自己的窗口张量**（base 上的 view），prefill 读进共享那段。
        // 两套的张量、文件偏移、步长都不同，所以整组一起切。
        const std::vector<binding> & bindings = window_mode ? state.dec_bindings   : state.bindings;
        const std::vector<size_t>  & order    = window_mode ? state.dec_pack_order : state.pack_order;
        const std::string          & path     = window_mode ? state.dec_pack_path : state.pack_path;
        const size_t base   = window_mode ? state.dec_pack_base   : state.pack_base;
        const size_t stride = window_mode ? state.dec_pack_stride : state.pack_stride;

        struct iovec iov[8];
        const int n = (int) order.size();
        if (n <= 0 || n > 8) {
            throw std::runtime_error("invalid MoE packed family count for preadv");
        }
        size_t nbytes = 0;
        size_t max_exp = 0;
        bool use_repack = false;
        size_t total_raw = 0;
        for (int i = 0; i < n; ++i) {
            const binding & b = bindings[order[(size_t) i]];
            max_exp = std::max(max_exp, b.entry->bytes_per_expert);
            total_raw += b.entry->bytes_per_expert;
            if (b.repack_slot) {
                use_repack = true;
            }
        }
        static thread_local les_aligned_buf tls_direct_buf;
        uint8_t * repack_base = nullptr;
        size_t    direct_lead = 0;
        size_t    direct_len  = 0;
        size_t    direct_off  = 0;
        const size_t offset = base + (size_t) expert * stride;
        const int fd_dir = (use_repack && mode == 0) ? fd_direct_for(path) : -1;
        if (mode == 1) {
            // dummy：读进一块常驻 scratch（不碰 GPU 缓冲区）。同样是真读盘，
            // 所以 I/O 量与正常模式一致，差别只有「数据落到哪里」。
            static std::vector<uint8_t> scratch;
            if (scratch.size() < max_exp) {
                scratch.resize(max_exp);
            }
            for (int i = 0; i < n; ++i) {
                const binding & b = bindings[order[(size_t) i]];
                iov[i].iov_base = scratch.data();
                iov[i].iov_len  = b.entry->bytes_per_expert;
                nbytes += b.entry->bytes_per_expert;
            }
        } else if (use_repack) {
            if (fd_dir >= 0) {
                direct_off  = offset & ~4095ull;
                direct_lead = offset - direct_off;
                direct_len  = (direct_lead + total_raw + 4095ull) & ~4095ull;
                repack_base = tls_direct_buf.ensure(direct_len);
            } else {
                repack_base = tls_direct_buf.ensure(total_raw);
            }
            size_t off = direct_lead;
            for (int i = 0; i < n; ++i) {
                const binding & b = bindings[order[(size_t) i]];
                iov[i].iov_base = repack_base + off;
                iov[i].iov_len  = b.entry->bytes_per_expert;
                off    += b.entry->bytes_per_expert;
                nbytes += b.entry->bytes_per_expert;
            }
        } else {
            for (int i = 0; i < n; ++i) {
                const binding & b = bindings[order[(size_t) i]];
                iov[i].iov_base = (uint8_t *) b.tensor->data + (size_t) slot * b.entry->bytes_per_expert;
                iov[i].iov_len  = b.entry->bytes_per_expert;
                nbytes += b.entry->bytes_per_expert;
            }
        }
        const int fd = fd_dir >= 0 ? fd_dir : fd_for(path);

        if (mode == 2) {
            // 记账照做（让上层以为读成功了），但不落盘 —— 用于隔离 I/O 与结构开销。
            stats.n_miss.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }

        // LLAMA_MOE_READ_DELAY_US：给每次读加固定延迟。
        // 用来判断「读时间是否 1:1 落在关键路径上」—— 若总时间按 delay × 读次数
        // 等量增长，说明读在关键路径上是线性的；若增长更多，说明有放大效应。
        static const int delay_us = [] {
            const char * d = std::getenv("LLAMA_MOE_READ_DELAY_US");
            return d ? std::atoi(d) : 0;
        }();
        if (delay_us > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
        }

        const int64_t t0 = now_ns();
        if (mode == 0 && tiled_sidecar_ok && state.tiled_ok) {
            const uint64_t t_off    = state.tiled_base + (uint64_t) expert * state.tiled_stride;
            const size_t   t_stride = (size_t) state.tiled_stride;
            const int      t_fd     = (tiled_fd_direct >= 0) ? tiled_fd_direct : tiled_fd;
            if (tiled_direct_rpcmem && tiled_fd_direct >= 0) {
                // Zero-copy O_DIRECT preadv directly into HTP0 RPCMEM!
                struct iovec tiov[4];
                size_t t_total = 0;
                for (int i = 0; i < n; ++i) {
                    const binding & b = bindings[order[(size_t) i]];
                    tiov[i].iov_base = (uint8_t *) b.tensor->data + (size_t) slot * b.tiled_slice_bytes;
                    tiov[i].iov_len  = b.tiled_slice_bytes;
                    t_total += b.tiled_slice_bytes;
                }
                readv_span(tiled_fd_direct, (size_t) t_off, tiov, n);
                const int64_t t2 = now_ns();
                stats.io_read_ns.fetch_add(t2 - t0, std::memory_order_relaxed);
                stats.pread_ns.fetch_add(t2 - t0, std::memory_order_relaxed);
                stats.n_bytes.fetch_add(t_total, std::memory_order_relaxed);
                stats.n_miss.fetch_add(1, std::memory_order_relaxed);
                return t2 - t0;
            } else {
                // O_DIRECT pread into aligned TLS staging + fast memcpy into HTP0 RPCMEM (zero repack!)
                uint8_t * sbuf = tls_direct_buf.ensure(t_stride);
                io_bytes_all.fetch_add(t_stride, std::memory_order_relaxed);
                io_calls_all.fetch_add(1, std::memory_order_relaxed);
                size_t done = 0;
                while (done < t_stride) {
                    const ssize_t r = pread(t_fd, sbuf + done, t_stride - done, (off_t) (t_off + done));
                    if (r < 0 && errno == EINTR) continue;
                    if (r <= 0) {
                        throw std::runtime_error(format(
                            "failed to read tiled sidecar at offset %llu (%s)",
                            (unsigned long long) (t_off + done), std::strerror(errno)));
                    }
                    done += (size_t) r;
                }
                const int64_t t1 = now_ns();
                stats.io_read_ns.fetch_add(t1 - t0, std::memory_order_relaxed);
                size_t cur_off = 0;
                for (int i = 0; i < n; ++i) {
                    const binding & b = bindings[order[(size_t) i]];
                    memcpy((uint8_t *) b.tensor->data + (size_t) slot * b.tiled_slice_bytes,
                           sbuf + cur_off, b.tiled_slice_bytes);
                    cur_off += b.tiled_slice_bytes;
                }
                const int64_t t2 = now_ns();
                stats.io_repack_ns.fetch_add(t2 - t1, std::memory_order_relaxed);
                stats.pread_ns.fetch_add(t2 - t0, std::memory_order_relaxed);
                stats.n_bytes.fetch_add(t_stride, std::memory_order_relaxed);
                stats.n_miss.fetch_add(1, std::memory_order_relaxed);
                return t2 - t0;
            }
        }
        if (fd_dir >= 0) {
            io_bytes_all.fetch_add(total_raw, std::memory_order_relaxed);
            io_calls_all.fetch_add(1, std::memory_order_relaxed);
            const size_t need = direct_lead + total_raw;
            size_t done = 0;
            while (done < need) {
                const ssize_t r = pread(fd_dir, repack_base + done, direct_len - done, (off_t) (direct_off + done));
                if (r < 0 && errno == EINTR) {
                    continue;
                }
                if (r <= 0) {
                    throw std::runtime_error(format(
                        "failed to O_DIRECT read MoE experts at offset %zu (%s)", direct_off + done, std::strerror(errno)));
                }
                done += (size_t) r;
            }
        } else {
            readv_span(fd, offset, iov, n);
        }
        const int64_t t1 = now_ns();
        stats.io_read_ns.fetch_add(t1 - t0, std::memory_order_relaxed);
        if (use_repack && mode == 0) {
            auto do_repack = [&](int i) {
                const binding & b = bindings[order[(size_t) i]];
                if (!b.repack_slot || !b.repack_slot(b.tensor, slot, iov[i].iov_base, iov[i].iov_len)) {
                    memcpy((uint8_t *) b.tensor->data + (size_t) slot * b.entry->bytes_per_expert,
                           iov[i].iov_base, iov[i].iov_len);
                }
            };
            if (repack_pool && n > 1) {
                std::atomic<int> f_next{0};
                repack_pool->run(std::min(les_io_threads(), n), [&]() {
                    for (;;) {
                        const int i = f_next.fetch_add(1, std::memory_order_relaxed);
                        if (i >= n) {
                            break;
                        }
                        do_repack(i);
                    }
                });
            } else {
                for (int i = 0; i < n; ++i) {
                    do_repack(i);
                }
            }
        }
        const int64_t t2 = now_ns();
        stats.io_repack_ns.fetch_add(t2 - t1, std::memory_order_relaxed);
        const int64_t dt = t2 - t0;
        stats.pread_ns.fetch_add(dt, std::memory_order_relaxed);
        stats.n_bytes.fetch_add(nbytes, std::memory_order_relaxed);
        stats.n_miss.fetch_add(1, std::memory_order_relaxed);
        return dt;
    }

    static const uint8_t * host_data(const ggml_tensor * tensor) {
        if (!tensor || !tensor->data || (tensor->buffer && !ggml_backend_buffer_is_host(tensor->buffer))) {
            return nullptr;
        }
        return (const uint8_t *) tensor->data;
    }

    static uint8_t * host_data(ggml_tensor * tensor) {
        return const_cast<uint8_t *>(host_data((const ggml_tensor *) tensor));
    }

    void read_i32_ids(const ggml_tensor * tensor, std::vector<int32_t> & ids) const {
        const int64_t n_ids = tensor->ne[0];
        const int64_t n_tokens = tensor->ne[1];
        const size_t row_bytes = (size_t) n_ids * sizeof(int32_t);
        ids.resize((size_t) (n_ids * n_tokens));
        if (const uint8_t * src = host_data(tensor)) {
            for (int64_t token = 0; token < n_tokens; ++token) {
                memcpy(ids.data() + token * n_ids, src + (size_t) token * tensor->nb[1], row_bytes);
            }
            return;
        }
        for (int64_t token = 0; token < n_tokens; ++token) {
            ggml_backend_tensor_get(
                tensor,
                ids.data() + token * n_ids,
                (size_t) token * tensor->nb[1],
                row_bytes);
        }
    }

    void write_i32_ids(ggml_tensor * tensor, const std::vector<int32_t> & ids) const {
        const int64_t n_ids = tensor->ne[0];
        const int64_t n_tokens = tensor->ne[1];
        const size_t row_bytes = (size_t) n_ids * sizeof(int32_t);
        if (ids.size() != (size_t) (n_ids * n_tokens)) {
            throw std::runtime_error("MoE slot id count does not match tensor shape");
        }
        if (uint8_t * dst = host_data(tensor)) {
            for (int64_t token = 0; token < n_tokens; ++token) {
                memcpy(dst + (size_t) token * tensor->nb[1], ids.data() + token * n_ids, row_bytes);
            }
            return;
        }
        for (int64_t token = 0; token < n_tokens; ++token) {
            ggml_backend_tensor_set(
                tensor,
                ids.data() + token * n_ids,
                (size_t) token * tensor->nb[1],
                row_bytes);
        }
    }

    /// LES2 filter: restrict the true-router top-k `topk[0..k)` to
    /// A = T ∩ P ∩ R (P = previous-layer prediction, R = resident at layer
    /// entry), padding from T up to `floor` (default 2) distinct experts.
    /// Remaining slots are filled with duplicates of the first chosen expert;
    /// the graph zeroes their weights before normalisation.
    void filter_decode_experts(int layer, const int32_t * topk, int k, int32_t * out) {
        if (k <= 0) {
            return;
        }
        if (layer < 0 || (size_t) layer >= layers.size() || !layers[(size_t) layer].enabled) {
            for (int i = 0; i < k; ++i) out[i] = topk[i];
            return;
        }
        if ((int) filter_pred_flag.size() < n_expert) {
            filter_pred_flag.assign((size_t) n_expert, 0);
            filter_chosen.assign((size_t) n_expert, 0);
        }
        std::fill(filter_pred_flag.begin(), filter_pred_flag.end(), (uint8_t) 0);
        std::fill(filter_chosen.begin(), filter_chosen.end(), (uint8_t) 0);

        int n_pred = 0;
        {
            std::lock_guard<std::mutex> lk(pred_mtx);
            for (int32_t e : predicted[(size_t) layer]) {
                if (e >= 0 && e < n_expert && !filter_pred_flag[(size_t) e]) {
                    filter_pred_flag[(size_t) e] = 1;
                    ++n_pred;
                }
            }
        }

        // A = T ∩ P ∩ R (default). LLAMA_LES2_FILTER_REQUIRE_PRED=0 relaxes
        // this to T ∩ R: a true-router expert already resident in the layer
        // window is free and correct even when the lookahead did not predict it.
        static const bool require_pred = []() {
            const char * s = std::getenv("LLAMA_LES2_FILTER_REQUIRE_PRED");
            return !(s && *s && *s == '0');
        }();

        auto & st = layers[(size_t) layer];
        int used = 0;
        {
            std::lock_guard<std::mutex> lk(st.mutex);
            for (int i = 0; i < k; ++i) {
                const int32_t e = topk[i];
                if (e >= 0 && e < n_expert &&
                    (!require_pred || filter_pred_flag[(size_t) e]) &&
                    st.expert_to_slot[(size_t) e] >= 0) {
                    out[used++] = e;
                    filter_chosen[(size_t) e] = 1;
                }
            }
        }
        const int hit_resident = used;

        static const int floor_env = []() {
            const char * s = std::getenv("LLAMA_LES2_FILTER_MIN");
            const int v = s ? std::atoi(s) : 0;
            return v > 0 ? v : 2;
        }();
        const int floor_n = std::min(std::max(1, floor_env), k);
        int fb = 0;
        if (used < floor_n) {
            for (int i = 0; i < k && used < floor_n; ++i) {
                const int32_t e = topk[i];
                if (e >= 0 && e < n_expert && !filter_chosen[(size_t) e]) {
                    out[used++] = e;
                    filter_chosen[(size_t) e] = 1;
                    ++fb;
                }
            }
        }
        int distinct = 0;
        for (int e = 0; e < n_expert; ++e) {
            if (filter_chosen[(size_t) e]) ++distinct;
        }
        const int fill = used > 0 ? out[0] : (topk[0] >= 0 ? topk[0] : 0);
        while (used < k) {
            out[used++] = fill;
        }
        cur.filter_calls++;
        cur.filter_pred_sum += n_pred;
        cur.filter_hit_sum += hit_resident;
        cur.filter_fb_sum += fb;
        cur.filter_used_sum += distinct;
        cur.filter_k_sum += k;
    }

    // Hand layer `target`'s predicted experts to the lookahead machinery (decode only).
    // Called from the layer-(target-1) CPU op: process() for a MoE layer, or the
    // prediction-only op of a leading dense layer (map_custom_lookahead_only).
    void arm_lookahead(int32_t target, const std::vector<int32_t> & pred_in) {
        if (target < 0 || (size_t) target >= layers.size()) {
            return;
        }
        // Truncate the prediction to this layer's decode top-k (LES 2.0 per-layer
        // decode budget), so prefetch does not read experts the pruned router can
        // never select.
        std::vector<int32_t> pred = pred_in;
        if ((uint32_t) target < model.hparams.n_layer) {
            const int32_t k = llama_moe_decode_k(model.hparams, target,
                                                  (int32_t) model.hparams.n_expert_used);
            if (k > 0 && (int) pred.size() > k) {
                pred.resize((size_t) k);
            }
        }
        // 「缓存 + 预测」的结合点（零 I/O）：把预测留给**目标层**，
        // 它下一步淘汰时可以避开这些条目。不是预读 —— 不读任何字节。
        {
            std::lock_guard<std::mutex> lk(pred_mtx);
            predicted[(size_t) target] = pred;
        }
        // arm 前先去掉**目标层缓存里已有**的预测专家。
        //
        // 它们本来就不需要读（worker 也会查表跳过），但会让 arm 的批次看起来更大、
        // worker 跑得更久 —— 而 arm 在 worker 忙时是**直接丢弃**的（pfskip）。
        // 实测每 token 约 9 次 arm 因此被丢（40 次里的 22%），等于白扔预测。
        // 先过滤就只把「真需要读的」交给 worker，批次更小、完成更快、丢得更少。
        std::vector<int32_t> need_read;
        need_read.reserve(pred.size());
        {
            auto & tgt = layers[(size_t) target];
            std::lock_guard<std::mutex> lk(tgt.mutex);
            for (int32_t e : pred) {
                if (e >= 0 && e < n_expert &&
                    tgt.expert_to_slot[(size_t) e] < 0 &&
                    tgt.inflight_slot[(size_t) e] < 0) {
                    need_read.push_back(e);
                }
            }
        }
        lookahead.n_pred_cached.fetch_add(pred.size() - need_read.size(), std::memory_order_relaxed);
        if (!need_read.empty()) {
            // Cached predictions need no read, but still need eviction protection.
            lookahead.arm(target, need_read, pred);
        }
        // 记下「给层 target 的预测」，供 target 层的扫描记录用。
        if (sweep_fp && (size_t) target < sweep_pred.size()) {
            sweep_pred[(size_t) target] = pred;
        }
    }

    // 统计 pending 的「连续段」结构，用来判断「合并相邻专家的读」是否可行。
    //
    // 背景：experts 是 expert-major，expert k 的字节在文件里位于
    // `base + k * expert_stride`，所以**专家 id 连号 == 文件地址连号**。
    // 而 pending 是按 expert id 升序构建的，因此天然带着可用于合并的连续段。
    //
    // 两类可合并：
    //   1. slot 也连号 → 可以直接用一组 iovec 覆盖整段，**零拷贝**、syscall 数减到 1/段长
    //   2. slot 不连号 → 得先读进 scratch 再散写到各 slot，多一次内存拷贝
    //
    // Count adjacent file reads in install order; private-window copies require no file access.
    static run_stats accumulate_runs(const std::vector<pending_install> & pending) {
        run_stats st;
        const size_t n = pending.size();
        if (n == 0) {
            return st;
        }
        size_t i = 0;
        while (i < n) {
            if (pending[i].window_slot >= 0) {
                ++i;
                continue;
            }
            size_t j = i + 1;
            while (j < n && pending[j].window_slot < 0 && pending[j].expert == pending[j - 1].expert + 1) {
                ++j;
            }
            const int run_len = (int) (j - i);

            bool slots_consecutive = true;
            for (size_t k = i + 1; k < j; ++k) {
                if (pending[k].slot != pending[k - 1].slot + 1) {
                    slots_consecutive = false;
                    break;
                }
            }

            st.n++;
            st.experts += run_len;
            st.max = std::max(st.max, run_len);
            if (slots_consecutive) {
                st.ok_n++;
                st.ok_ex += run_len;
            } else {
                st.scatter_n++;
                st.scatter_ex += run_len;
            }
            i = j;
        }
        return st;
    }

    static void add_runs(run_stats & dst, const run_stats & src) {
        dst.n          += src.n;
        dst.experts    += src.experts;
        dst.max         = std::max(dst.max, src.max);
        dst.ok_n       += src.ok_n;
        dst.ok_ex      += src.ok_ex;
        dst.scatter_n  += src.scatter_n;
        dst.scatter_ex += src.scatter_ex;
    }

    static void order_prefill_reads(std::vector<pending_install> & pending, size_t band) {
        for (size_t start = 0; start < pending.size(); start += band) {
            const auto end = pending.begin() + std::min(start + band, pending.size());
            std::sort(pending.begin() + start, end, [](const pending_install & a, const pending_install & b) {
                const bool file_a = a.window_slot < 0;
                const bool file_b = b.window_slot < 0;
                return file_a != file_b ? file_a : a.expert < b.expert;
            });
        }
    }

    install_timing install_pending(layer_state & state, std::vector<pending_install> & pending, bool window_mode) {
        install_timing total;
        const int n = (int) pending.size();
        if (n <= 0) {
            return total;
        }
        if (!window_mode) {
            // Order prefill reads by file offset for sequential access.
            order_prefill_reads(pending, pending.size());
        }
        for (int offset = 0; offset < n; offset += kLesIoChunk) {
            const int n_wave = std::min(kLesIoChunk, n - offset);
            std::vector<pending_install> wave(
                pending.begin() + offset, pending.begin() + offset + n_wave);
            const install_timing t = install_packed_wave(state, wave, window_mode, les_io_threads());
            total.n += t.n;
            total.n_win += t.n_win;
            total.n_th = std::max(total.n_th, t.n_th);
            total.pack = true;
            total.wall_ns += t.wall_ns;
            total.pread_sum_ns += t.pread_sum_ns;
            total.pread_max_ns = std::max(total.pread_max_ns, t.pread_max_ns);
            total.bytes += t.bytes;
        }
        return total;
    }

    install_timing install_packed_wave(layer_state & state, std::vector<pending_install> & pending,
                                       bool window_mode, int readers, const std::atomic<bool> * stop = nullptr) {
        install_timing t;
        const int n = (int) pending.size();
        if (n <= 0) {
            return t;
        }

        t.pack = true;
        std::vector<std::string> errs((size_t) n);
        std::vector<int64_t> dts((size_t) n, 0);
        auto read_one = [&](int i, les_io_pool * rpool = nullptr) {
            try {
                const auto & item = pending[(size_t) i];
                if (item.window_slot >= 0) {
                    // The layer lock pins published window slots until this wave has joined.
                    for (size_t k = 0; k < state.pack_order.size() && k < state.dec_pack_order.size(); ++k) {
                        const binding & dst = state.bindings[state.pack_order[k]];
                        const binding & src = state.dec_bindings[state.dec_pack_order[k]];
                        const size_t ds = binding_slot_bytes(dst);
                        const size_t ss = binding_slot_bytes(src);
                        if (ds != ss) {
                            throw std::runtime_error("MoE window copy: incompatible slot layouts");
                        }
                        std::memcpy((uint8_t *) dst.tensor->data + (size_t) item.slot * ds,
                                    (const uint8_t *) src.tensor->data + (size_t) item.window_slot * ss, ds);
                    }
                } else {
                    dts[(size_t) i] = read_expert_directv(state, item.expert, item.slot, window_mode, rpool);
                }
            } catch (const std::exception & e) {
                errs[(size_t) i] = e.what();
            }
        };

        // Speculative reads (stop != nullptr): stop before claiming new experts.
        if (stop) {
            t.n_th = std::max(1, std::min(readers, n));
            const int64_t wall0 = now_ns();
            std::atomic<int> next{0};
            auto read = [&]() {
                while (!stop->load(std::memory_order_relaxed)) {
                    const int i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n) {
                        break;
                    }
                    read_one(i);
                }
            };
            if (t.n_th == 1) {
                read();
            } else {
                std::vector<std::thread> threads;
                threads.reserve((size_t) t.n_th);
                for (int th = 0; th < t.n_th; ++th) {
                    threads.emplace_back(read);
                }
                for (auto & th : threads) {
                    th.join();
                }
            }
            t.wall_ns = now_ns() - wall0;
            pending.resize((size_t) std::min(n, next.load(std::memory_order_relaxed)));
            for (size_t i = 0; i < pending.size(); ++i) {
                t.n += pending[i].window_slot < 0;
                t.n_win += pending[i].window_slot >= 0;
                if (!errs[(size_t) i].empty()) {
                    throw std::runtime_error(errs[(size_t) i]);
                }
                t.pread_sum_ns += dts[(size_t) i];
                t.pread_max_ns = std::max(t.pread_max_ns, dts[(size_t) i]);
            }
            t.bytes = (size_t) t.n * state.pack_bytes;
            return t;
        }

        t.n_th = std::max(1, std::min(les_io_threads(), n));
        const int64_t wall0 = now_ns();
        bool any_window_slot = false;
        for (int i = 0; i < n; ++i) {
            if (pending[(size_t) i].window_slot >= 0) {
                any_window_slot = true;
                break;
            }
        }
        if (any_window_slot) {
            // Prefill-resident: some experts are copied from the per-layer decode
            // window instead of being read from disk.
            std::atomic<int> next{0};
            auto rd = [&]() {
                for (;;) {
                    const int i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n) {
                        break;
                    }
                    read_one(i);
                }
            };
            if (t.n_th == 1) {
                rd();
            } else {
                std::vector<std::thread> threads;
                threads.reserve((size_t) t.n_th);
                for (int th = 0; th < t.n_th; ++th) {
                    threads.emplace_back(rd);
                }
                for (auto & th : threads) {
                    th.join();
                }
            }
        } else {

        // Fast 2-phase path for small miss waves (n = 2..4) with O_DIRECT + tiled repack:
        // Phase 1: n threads perform O_DIRECT pread into pre-allocated 4K-aligned staging buffers.
        // Phase 2: all available fg_pool threads (up to min(io_threads, n*3)) repack gate/up/down in parallel.
        // Zero spin-wait, ~25-35% faster wall time on 2-3 miss layers where steady-state decode lives.
        static const int io_mode = [] {
            const char * d = std::getenv("LLAMA_MOE_DUMMY_READ");
            if (d && *d && *d != '0') return 1;
            const char * s = std::getenv("LLAMA_MOE_SKIP_READ");
            if (s && *s && *s != '0') return 2;
            return 0;
        }();
        const std::vector<binding> & bindings = window_mode ? state.dec_bindings   : state.bindings;
        const std::vector<size_t>  & order    = window_mode ? state.dec_pack_order : state.pack_order;
        const std::string          & path     = window_mode ? state.dec_pack_path  : state.pack_path;
        const size_t base   = window_mode ? state.dec_pack_base   : state.pack_base;
        const size_t stride = window_mode ? state.dec_pack_stride : state.pack_stride;
        const int n_fam = (int) order.size();
        bool has_repack = false;
        size_t total_raw = 0;
        for (int f = 0; f < n_fam; ++f) {
            const binding & b = bindings[order[(size_t) f]];
            total_raw += b.entry->bytes_per_expert;
            if (b.repack_slot) {
                has_repack = true;
            }
        }
        const int fd_dir = (io_mode == 0 && has_repack && !(tiled_sidecar_ok && state.tiled_ok) &&
                            n >= 2 && n <= 4 && les_io_threads() >= 3 && n_fam > 1)
            ? fd_direct_for(path) : -1;

        if (fd_dir >= 0) {
            size_t leads[4] = {};
            size_t lens[4]  = {};
            size_t offs[4]  = {};
            uint8_t * ptrs[4] = {};
            size_t fam_offs[8] = {};
            size_t cur_off = 0;
            for (int f = 0; f < n_fam; ++f) {
                fam_offs[f] = cur_off;
                cur_off += bindings[order[(size_t) f]].entry->bytes_per_expert;
            }
            for (int i = 0; i < n; ++i) {
                const size_t off = base + (size_t) pending[(size_t) i].expert * stride;
                offs[i]  = off & ~4095ull;
                leads[i] = off - offs[i];
                lens[i]  = (leads[i] + total_raw + 4095ull) & ~4095ull;
                ptrs[i]  = fg_stage[i].ensure(lens[i]);
            }

            // Phase 1: parallel O_DIRECT pread across n threads
            std::atomic<int> io_next{0};
            fg_pool.run(n, [&]() {
                for (;;) {
                    const int i = io_next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n) {
                        break;
                    }
                    const int64_t t0 = now_ns();
                    io_bytes_all.fetch_add(total_raw, std::memory_order_relaxed);
                    io_calls_all.fetch_add(1, std::memory_order_relaxed);
                    const size_t need = leads[i] + total_raw;
                    size_t done = 0;
                    while (done < need) {
                        const ssize_t r = pread(fd_dir, ptrs[i] + done, lens[i] - done, (off_t) (offs[i] + done));
                        if (r < 0 && errno == EINTR) {
                            continue;
                        }
                        if (r <= 0) {
                            errs[(size_t) i] = format("failed to O_DIRECT read MoE experts at offset %zu (%s)",
                                                      offs[i] + done, std::strerror(errno));
                            break;
                        }
                        done += (size_t) r;
                    }
                    const int64_t dt_io = now_ns() - t0;
                    dts[(size_t) i] = dt_io;
                    stats.io_read_ns.fetch_add(dt_io, std::memory_order_relaxed);
                }
            });

            // Phase 2: parallel repack of all (n * n_fam) tensors across fg_pool
            const int total_tasks = n * n_fam;
            const int rep_th = std::min(les_io_threads(), total_tasks);
            t.n_th = std::max(t.n_th, rep_th);
            std::atomic<int> rep_next{0};
            std::atomic<int64_t> rep_ns_acc[4] = {};
            fg_pool.run(rep_th, [&]() {
                for (;;) {
                    const int idx = rep_next.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= total_tasks) {
                        break;
                    }
                    const int i = idx / n_fam;
                    const int f = idx % n_fam;
                    if (!errs[(size_t) i].empty()) {
                        continue;
                    }
                    const int64_t t1 = now_ns();
                    const binding & b = bindings[order[(size_t) f]];
                    const uint8_t * src = ptrs[i] + leads[i] + fam_offs[f];
                    const int32_t slot = pending[(size_t) i].slot;
                    if (!b.repack_slot || !b.repack_slot(b.tensor, slot, src, b.entry->bytes_per_expert)) {
                        memcpy((uint8_t *) b.tensor->data + (size_t) slot * b.entry->bytes_per_expert,
                               src, b.entry->bytes_per_expert);
                    }
                    const int64_t dt_r = now_ns() - t1;
                    rep_ns_acc[i].fetch_add(dt_r, std::memory_order_relaxed);
                    stats.io_repack_ns.fetch_add(dt_r, std::memory_order_relaxed);
                }
            });
            for (int i = 0; i < n; ++i) {
                dts[(size_t) i] += rep_ns_acc[i].load(std::memory_order_relaxed);
                stats.pread_ns.fetch_add(dts[(size_t) i], std::memory_order_relaxed);
                stats.n_bytes.fetch_add(total_raw, std::memory_order_relaxed);
                stats.n_miss.fetch_add(1, std::memory_order_relaxed);
            }
        } else if (n == 1 && les_io_threads() > 1 && !(tiled_sidecar_ok && state.tiled_ok)) {
            // Single miss: O_DIRECT pread on this thread, then fan out gate/up/down repack across fg_pool
            read_one(0, &fg_pool);
        } else if (t.n_th == 1) {
            for (int i = 0; i < n; ++i) {
                read_one(i);
            }
        } else {
            std::atomic<int> next{0};
            fg_pool.run(t.n_th, [&]() {
                for (;;) {
                    const int i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n) {
                        break;
                    }
                    read_one(i);
                }
            });
        }
        }
        t.wall_ns = now_ns() - wall0;
        for (size_t i = 0; i < pending.size(); ++i) {
            t.n += pending[i].window_slot < 0;
            t.n_win += pending[i].window_slot >= 0;
            if (!errs[(size_t) i].empty()) {
                throw std::runtime_error(errs[(size_t) i]);
            }
            t.pread_sum_ns += dts[(size_t) i];
            t.pread_max_ns = std::max(t.pread_max_ns, dts[(size_t) i]);
        }
        t.bytes = (size_t) t.n * state.pack_bytes;
        return t;
    }

    // Current-batch votes take precedence. Historical rank breaks ties and
    // supplies additional candidates only after the predicted experts.
    std::vector<int32_t> rank_prefill_experts(const std::vector<int32_t> & ids,
                                             const std::vector<int32_t> & history) const {
        std::vector<int64_t> score(n_expert, 0);
        for (size_t i = 0; i < history.size(); ++i) {
            score[history[i]] = history.size() - i;
        }
        for (int32_t expert : ids) {
            score.at(expert) += int64_t(n_expert) + 1;
        }
        std::vector<int32_t> ranked;
        for (int32_t expert = 0; expert < n_expert; ++expert) {
            if (score[expert]) { ranked.push_back(expert); }
        }
        std::stable_sort(ranked.begin(), ranked.end(), [&](int32_t a, int32_t b) { return score[a] > score[b]; });
        return ranked;
    }

    // Slot i occupies the same range in all views of a shared family. Different
    // bytes per expert have separate backing tensors (see qwen35moe.cpp).
    std::vector<int32_t> map_prefill(int layer, int32_t rows, bool predict, const std::vector<int32_t> & experts,
            const std::vector<int32_t> & request_index, std::vector<int32_t> & slots,
            std::vector<pending_install> & pending) {
        auto & state = layers[layer];
        std::vector<int32_t> assigned(n_expert, -1);
        std::vector<bool> occupied(n_slots);
        if (predict && prefill_target == layer) {
            for (const auto & read : prefill_batch) {
                if (request_index[read.expert] >= 0) {
                    assigned[read.expert] = read.slot;
                    occupied[read.slot] = true;
                }
            }
        }
        bool zc_layer = zero_copy_prefill && state.dec_slot_base >= n_slots && state.dec_width > 0;
        if (zc_layer) {
            for (const auto & b : state.bindings) {
                if (!b.tensor || state.dec_slot_base + state.dec_width > (int32_t) b.tensor->ne[2]) {
                    zc_layer = false;
                    break;
                }
            }
        }
        if (zc_layer) {
            for (const int e : experts) {
                if (assigned[e] >= 0) {
                    continue;
                }
                const int32_t ws = state.expert_to_slot[(size_t) e];
                if (ws >= 0 && ws < state.dec_width &&
                    (size_t) ws < state.slot_to_expert.size() &&
                    state.slot_to_expert[(size_t) ws] == e) {
                    assigned[e] = state.dec_slot_base + ws;
                }
            }
        }
        std::vector<int32_t> free_slots;
        free_slots.reserve(n_slots);
        for (int s = n_slots - 1; s >= 0; --s) {
            if (!occupied[s]) { free_slots.push_back(s); }
        }
        for (size_t i = 0; i < experts.size(); ++i) {
            const int e = experts[i];
            if (assigned[e] < 0) {
                assigned[e] = free_slots.back();
                free_slots.pop_back();
                pending.push_back({e, assigned[e], state.same_window_pack ? state.expert_to_slot[e] : -1});
            }
            slots[i] = assigned[e];
        }
        if (!predict) { return {}; }
        state.ranked_experts = rank_prefill_experts(experts, {});
        state.previous_prefill_rows = rows;
        return free_slots;
    }

    void prefetch_next(int layer, int32_t rows, std::vector<int32_t> & free_slots, const ggml_tensor * prediction) {
        prefill_target = -1;
        if (free_slots.empty() || layer > last_moe_layer) { return; }
        auto & target = layers[layer];
        if (!prediction && target.previous_prefill_rows != rows) { return; }
        std::vector<int32_t> predicted;
        if (prediction) {
            read_i32_ids(prediction, predicted);
            const std::vector<int32_t> no_history;
            const auto & history = target.previous_prefill_rows == rows ? target.ranked_experts : no_history;
            predicted = rank_prefill_experts(predicted, history);
        }
        const auto & ranked = prediction ? predicted : target.ranked_experts;
        prefill_batch.clear();
        {
            std::lock_guard<std::mutex> lock(target.mutex);
            for (int e : ranked) {
                if ((zero_copy_prefill || target.same_window_pack) && target.expert_to_slot[e] >= 0) { continue; }
                prefill_batch.push_back({e, free_slots.back(), -1});
                free_slots.pop_back();
                if (free_slots.empty() || prefill_batch.size() == 64) { break; }
            }
        }
        if (prefill_batch.empty()) { return; }
        window_users->stop_prefill.store(false, std::memory_order_relaxed);
        window_users->prefill_reads = std::async(std::launch::async, [this, layer]() {
            // Keep likely hits early, with sequential file offsets within each band.
            order_prefill_reads(prefill_batch, 16);
            install_packed_wave(layers[layer], prefill_batch, false, moe_prefill_prefetch_concurrency(),
                                &window_users->stop_prefill);
        });
        prefill_target = layer;
    }

    void fence_prefill() {
        std::lock_guard<std::mutex> lock(model.moe_window_users_mutex);
        if (window_users) { window_users->drain_prefill(); }
        prefill_target = -1;
    }

    static double ms_of(int64_t ns) {
        return ns / 1e6;
    }

    static double mib_of(size_t bytes) {
        return bytes / (1024.0 * 1024.0);
    }

    static double par_of(int64_t sum_ns, int64_t wall_ns) {
        if (wall_ns <= 0) {
            return 0.0;
        }
        return (double) sum_ns / (double) wall_ns;
    }

    bool should_log_ubatch(int n_tokens, uint64_t idx) const {
        // LLAMA_MOE_LOG_EVERY_STEP=1：每步都打，供性能归因用。
        // 稀疏打印时 counter 的累计窗口和 span 容易搞错（实测踩过），
        // 逐步打印后 span 恒为 1，消费方不用做任何归一。
        static const bool every = [] {
            const char * s = std::getenv("LLAMA_MOE_LOG_EVERY_STEP");
            return s && *s && *s != '0';
        }();
        if (every) {
            return true;
        }
        if (idx <= 8) {
            return true;
        }
        if (n_tokens <= 1) {
            return idx <= 4 || (idx % 32) == 0;
        }
        return (idx % 8) == 0;
    }

    void flush_ubatch(const char * kind, uint64_t idx) {
        if (cur.n_layers <= 0) {
            return;
        }
        // 本步的**完整** I/O：主路径 + 预读。用全局计数器的增量，避免口径混淆。
        const uint64_t all_now = io_bytes_all.load(std::memory_order_relaxed);
        const uint64_t calls_now = io_calls_all.load(std::memory_order_relaxed);
        const int64_t proc_now = process_ns.load(std::memory_order_relaxed);
        const uint64_t arm_skip_now = lookahead.n_arm_skipped.load(std::memory_order_relaxed);
        const uint64_t wait_now     = lookahead.n_waits.load(std::memory_order_relaxed);
        const int64_t  wait_ns_now  = lookahead.n_wait_ns.load(std::memory_order_relaxed);
        const uint64_t pred_read_now = lookahead.n_pred_read.load(std::memory_order_relaxed);
        const uint64_t pf_hits_now = lookahead.n_hits.load(std::memory_order_relaxed);
        const uint64_t pf_pub_now  = lookahead.n_pred_published.load(std::memory_order_relaxed);
        const uint64_t all_delta = all_now - last_io_bytes;
        const uint64_t calls_delta = calls_now - last_io_calls;
        const int64_t proc_delta = proc_now - last_process_ns;
        const uint64_t arm_skip_delta = arm_skip_now - last_arm_skipped;
        const uint64_t wait_delta = wait_now - last_wait_count;
        const int64_t wait_ns_delta = wait_ns_now - last_wait_ns;
        const uint64_t pred_read_delta = pred_read_now - last_pred_read;
        const uint64_t pf_hits_delta = pf_hits_now - last_pf_hits;
        const uint64_t pf_pub_delta  = pf_pub_now - last_pf_pub;
        last_io_bytes = all_now;
        last_io_calls = calls_now;
        last_process_ns = proc_now;
        last_arm_skipped = arm_skip_now;
        last_wait_count = wait_now;
        last_wait_ns = wait_ns_now;
        last_pred_read = pred_read_now;
        last_pf_hits = pf_hits_now;
        last_pf_pub  = pf_pub_now;

        // 这些计数器只在 flush 时前进，而 flush 受 should_log_ubatch 节流。
        // 所以必须把「本次 flush 覆盖了多少步」一起打出来，否则消费方会把
        // 多步累计当成单步值（实测虚报过 24 倍）。`span=` 就是干这个的。
        const uint64_t span = idx > last_flush_idx ? idx - last_flush_idx : 1;
        last_flush_idx = idx;
        const double wall_s = cur.wall_ns / 1e9;
        const double mibs = wall_s > 0.0 ? (cur.bytes / (1024.0 * 1024.0)) / wall_s : 0.0;
        const double uniq = cur.n_layers > 0 ? (double) cur.unique_sum / (double) cur.n_layers : 0.0;
        const double avg_run = cur.runs.n > 0 ? (double) cur.runs.experts / (double) cur.runs.n : 0.0;
        moe_log("%s #%llu tok=%d used=%d layers=%d unique/l=%.0f miss=%d hit=%d wincopy=%d pack=%d/%d nth=%d "
                "pread_wall=%.0fms pread_sum=%.0fms bytes=%.0fMiB par=%.2f io=%.0fMiB/s "
                "readall=%.0fMiB calls=%llu realio=%.0fMiB/s span=%llu pmgmt=%.1fms "
                "pfskip=%llu pfwait=%llu/%.1fms pfread=%llu pfpub=%llu pfhit=%llu pfpredict=%llu pevsave=%llu pevforced=%llu pfcached=%llu usedpf=%llu "
                "runs=%d avg_run=%.1f max_run=%d zerocopy=%.0f%% promote=%llu/%.0fMiB "
                "flt=%d flt_pred=%.2f flt_hit=%.2f flt_fb=%.2f flt_used=%.2f flt_k=%.2f",
            kind,
            (unsigned long long) idx,
            cur.n_tokens,
            cur.n_used,
            cur.n_layers,
            uniq,
            cur.miss_sum,
            cur.unique_sum - cur.miss_sum,
            cur.win_sum,
            cur.pack_layers,
            cur.n_layers,
            cur.n_th,
            ms_of(cur.wall_ns),
            ms_of(cur.pread_sum_ns),
            mib_of(cur.bytes),
            par_of(cur.pread_sum_ns, cur.wall_ns),
            mibs,
            mib_of(all_delta),
            (unsigned long long) calls_delta,
            // 真·带宽：完整字节 / 本步墙钟（含 compute，所以这是下限）。
            wall_s > 0.0 ? (double) all_delta / (1024.0 * 1024.0) / wall_s : 0.0,
            (unsigned long long) span,
            ms_of(proc_delta),
            (unsigned long long) arm_skip_delta,
            (unsigned long long) wait_delta,
            ms_of(wait_ns_delta),
            (unsigned long long) pred_read_delta,
            (unsigned long long) pf_pub_delta,
            (unsigned long long) pf_hits_delta,
            (unsigned long long) lookahead.n_predict_only.load(std::memory_order_relaxed),
            (unsigned long long) lookahead.n_evict_saved.load(std::memory_order_relaxed),
            (unsigned long long) lookahead.n_evict_forced.load(std::memory_order_relaxed),
            (unsigned long long) lookahead.n_pred_cached.load(std::memory_order_relaxed),
            (unsigned long long) lookahead.n_used_from_pf.load(std::memory_order_relaxed),
            cur.runs.n,
            avg_run,
            cur.runs.max,
            cur.runs.experts > 0 ? 100.0 * (double) cur.runs.ok_ex / (double) cur.runs.experts : 0.0,
            (unsigned long long) promote_moved.load(std::memory_order_relaxed),
            mib_of(promote_bytes.load(std::memory_order_relaxed)),
            cur.filter_calls,
            cur.filter_calls > 0 ? (double) cur.filter_pred_sum / (double) cur.filter_calls : 0.0,
            cur.filter_calls > 0 ? (double) cur.filter_hit_sum / (double) cur.filter_calls : 0.0,
            cur.filter_calls > 0 ? (double) cur.filter_fb_sum / (double) cur.filter_calls : 0.0,
            cur.filter_calls > 0 ? (double) cur.filter_used_sum / (double) cur.filter_calls : 0.0,
            cur.filter_calls > 0 ? (double) cur.filter_k_sum / (double) cur.filter_calls : 0.0);
        if (pf_enabled) {
            // Page-warming counters.
            moe_log("prefill-ahead: warm_layers=%llu warmed=%.0fMiB waits=%llu wait_total=%.1fms",
                    (unsigned long long) pf_armed_layers.load(std::memory_order_relaxed),
                    mib_of(pf_warmed_bytes.load(std::memory_order_relaxed)),
                    (unsigned long long) pf_wait_count.load(std::memory_order_relaxed),
                    ms_of(pf_wait_ns.load(std::memory_order_relaxed)));
        }
        cur = ubatch_acc{};
    }

    /// 整个进程的「合并读」可行性汇总。用来回答一个问题：
    /// **把相邻专家的读合并成大 preadv，到底能减少多少次 syscall、传输会变成多大。**
    void report_merge() {
        if (g_runs.experts <= 0) {
            return;
        }
        const double avg_run = (double) g_runs.experts / (double) g_runs.n;
        const double zc_pct  = 100.0 * (double) g_runs.ok_ex / (double) g_runs.experts;
        // 假设全合并：syscall 数从「每专家一次」降到「每段一次」
        const double syscall_ratio = (double) g_runs.n / (double) g_runs.experts;
        moe_log("merge-scan: experts=%d runs=%d avg_run=%.2f max_run=%d "
                "zerocopy=%.1f%% scatter_experts=%d "
                "syscalls=%.1f%% of current (avg read = %.2f experts)",
            g_runs.experts, g_runs.n, avg_run, g_runs.max,
            zc_pct, g_runs.scatter_ex,
            100.0 * syscall_ratio, avg_run);
    }

    void log_io(const char * tag) {
        const uint64_t miss = stats.n_miss.load(std::memory_order_relaxed);
        if (miss == 0) {
            return;
        }
        const int64_t pread_ns  = stats.pread_ns.load(std::memory_order_relaxed);
        const int64_t read_ns   = stats.io_read_ns.load(std::memory_order_relaxed);
        const int64_t repack_ns = stats.io_repack_ns.load(std::memory_order_relaxed);
        const uint64_t bytes    = stats.n_bytes.load(std::memory_order_relaxed);
        moe_log("total[%s]: miss=%llu bytes=%.1f MiB pread=%.0fms (io=%.0fms repack=%.0fms, %.2f+%.2f ms/exp) proc=%.1fms (readids=%.1f install=%.1f writeids=%.1f)",
            tag,
            (unsigned long long) miss,
            mib_of((size_t) bytes),
            pread_ns / 1e6,
            read_ns / 1e6,
            repack_ns / 1e6,
            (read_ns / 1e6) / (double) miss,
            (repack_ns / 1e6) / (double) miss,
            process_ns.load(std::memory_order_relaxed) / 1e6,
            readids_ns.load(std::memory_order_relaxed) / 1e6,
            install_ns.load(std::memory_order_relaxed) / 1e6,
            writeids_ns.load(std::memory_order_relaxed) / 1e6);
    }

    std::shared_ptr<llama_model::moe_window_group> window_users;
    std::vector<pending_install> prefill_batch;
    int32_t prefill_target = -1;

    bool reused_windows = false;
    const llama_model & model;
    int32_t n_expert;
    int32_t n_slots;
    int n_enabled = 0;
    int n_pack_ok = 0;
    bool shared_bank = false;
    // 按层 decode 缓存：每层分到 [layer*W, (layer+1)*W) 一段私有 slot 窗口，
    // 窗口内 LRU 跨 token 保留。prefill 不用窗口（一层要用 100+ 专家，装不下 W），
    // 仍然是「整块 bank + 每层清空」。
    //
    // W = 0 表示关闭（退回原行为：所有层共享全部 slot、每层清空）。
    int32_t decode_window = 0;
    /// 窗口适用的最大批宽（行数）。1 = 只服务单 token decode（旧行为）；更大的值让
    /// 投机验证（DSpark，批宽 = n_max+1）这类**小批次**也走窗口，靠跨轮专家复用省读盘。
    ///
    /// 由 LLAMA_MOE_WINDOW_MAX_ROWS 给出想要值，再由 resolve_decode_window() 按
    /// 缓存区容量夹紧 —— 夹紧是必须的：装不下时 process() 是抛异常（运行期崩），
    /// 不是降级。上限另外受「批宽 < 32」约束：再大就走 mul_mat_id 路径，寻址不到
    /// 每层的 `.dec` 视图。
    int32_t window_max_rows = 1;
    /// 每层**预读暂存区**的 slot 数（= 预读深度 K）。
    ///
    /// 为什么单列一块：预读的条目是「下一步可能用到」，与「跨 token 复用」是两种
    /// 不同的价值。共用一个 LRU 时，预读会在窗口满时**把跨 token 的缓存条目淘汰掉**
    /// —— 等于预读破坏缓存。分区之后两者互不干扰，覆盖变成**并集**：
    ///   缓存区 [window_start, window_start + c)          跨 token LRU
    ///   预读区 [window_start + c, window_start + c + K)  每步重填，不参与 LRU 淘汰
    int32_t prefetch_slots = 0;
    /// 每层窗口的总宽度（c_il + K），下标 = layer index。见 layer_state::window_width。
    std::vector<int32_t> layer_width;
    /// 统一 LRU：预读与主路径共用**整个窗口**（不分区）。**默认开启**。
    ///
    /// 为什么分区反而慢（实测，每 24 步）：
    ///   分区   miss 53 | 预读写入 3022 | 用到的专家来自预读区 4568 | pmgmt 174ms
    ///   统一   miss 29 | 预读写入 1932 | 用到的专家来自预读区  888 | pmgmt 101ms
    /// 分区下预读区只保留 ~3 步（每步被重填），而 78% 被用到的专家都落在那里 ——
    /// 于是「热专家」用完就被冲掉、下次重读。统一 LRU 让它们自然进入跨 token LRU。
    ///
    /// 分区当初是为了防「预读把缓存成批挤出去」，但那个前提已被 arm 时的过滤消掉：
    /// 预读每层每步只新增约 2.4 个（而不是 8 个），不会造成成批淘汰。
    bool prefetch_unified = true;
    bool was_window = false;
    /// 仅在 LLAMA_MOE_F_NOCACHE=auto（按阶段）时被翻转：prefill 绕、decode 不绕。
    /// 必须 atomic：主线程在 process() 里写它时**不持** fd_mutex，而 fd_for() 会被
    /// 预读 worker 的子线程调用并读它 → 无同步的并发读写。relaxed 够用：
    /// 只需不撕裂，不依赖可见顺序。
    std::atomic<bool> want_nocache{false};
    int32_t promote_budget = 0;
    bool promote_src_any = false;
    bool zero_copy_prefill = false;
    std::atomic<uint64_t> promote_moved{0};
    std::atomic<uint64_t> promote_bytes{0};
    int last_moe_layer = -1;
    int first_moe_layer = -1;
    uint64_t n_prefill_ubatch = 0;
    uint64_t n_decode_step = 0;
    ubatch_acc cur;
    run_stats g_runs;   // 整进程累计；process() 只在 ith==0 上跑，单线程，无需原子
    std::vector<layer_state> layers;
    std::vector<map_userdata> userdata;
    std::unordered_map<std::string, int> fds;
    std::unordered_map<std::string, int> direct_fds;
    int tiled_fd = -1;
    int tiled_fd_direct = -1;
    bool tiled_sidecar_ok = false;
    bool tiled_direct_rpcmem = false;
    les_io_pool fg_pool;

    void build_tiled_sidecar(const std::string & out_path) {
#if defined(_WIN32)
        (void) out_path;
        throw std::runtime_error("tiled sidecar builder is not supported on Windows");
#else
        if (first_moe_layer < 0 || layers.size() > 128) {
            throw std::runtime_error("invalid MoE layers for tiled sidecar");
        }
        const std::string & src_path = layers[(size_t) first_moe_layer].pack_path;
        struct stat st_src {};
        if (stat(src_path.c_str(), &st_src) != 0) {
            throw std::runtime_error(format("stat failed for %s: %s", src_path.c_str(), std::strerror(errno)));
        }
        htp_tiled_header hdr {};
        memcpy(hdr.magic, "HTPTILE1", 8);
        hdr.version       = 1;
        hdr.n_layers      = (uint32_t) layers.size();
        hdr.n_experts     = (uint32_t) n_expert;
        hdr.n_fams_max    = 4;
        hdr.src_file_size = (uint64_t) st_src.st_size;

        uint64_t cur_off = kTiledHeaderBytes;
        for (size_t il = 0; il < layers.size(); ++il) {
            const auto & ls = layers[il];
            if (!ls.enabled || !ls.pack_ok) {
                continue;
            }
            const int nf = (int) ls.pack_order.size();
            if (nf <= 0 || nf > 4) {
                throw std::runtime_error("unexpected family count for tiled sidecar");
            }
            uint64_t sum = 0;
            hdr.layers[il].n_fams = (uint32_t) nf;
            for (int f = 0; f < nf; ++f) {
                const auto & b = ls.bindings[ls.pack_order[(size_t) f]];
                if (b.tiled_slice_bytes == 0 || !b.repack_to_buf) {
                    throw std::runtime_error(format("tensor %s is not tiled-repackable", ggml_get_name(b.tensor)));
                }
                hdr.layers[il].fam_tiled_bytes[f] = (uint32_t) b.tiled_slice_bytes;
                sum += b.tiled_slice_bytes;
            }
            const uint64_t stride = (sum + 4095ull) & ~4095ull;
            hdr.layers[il].base_offset   = cur_off;
            hdr.layers[il].expert_stride = stride;
            cur_off += stride * (uint64_t) n_expert;
        }

        const std::string tmp_path = out_path + ".tmp";
        const int fd_out = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (fd_out < 0) {
            throw std::runtime_error(format("failed to create %s: %s", tmp_path.c_str(), std::strerror(errno)));
        }
        const int fd_in = fd_for(src_path);
        const int64_t t0 = now_ns();
        moe_log("tiled-sidecar: building %s (%.2f GiB, %d layers x %d experts)...",
                out_path.c_str(), (double) cur_off / (1024.0 * 1024.0 * 1024.0), n_enabled, (int) n_expert);

        std::vector<uint8_t> hdr_page(kTiledHeaderBytes, 0);
        memcpy(hdr_page.data(), &hdr, sizeof(hdr));
        if (pwrite(fd_out, hdr_page.data(), hdr_page.size(), 0) != (ssize_t) hdr_page.size()) {
            close(fd_out);
            throw std::runtime_error("failed to write tiled sidecar header");
        }

        const int n_th = std::max(1, std::min(8, (int) std::thread::hardware_concurrency()));
        uint64_t total_written = kTiledHeaderBytes;

        for (size_t il = 0; il < layers.size(); ++il) {
            const auto & ls = layers[il];
            if (!ls.enabled || !ls.pack_ok) {
                continue;
            }
            const int nf = (int) ls.pack_order.size();
            const size_t t_stride = (size_t) hdr.layers[il].expert_stride;
            size_t raw_total = 0;
            size_t raw_offs[4] = {};
            for (int f = 0; f < nf; ++f) {
                raw_offs[f] = raw_total;
                raw_total += ls.bindings[ls.pack_order[(size_t) f]].entry->bytes_per_expert;
            }

            // Process 16 experts per batch: read + parallel NEON repack + sequential write
            constexpr int kBatch = 16;
            std::vector<uint8_t> raw_batch((size_t) kBatch * raw_total);
            std::vector<uint8_t> tiled_batch((size_t) kBatch * t_stride);

            for (int32_t e0 = 0; e0 < n_expert; e0 += kBatch) {
                const int cnt = std::min<int>(kBatch, n_expert - e0);
                std::atomic<int> next_e{0};
                std::string err_str;
                std::mutex err_mtx;
                fg_pool.run(std::min(n_th, cnt), [&]() {
                    for (;;) {
                        const int k = next_e.fetch_add(1, std::memory_order_relaxed);
                        if (k >= cnt) break;
                        const int32_t exp_id = e0 + k;
                        uint8_t * rdst = raw_batch.data() + (size_t) k * raw_total;
                        uint8_t * tdst = tiled_batch.data() + (size_t) k * t_stride;
                        const size_t src_off = ls.pack_base + (size_t) exp_id * ls.pack_stride;
                        size_t done = 0;
                        while (done < raw_total) {
                            const ssize_t r = pread(fd_in, rdst + done, raw_total - done, (off_t) (src_off + done));
                            if (r < 0 && errno == EINTR) continue;
                            if (r <= 0) {
                                std::lock_guard<std::mutex> lk(err_mtx);
                                err_str = format("pread failed at layer %zu expert %d", il, (int) exp_id);
                                return;
                            }
                            done += (size_t) r;
                        }
                        memset(tdst, 0, t_stride);
                        size_t dst_off = 0;
                        for (int f = 0; f < nf; ++f) {
                            const auto & b = ls.bindings[ls.pack_order[(size_t) f]];
                            if (!b.repack_to_buf(b.tensor, tdst + dst_off, rdst + raw_offs[f], b.entry->bytes_per_expert)) {
                                std::lock_guard<std::mutex> lk(err_mtx);
                                err_str = format("repack_to_buf failed at layer %zu expert %d", il, (int) exp_id);
                                return;
                            }
                            dst_off += b.tiled_slice_bytes;
                        }
                    }
                });
                if (!err_str.empty()) {
                    close(fd_out);
                    unlink(tmp_path.c_str());
                    throw std::runtime_error(err_str);
                }
                const size_t wbytes = (size_t) cnt * t_stride;
                const uint64_t woff = hdr.layers[il].base_offset + (uint64_t) e0 * t_stride;
                size_t wdone = 0;
                while (wdone < wbytes) {
                    const ssize_t w = pwrite(fd_out, tiled_batch.data() + wdone, wbytes - wdone, (off_t) (woff + wdone));
                    if (w < 0 && errno == EINTR) continue;
                    if (w <= 0) {
                        close(fd_out);
                        unlink(tmp_path.c_str());
                        throw std::runtime_error(format("pwrite failed: %s", std::strerror(errno)));
                    }
                    wdone += (size_t) w;
                }
                total_written += wbytes;
            }
        }

        fsync(fd_out);
        close(fd_out);
        if (rename(tmp_path.c_str(), out_path.c_str()) != 0) {
            throw std::runtime_error(format("rename %s -> %s failed: %s",
                                            tmp_path.c_str(), out_path.c_str(), std::strerror(errno)));
        }
        const double sec = (double) (now_ns() - t0) / 1e9;
        moe_log("tiled-sidecar: done! %.2f GiB in %.2f s (%.0f MiB/s) -> %s",
                (double) total_written / (1024.0 * 1024.0 * 1024.0), sec,
                ((double) total_written / (1024.0 * 1024.0)) / std::max(sec, 1e-6),
                out_path.c_str());
#endif
    }

    void tiled_sidecar_init() {
#if !defined(_WIN32)
        if (first_moe_layer < 0) {
            return;
        }
        const char * build_env = std::getenv("LLAMA_MOE_BUILD_TILED_SIDECAR");
        if (build_env && *build_env) {
            build_tiled_sidecar(build_env);
            fflush(stderr);
            fflush(stdout);
            _exit(0);
        }

        const char * env = std::getenv("LLAMA_MOE_TILED_SIDECAR");
        if (env && std::strcmp(env, "0") == 0) {
            return;
        }
        std::string path;
        if (env && *env) {
            path = env;
        } else {
            path = layers[(size_t) first_moe_layer].pack_path + ".htp-tiled";
            struct stat st_chk {};
            if (stat(path.c_str(), &st_chk) != 0) {
                return;
            }
        }

        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            moe_log("tiled-sidecar: cannot open %s (%s)", path.c_str(), std::strerror(errno));
            return;
        }
        htp_tiled_header hdr {};
        if (pread(fd, &hdr, sizeof(hdr), 0) != (ssize_t) sizeof(hdr) ||
            memcmp(hdr.magic, "HTPTILE1", 8) != 0 || hdr.version != 1 ||
            hdr.n_layers != layers.size() || hdr.n_experts != (uint32_t) n_expert) {
            moe_log("tiled-sidecar: header mismatch in %s, ignoring", path.c_str());
            close(fd);
            return;
        }
        struct stat st_src {};
        if (stat(layers[(size_t) first_moe_layer].pack_path.c_str(), &st_src) == 0 &&
            (uint64_t) st_src.st_size != hdr.src_file_size) {
            moe_log("tiled-sidecar: source file size mismatch, ignoring %s", path.c_str());
            close(fd);
            return;
        }
        for (size_t il = 0; il < layers.size(); ++il) {
            auto & ls = layers[il];
            if (!ls.enabled || !ls.pack_ok) continue;
            const auto & lm = hdr.layers[il];
            if (lm.n_fams != ls.pack_order.size() || lm.base_offset < kTiledHeaderBytes || (lm.expert_stride & 4095ull)) {
                moe_log("tiled-sidecar: layer %zu metadata mismatch, ignoring", il);
                close(fd);
                return;
            }
            for (uint32_t f = 0; f < lm.n_fams; ++f) {
                const auto & b = ls.bindings[ls.pack_order[f]];
                if (b.tiled_slice_bytes != lm.fam_tiled_bytes[f]) {
                    moe_log("tiled-sidecar: layer %zu fam %u size mismatch (%zu vs %u)",
                            il, f, b.tiled_slice_bytes, lm.fam_tiled_bytes[f]);
                    close(fd);
                    return;
                }
            }
            ls.tiled_ok     = true;
            ls.tiled_base   = lm.base_offset;
            ls.tiled_stride = lm.expert_stride;
            for (uint32_t f = 0; f < lm.n_fams; ++f) {
                ls.tiled_fam_bytes[f] = lm.fam_tiled_bytes[f];
            }
        }

        tiled_fd = fd;
        const char * dir_env = std::getenv("LLAMA_MOE_DIRECT_IO");
        if (!(dir_env && *dir_env == '0')) {
            tiled_fd_direct = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        }
        tiled_sidecar_ok = true;

        // Probe whether O_DIRECT pread directly into HTP0 RPCMEM DMA-BUF is supported by the kernel
        tiled_direct_rpcmem = false;
        if (tiled_fd_direct >= 0) {
            const auto & ls = layers[(size_t) first_moe_layer];
            bool all_aligned = true;
            for (size_t idx : ls.pack_order) {
                const auto & b = ls.bindings[idx];
                if (((uintptr_t) b.tensor->data & 4095ull) != 0 || (b.tiled_slice_bytes & 4095ull) != 0) {
                    all_aligned = false;
                }
            }
            if (all_aligned && !ls.dec_bindings.empty()) {
                for (size_t idx : ls.dec_pack_order) {
                    const auto & b = ls.dec_bindings[idx];
                    if (((uintptr_t) b.tensor->data & 4095ull) != 0 || (b.tiled_slice_bytes & 4095ull) != 0) {
                        all_aligned = false;
                    }
                }
            }
            if (all_aligned) {
                const auto & b0 = ls.bindings[ls.pack_order[0]];
                const ssize_t pr = pread(tiled_fd_direct, b0.tensor->data, 4096, (off_t) ls.tiled_base);
                if (pr == 4096) {
                    tiled_direct_rpcmem = true;
                } else {
                    moe_log("tiled-sidecar: direct-to-RPCMEM O_DIRECT probe returned %zd (errno=%d %s); using aligned staging + memcpy",
                            pr, errno, std::strerror(errno));
                }
            }
        }

        moe_log("tiled-sidecar: ENABLED (%s) direct_io=%s zero_copy_rpcmem=%s (0 ms runtime repack!)",
                path.c_str(),
                tiled_fd_direct >= 0 ? "on" : "off",
                tiled_direct_rpcmem ? "ON" : "off");
#endif
    }
    les_aligned_buf fg_stage[4];
    std::mutex fd_mutex;
    std::mutex io_mutex;
    io_stats stats;
    lookahead_expert_prefetch lookahead;
    ggml_tensor * lookahead_pending = nullptr;

    // Cross-layer prefill page warming.
    bool pf_enabled = false;
    int  pf_k = 1;                       // sub-segment count (matches pf_layers)
    int  pf_view_width = 0;              // actual slots per prefill layer view
    struct pf_req {
        int    fd  = -1;
        size_t off = 0;
        size_t len = 0;
        int    layer = -1;
    };
    std::thread pf_thread;
    std::mutex pf_mtx;
    std::condition_variable pf_go;
    std::deque<pf_req> pf_queue;
    std::atomic<int> pf_inflight{0};
    std::unique_ptr<std::atomic<int>[]> pf_remain;   // experts remaining per layer
    bool pf_quit = false;
    bool pf_job = false;
    int  pf_job_lo = 0;
    int  pf_job_hi = 0;
    std::vector<std::thread> pf_workers;
    int pf_n_workers = 0;
    // Layer state: 0=idle, 1=warming, 2=ready, 3=main path took over (CAS guards one reader).
    std::unique_ptr<std::atomic<int>[]> pf_state;
    int pf_state_n = 0;
    std::atomic<uint64_t> pf_armed_layers{0};
    std::atomic<uint64_t> pf_warmed_bytes{0};
    std::atomic<uint64_t> pf_used_layers{0};
    std::atomic<uint64_t> pf_wait_count{0};
    std::atomic<int64_t>  pf_wait_ns{0};

    // predictor_state(): the previous token's ffn_norm per routed layer, two banks so a graph
    // reads one while writing the other (see llama_moe_slot_runtime::predictor_state).
    ggml_context_ptr        pred_ctx;
    ggml_backend_buffer_ptr pred_buf;
    ggml_tensor *           pred_state = nullptr;
    uint64_t                pred_step  = 0;

    std::atomic<bool> parked{false};
    std::mutex park_mutex;

    // ── 命中率扫描（诊断，默认关闭）──────────────────────────────────────
    // LLAMA_MOE_SWEEP=<path> 打开，把每个 decode 步、每一层的原始记录写成一行：
    //
    //   L<layer> E:<本层真实用的专家> P:<上一层给本层预测的专家（按分数降序）>
    //
    // 为什么 dump 原始数据而不是在 C++ 里算表：命中率只取决于路由本身，与硬件无关，
    // 所以可以在 Mac 上跑一次、把文件拿来随便分析。dump 之后 cap / K 想怎么扫都行，
    // 不用为每个组合重编译。分析脚本见项目文档里的 analyze_hits.py。
    FILE * sweep_fp = nullptr;
    std::vector<std::vector<int32_t>> sweep_pred;   // sweep_pred[L] = 给层 L 的预测（来自层 L-1）

    // ── 缓存预热表（LLAMA_MOE_PREWARM=<path>）────────────────────────────
    // 文件：每行一层，行号 = 模型层号（与 sweep dump 的 `L<layer>` 同一编号），
    // 行内是逗号/空白分隔的专家 id（`#` 起注释，空行/注释行不占层号）。
    // 第一行 = 层 0，第二行 = 层 1……
    std::vector<std::vector<int32_t>> prewarm_table;
    bool prewarm_enabled = false;

    struct prewarm_place { int32_t layer; int32_t expert; int32_t slot; };
    std::vector<prewarm_place> prewarm_placed;
    bool prewarm_ready = false;

    void prewarm_init() {
        const char * path = std::getenv("LLAMA_MOE_PREWARM");
        if (!path || !*path) {
            return;
        }
        FILE * fp = std::fopen(path, "r");
        if (!fp) {
            moe_log("prewarm: 打不开表文件 %s", path);
            return;
        }
        prewarm_table.assign(layers.size(), {});
        char buf[16384];
        int li = 0;
        int total = 0;
        while (li < (int) layers.size() && std::fgets(buf, sizeof(buf), fp)) {
            const char * p = buf;
            while (*p == ' ' || *p == '\t') {
                ++p;
            }
            if (*p == '#' || *p == '\n' || *p == '\r' || *p == '\0') {
                continue;   // 注释 / 空行不占层号
            }
            std::vector<int32_t> ids;
            while (*p) {
                while (*p == ' ' || *p == '\t' || *p == ',') {
                    ++p;
                }
                if (!*p || *p == '\n' || *p == '\r' || *p == '#') {
                    break;
                }
                char * end = nullptr;
                const long v = std::strtol(p, &end, 10);
                if (end == p) {
                    ++p;
                    continue;
                }
                if (v >= 0 && v < n_expert) {
                    ids.push_back((int32_t) v);
                }
                p = end;
            }
            prewarm_table[(size_t) li] = std::move(ids);
            total += (int) prewarm_table[(size_t) li].size();
            li++;
        }
        std::fclose(fp);
        prewarm_enabled = total > 0 && decode_window > 0;
        moe_log("prewarm: 表 %s -> %d 层 / %d 个专家, decode_window=%d, enabled=%s",
                path, li, total, (int) decode_window, prewarm_enabled ? "on" : "off");
        if (decode_window <= 0) {
            moe_log("prewarm: 窗口未开（LLAMA_MOE_DECODE_WINDOW=0），预热不会生效");
        }
    }

    void sweep_init() {
        const char * path = std::getenv("LLAMA_MOE_SWEEP");
        if (!path || !*path) {
            return;
        }
        sweep_fp = fopen(path, "w");
        if (!sweep_fp) {
            moe_log("sweep: 无法打开 %s", path);
            return;
        }
        sweep_pred.assign(layers.size(), {});
        fprintf(sweep_fp, "# layer real_experts | predicted_experts(desc)\n");
        moe_log("sweep: 记录到 %s（每 decode 步每层一行）", path);
    }

    void sweep_write(int layer, const std::vector<int32_t> & used, const std::vector<int32_t> & pred) {
        if (!sweep_fp) {
            return;
        }
        fprintf(sweep_fp, "L%d E:", layer);
        for (size_t i = 0; i < used.size(); ++i) {
            fprintf(sweep_fp, "%s%d", i ? "," : "", used[i]);
        }
        fprintf(sweep_fp, " P:");
        for (size_t i = 0; i < pred.size(); ++i) {
            fprintf(sweep_fp, "%s%d", i ? "," : "", pred[i]);
        }
        fprintf(sweep_fp, "\n");
    }

    /// prefill 时记录**最后一个 token** 用的专家（`P<layer> E:...`）。
    ///
    /// 用途：验证「prefill 能否给 decode 留一份初始缓存」。
    /// prefill 每层要用 100+ 个专家，装不进按层窗口（c=24），所以 prefill 必须用
    /// 整块 bank、逐层清空 —— 结束时 bank 里只剩最后一层的数据。但**最后一个 token
    /// 用的 8 个专家是 decode 第一步最可能的邻居**，可以单独留下来当种子。
    void sweep_write_prefill(int layer, const int32_t * ids, int n_ids, int n_tokens) {
        if (!sweep_fp || n_tokens <= 0) {
            return;
        }
        // Write the unique union over the whole batch.
        std::vector<int32_t> uniq;
        uniq.reserve((size_t) n_ids * (size_t) n_tokens);
        const size_t total = (size_t) n_ids * (size_t) n_tokens;
        for (size_t i = 0; i < total; ++i) {
            uniq.push_back(ids[i]);
        }
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        fprintf(sweep_fp, "P%d E:", layer);
        for (size_t i = 0; i < uniq.size(); ++i) {
            fprintf(sweep_fp, "%s%d", i ? "," : "", uniq[i]);
        }
        fprintf(sweep_fp, "\n");
    }

    std::vector<ggml_backend_buffer_t> expert_buffers() const {
        std::set<ggml_backend_buffer_t> uniq;
        auto add = [&](const std::vector<binding> & bs) {
            for (const auto & b : bs) {
                ggml_tensor * t = b.tensor;
                if (!t) {
                    continue;
                }
                ggml_backend_buffer_t buf = t->buffer;
                if (!buf && t->view_src) {
                    buf = t->view_src->buffer;
                }
                if (buf) {
                    uniq.insert(buf);
                }
            }
        };
        for (const auto & st : layers) {
            add(st.bindings);
            add(st.dec_bindings);
        }
        return { uniq.begin(), uniq.end() };
    }

    void park_expert_memory() {
        if (!park_window_enabled()) {
            return;
        }
        fence_prefill();
        lookahead.drain();
        std::lock_guard<std::mutex> lk(park_mutex);
        if (parked.load(std::memory_order_relaxed)) {
            return;
        }
        // 一轮结束：窗口数据随本轮 decode churn 过，落位记录作废。
        prewarm_ready = false;
        prewarm_placed.clear();
        int n_ok = 0;
        for (ggml_backend_buffer_t buf : expert_buffers()) {
            metal_buf_fn fn = lookup_metal_buf_fn(buf, "ggml_backend_metal_buffer_park");
            if (fn && fn(buf)) {
                n_ok++;
            }
        }
        for (auto & st : layers) {
            if (st.enabled) {
                clear_layer_cache(st);
            }
        }
        was_window = false;
        parked.store(true, std::memory_order_release);
        moe_log("park expert memory: %d metal buffer(s)", n_ok);
    }

    void ensure_unparked() {
        if (!parked.load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard<std::mutex> lk(park_mutex);
        if (!parked.load(std::memory_order_relaxed)) {
            return;
        }
        for (ggml_backend_buffer_t buf : expert_buffers()) {
            metal_buf_fn fn = lookup_metal_buf_fn(buf, "ggml_backend_metal_buffer_unpark");
            if (fn && !fn(buf)) {
                throw std::runtime_error("failed to unpark MoE expert Metal buffer");
            }
        }
        parked.store(false, std::memory_order_release);
        moe_log("unparked expert memory");
    }
};

void llama_moe_slot_runtime::map_custom(
        ggml_tensor * dst,
        const ggml_tensor * src,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    // 这里在**图执行期间**被调用（CPU 自定义 op），所以这段耗时直接落在关键路径上。
    // 每层一次、每 token 40 次，量出来才能知道它是不是瓶颈。
    const int64_t t0 = now_ns();
    data->runtime->process(data->layer, src, dst);
    data->runtime->add_process_ns(now_ns() - t0);
}

void llama_moe_slot_runtime::map_custom_lookahead(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    const int64_t t0 = now_ns();
    data->runtime->process(data->layer, a, dst, b);
    data->runtime->add_process_ns(now_ns() - t0);
}

void llama_moe_slot_runtime::map_custom_filter(
        ggml_tensor * dst,
        const ggml_tensor * src,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    auto * p = data->runtime->pimpl.get();
    const int layer = data->layer;
    std::vector<int32_t> ids;
    p->read_i32_ids(src, ids);
    const int k = (int) src->ne[0];
    const int n_tokens = (int) src->ne[1];
    std::vector<int32_t> out(ids.size());
    for (int t = 0; t < n_tokens; ++t) {
        p->filter_decode_experts(layer, ids.data() + (size_t) t * k, k,
                                 out.data() + (size_t) t * k);
    }
    p->write_i32_ids(dst, out);
}

void llama_moe_slot_runtime::map_custom_mask_weights(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    GGML_UNUSED(userdata);
    if (ith != 0) {
        return;
    }
    const int k = (int) a->ne[0];
    const int n_tokens = (int) a->ne[1];
    const size_t a_elem = a->nb[0];
    const size_t b_elem = b->nb[0];
    const size_t d_elem = dst->nb[0];
    for (int t = 0; t < n_tokens; ++t) {
        const uint8_t * arow = (const uint8_t *) a->data + (size_t) t * a->nb[1];
        const uint8_t * brow = (const uint8_t *) b->data + (size_t) t * b->nb[1];
        uint8_t * drow = (uint8_t *) dst->data + (size_t) t * dst->nb[1];
        for (int i = 0; i < k; ++i) {
            const int32_t ei = *(const int32_t *) (brow + (size_t) i * b_elem);
            bool dup = false;
            for (int j = 0; j < i; ++j) {
                if (*(const int32_t *) (brow + (size_t) j * b_elem) == ei) {
                    dup = true;
                    break;
                }
            }
            const float w = *(const float *) (arow + (size_t) i * a_elem);
            *(float *) (drow + (size_t) i * d_elem) = dup ? 0.0f : w;
        }
    }
}

llama_moe_slot_runtime::llama_moe_slot_runtime(const llama_model & model) :
    pimpl(std::make_unique<impl>(model)) {
    for (auto & item : pimpl->userdata) {
        item.runtime = this;
    }
}

llama_moe_slot_runtime::~llama_moe_slot_runtime() = default;

bool llama_moe_slot_runtime::uses_layer(int layer) const {
    return layer >= 0 && layer < (int) pimpl->layers.size() && pimpl->layers[layer].enabled;
}

int llama_moe_slot_runtime::matmul_split() const {
    return pimpl->matmul_split;
}

int llama_moe_slot_runtime::prefill_split_point(int n_used) const {
    return pimpl ? pimpl->prefill_split_point(n_used) : 0;
}

/// A2 的 phase B 节点：仅依赖 CPU 张量 `slot_ids`（无 HTP0/GPU 输入），
/// 使 `ggml_backend_sched_compute_splits` 跳过 `ggml_backend_synchronize(HTP0)`，
/// 从而让 `process_deferred` 与 Split A（前段专家 + shared expert）真正并发执行。
void llama_moe_slot_runtime::map_custom_deferred(
        ggml_tensor * dst, const ggml_tensor * a,
        int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    memcpy(dst->data, a->data, ggml_nbytes(a));
    data->runtime->process_deferred(data->layer);
}

ggml_tensor * llama_moe_slot_runtime::build_deferred_trigger(
        ggml_context * ctx, ggml_tensor * slot_ids, int layer) {
    if (layer >= 0 && layer < (int) pimpl->layers.size()) {
        pimpl->layers[(size_t) layer].split_built = true;
    }
    return ggml_map_custom1(ctx, slot_ids, map_custom_deferred, 1, &pimpl->userdata[(size_t) layer]);
}

void llama_moe_slot_runtime::map_custom_inv_perm(
        ggml_tensor * dst, const ggml_tensor * a,
        int ith, int nth, void * userdata) {
    GGML_UNUSED(a);
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    auto * p = data->runtime->pimpl.get();
    const int64_t n = dst->ne[0] * dst->ne[1];
    auto * out = static_cast<int32_t *>(dst->data);
    const auto & perm = p->inv_perm[(size_t) data->layer];
    if ((int64_t) perm.size() == n) {
        memcpy(out, perm.data(), (size_t) n * sizeof(int32_t));
    } else {
        for (int64_t i = 0; i < n; ++i) {
            out[i] = (int32_t) i;
        }
    }
}

ggml_tensor * llama_moe_slot_runtime::build_inv_perm_tensor(
        ggml_context * ctx, ggml_tensor * deferred_ids, int layer) {
    return ggml_map_custom1(ctx, deferred_ids, map_custom_inv_perm, 1, &pimpl->userdata[(size_t) layer]);
}

void llama_moe_slot_runtime::add_process_ns(int64_t ns) {
    pimpl->process_ns.fetch_add(ns, std::memory_order_relaxed);
}

int llama_moe_slot_runtime::routing_prediction_width(int64_t rows) const {
    if (rows == 1) { return lookahead_prefetch_depth(); }
    // Disable per-batch routing prediction; prefill prefetch still uses the last frame.
    if (!moe_env_on("LLAMA_MOE_PREFETCH_PREDICT", true)) {
        return 0;
    }
    // Split layout (pf_k >= 2) disables prefill lookahead.
    if (!pimpl->lookahead.enabled || pimpl->lookahead.read_n == 0 || !pimpl->shared_bank ||
        !pimpl->decode_window || pimpl->pf_k >= 2 || rows <= pimpl->window_max_rows) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(pimpl->model.moe_window_users_mutex);
    return pimpl->window_users->exclusive ? pimpl->model.hparams.n_expert_used : 0;
}

bool llama_moe_slot_runtime::lookahead_prefetch_enabled() const {
    return pimpl->lookahead.enabled;
}

int llama_moe_slot_runtime::lookahead_prefetch_depth() const {
    return pimpl->lookahead.enabled ? (int) pimpl->lookahead.depth : 0;
}

int llama_moe_slot_runtime::decode_window() const {
    return (int) pimpl->decode_window;
}

int llama_moe_slot_runtime::window_max_rows() const {
    return (int) pimpl->window_max_rows;
}

void llama_moe_slot_runtime::park_expert_memory() {
    pimpl->park_expert_memory();
}

void llama_moe_slot_runtime::ensure_unparked() {
    pimpl->ensure_unparked();
}

void llama_moe_slot_runtime::prewarm_experts() {
    pimpl->prewarm_experts();
}

llama_moe_slot_runtime::counters llama_moe_slot_runtime::counters_snapshot() const {
    counters c;
    c.process  = pimpl->process_ns.load(std::memory_order_relaxed);
    c.readids  = pimpl->readids_ns.load(std::memory_order_relaxed);
    c.install  = pimpl->install_ns.load(std::memory_order_relaxed);
    c.writeids = pimpl->writeids_ns.load(std::memory_order_relaxed);
    c.miss     = (int64_t) pimpl->stats.n_miss.load(std::memory_order_relaxed);
    c.bytes    = (int64_t) pimpl->stats.n_bytes.load(std::memory_order_relaxed);
    c.unique   = pimpl->unique_sum.load(std::memory_order_relaxed);
    return c;
}

void llama_moe_slot_runtime::set_lookahead_prefetch_depth(int depth) {
    pimpl->lookahead.set_depth(depth);
}

void llama_moe_slot_runtime::set_lookahead_pred(ggml_tensor * pred_ids) {
    pimpl->lookahead_pending = pred_ids;
}

ggml_tensor * llama_moe_slot_runtime::build_lookahead_only(ggml_context * ctx, ggml_tensor * pred, int target_layer) {
    if (!pred || !uses_layer(target_layer) || !pimpl->lookahead.enabled) {
        return nullptr;
    }
    return ggml_map_custom1(ctx, pred, map_custom_lookahead_only, 1, &pimpl->userdata[(size_t) target_layer]);
}

void llama_moe_slot_runtime::map_custom_lookahead_only(
        ggml_tensor * dst,
        const ggml_tensor * pred,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    auto * p = data->runtime->pimpl.get();
    const int target = data->layer;   // userdata of the *target* layer
    const int n = (int) pred->ne[0];
    memcpy(dst->data, pred->data, (size_t) n * sizeof(int32_t));
    if (!p->lookahead.enabled) {
        return;
    }
    // Slot mode: the first window-mode process() of a decode phase (in the first MoE layer,
    // i.e. `target`) clears every layer's mappings and republishes prewarmed experts. Arming
    // before that would let the worker write into a slot that is then cleared and republished
    // under a different expert (wrong weights, no error). So skip the first token of a phase;
    // from the second token on, was_window is set and arming is safe. Without decode windows
    // (ping-pong bank tail) there is no such switch.
    if (p->decode_window > 0 && !p->was_window) {
        return;
    }
    p->ensure_unparked();
    std::vector<int32_t> ids;
    p->read_i32_ids(pred, ids);
    p->arm_lookahead(target, ids);
}

ggml_tensor * llama_moe_slot_runtime::predictor_state(int64_t ne0, int64_t ne1, ggml_backend_buffer_type_t buft) {
    if (pimpl->pred_state) {
        if (pimpl->pred_state->ne[0] != ne0 || pimpl->pred_state->ne[1] != ne1) {
            throw std::runtime_error("predictor_state: shape changed after first use");
        }
        return pimpl->pred_state;
    }
    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
    pimpl->pred_ctx.reset(ggml_init(ip));
    pimpl->pred_state = ggml_new_tensor_2d(pimpl->pred_ctx.get(), GGML_TYPE_F32, ne0, ne1);
    ggml_set_name(pimpl->pred_state, "moe_pred_prev_state");
    pimpl->pred_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(pimpl->pred_ctx.get(), buft));
    if (!pimpl->pred_buf) {
        throw std::runtime_error("predictor_state: buffer allocation failed");
    }
    ggml_backend_buffer_clear(pimpl->pred_buf.get(), 0);
    pimpl->pred_step = 0;
    return pimpl->pred_state;
}

uint64_t & llama_moe_slot_runtime::predictor_step() {
    return pimpl->pred_step;
}

ggml_tensor * llama_moe_slot_runtime::build_slot_ids_tensor(
        ggml_context * ctx,
        ggml_tensor * expert_ids,
        int layer) {
    if (!uses_layer(layer)) {
        return expert_ids;
    }
    ggml_tensor * pred = pimpl->lookahead_pending;
    pimpl->lookahead_pending = nullptr;
    if (pimpl->lookahead.enabled && pred) {
        return ggml_map_custom2(ctx, expert_ids, pred, map_custom_lookahead, 1, &pimpl->userdata[(size_t) layer]);
    }
    return ggml_map_custom1(ctx, expert_ids, map_custom, 1, &pimpl->userdata[layer]);
}

ggml_tensor * llama_moe_slot_runtime::build_decode_filter(
        ggml_context * ctx,
        ggml_tensor * selected_experts,
        int layer) {
    if (!uses_layer(layer)) {
        return selected_experts;
    }
    return ggml_map_custom1(ctx, selected_experts, map_custom_filter, 1, &pimpl->userdata[(size_t) layer]);
}

ggml_tensor * llama_moe_slot_runtime::build_mask_duplicate_weights(
        ggml_context * ctx,
        ggml_tensor * weights_2d,
        ggml_tensor * filtered_ids,
        int layer) {
    if (!uses_layer(layer)) {
        return weights_2d;
    }
    return ggml_map_custom2(ctx, weights_2d, filtered_ids, map_custom_mask_weights, 1,
                            &pimpl->userdata[(size_t) layer]);
}

void llama_moe_slot_runtime::process(
        int layer,
        const ggml_tensor * expert_ids,
        ggml_tensor * slot_ids,
        const ggml_tensor * lookahead_pred) {
    pimpl->ensure_unparked();
    if (!uses_layer(layer) ||
        expert_ids->type != GGML_TYPE_I32 ||
        slot_ids->type != GGML_TYPE_I32 ||
        expert_ids->ne[0] != slot_ids->ne[0] ||
        expert_ids->ne[1] != slot_ids->ne[1]) {
        throw std::runtime_error(format(
            "invalid MoE slot map tensors at layer %d type=%s/%s shape=%lldx%lld vs %lldx%lld",
            layer,
            ggml_type_name(expert_ids ? expert_ids->type : GGML_TYPE_COUNT),
            ggml_type_name(slot_ids ? slot_ids->type : GGML_TYPE_COUNT),
            expert_ids ? (long long) expert_ids->ne[0] : -1,
            expert_ids ? (long long) expert_ids->ne[1] : -1,
            slot_ids ? (long long) slot_ids->ne[0] : -1,
            slot_ids ? (long long) slot_ids->ne[1] : -1));
    }

    auto & state = pimpl->layers[layer];

    const int32_t n_rows = (int32_t) expert_ids->ne[1];

    // 阶段判据用 **ubatch 级** 的 token 数，不能用本层的行数。
    //
    // 最后层经过 `inp_out_ids` 收集后行数可能降到 1（只算要输出的那几行），
    // 用 n_rows 就会把 prefill 的最后一层误判成 decode：窗口路径被打开、
    // 触发中途的阶段切换清缓存，最后层按窗口张量算 —— prefill 结果随之改变。
    // `cur.n_tokens` 在本次 ubatch 的第一个 MoE 层写入，对后续各层都成立。
    // First MoE layer of a ubatch: cur.n_tokens still holds the PREVIOUS
    // ubatch (it is only rewritten at the end of this layer's process()).
    // A decode(1)->prefill(59) transition (crosskv native spans) was thus
    // misclassified as window mode and aborted on expert-union overflow.
    // First MoE layer rows == ubatch tokens (inp_out_ids shrink is last layer).
    const int32_t n_tokens_ub = (layer == pimpl->first_moe_layer)
        ? n_rows
        : (pimpl->cur.n_layers > 0 ? pimpl->cur.n_tokens : n_rows);

    const bool decode = n_tokens_ub == 1;
    // 窗口也覆盖投机验证这类**小批次**（批宽 = n_max+1）：它们与单 token decode 走
    // 同一条 mul_mv_id 路径、同一套每层 `.dec` 张量，跨轮复用同一批专家。
    // 大批次（prefill）不走 —— 它拿的是 prefill 共享视图，只能用 [0, prefill_cap) 那段。
    //
    // 上限由 window_max_rows 按缓存区容量夹紧（见 resolve_decode_window），
    // 「并集装不下」的风险在那里就被消掉，不会落到这里的运行期。
    const bool window_mode = pimpl->decode_window > 0 && n_tokens_ub <= pimpl->window_max_rows;
    const bool lookahead_step = pimpl->lookahead.enabled && decode;

    // auto 模式下按阶段切 experts 的缓存策略：prefill 绕过、decode 不绕过。
    //
    // 判据用批宽而不是 window_mode —— 后者还要求 decode 窗口开着，而窗口关掉时
    // decode 阶段照样存在，用它会连 decode 一起绕过缓存。本判据与 llama-context 的
    // moe_decode_phase 同源。默认（非 auto）下这段不生效。
    if (llama_moe_slot_runtime::impl::nocache_mode() < 0) {
        const bool want = n_tokens_ub > pimpl->window_max_rows;
        if (pimpl->want_nocache.load(std::memory_order_relaxed) != want) {
            pimpl->want_nocache.store(want, std::memory_order_relaxed);
            pimpl->apply_experts_nocache(want);
        }
    }

    // **只在窗口模式下**需要在加锁之前通知预读当前层进度（用于 mid-batch cancellation）。
    // 非单 token 步（DSpark 多行验证 / prefill）或刚切入窗口模式（需要整表清映射）时，
    // 先在锁外 drain 掉后台预读，保证零 kSlotPending 冲突且避免锁序反转死锁。
    if (pimpl->lookahead.enabled) {
        pimpl->lookahead.cur_layer.store(layer, std::memory_order_release);
        if (!decode || (window_mode && !pimpl->was_window)) {
            pimpl->lookahead.drain();
        } else if (lookahead_step && window_mode) {
            std::vector<lookahead_expert_prefetch::hit> ignored;   // 窗口模式不返回 hit
            pimpl->lookahead.take(layer, ignored);
        }
    }

    // Wait for the previous layer speculative read before allocating slots.
    std::unique_lock<std::mutex> owner(pimpl->model.moe_window_users_mutex, std::defer_lock);
    if (pimpl->window_users) {
        owner.lock();
        if (pimpl->window_users->prefill_reads.valid()) {
            const int64_t start = now_ns();
            pimpl->window_users->stop_prefill.store(true, std::memory_order_relaxed);
            try {
                pimpl->window_users->prefill_reads.get();
            } catch (const std::runtime_error &) {
                // Speculative read failed; treat as a miss.
                pimpl->prefill_target = -1;
            }
            pimpl->install_ns.fetch_add(now_ns() - start, std::memory_order_relaxed);
        } else {
            pimpl->prefill_target = -1;
        }
        if (!pimpl->window_users->exclusive || pimpl->decode_window == 0) {
            owner.unlock();
        }
    }
    const bool reuse_windows = owner.owns_lock();
    const bool separate_prefill = reuse_windows && !window_mode && pimpl->pf_k < 2;
    const bool predict_prefill = separate_prefill && pimpl->lookahead.enabled && pimpl->lookahead.read_n > 0;
    if (!predict_prefill) {
        pimpl->prefill_target = -1;
    }

    // Prefill: ensure this layer page warming is done (non-blocking).
    if (!window_mode && n_tokens_ub >= 8) {
        pimpl->pf_wait_ready(layer);
    }

    std::unique_lock<std::mutex> lock(state.mutex);
    struct fg_busy_guard {
        bool & flag;
        explicit fg_busy_guard(bool & f) : flag(f) { flag = true; }
        ~fg_busy_guard() { flag = false; }
    } busy_guard(state.fg_busy);

    if (window_mode && !pimpl->was_window) {
        static const bool keep_decode = [] {
            const char * e = std::getenv("LLAMA_MOE_KEEP_DECODE");
            return e && e[0] == '1' && e[1] == '\0';
        }();
        if (keep_decode) {
            static bool logged = false;
            if (!logged) {
                moe_log("decode-cache: keeping window mapping across prefill (LLAMA_MOE_KEEP_DECODE=1)");
                logged = true;
            }
        } else {
            for (auto & st : pimpl->layers) {
                if (!st.enabled || &st == &state) {
                    continue;
                }
                std::lock_guard<std::mutex> lk(st.mutex);
                llama_moe_slot_runtime::impl::clear_layer_cache(st, /*keep_promoted=*/true);
            }
            llama_moe_slot_runtime::impl::clear_layer_cache(state, /*keep_promoted=*/true);
        }

        // Invalidate warming state along with the mapping table.
        for (int i = 0; i < pimpl->pf_state_n; ++i) {
            pimpl->pf_state[i].store(0, std::memory_order_release);
        }

        if (!keep_decode) {
            //
            if (pimpl->prewarm_ready) {
                const size_t n_before = pimpl->prewarm_placed.size();
                pimpl->publish_prewarm_placed(layer);
                pimpl->prewarm_ready = false;   // one-shot per turn
                moe_log("prewarm: reattached %zu prewarmed experts (no I/O, survived prefill)", n_before);
            } else {
                pimpl->prewarm_windows(layer);
            }
        }
    }
    // 阶段判据必须是 `window_mode` 而不是 `decode`：投机验证（批宽 = n_max+1）与
    // 单 token decode 属于**同一个阶段**，它们之间不能清缓存 —— 否则窗口每步都被
    // 清空，跨轮复用无从谈起（实测那样会让窗口命中率归零）。
    pimpl->was_window = window_mode;

    if (pimpl->shared_bank && !window_mode && !separate_prefill) {
        // Clear per-layer cache each round: views may alias across layers.
        llama_moe_slot_runtime::impl::clear_layer_cache(state);
    }
    std::vector<int32_t> experts;
    {
        const int64_t t0 = now_ns();
        pimpl->read_i32_ids(expert_ids, experts);
        pimpl->readids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
    }
    const size_t count = experts.size();
    std::vector<int32_t> slots(count);
    std::vector<int32_t> request_index(pimpl->n_expert, -1);
    int32_t n_unique = 0;

    // 诊断：这个 token 里哪些**位置**会 miss（该位置还不在缓存里）。
    // 注意此时槽位分配还没做，所以只用 expert_to_slot 判断「已驻留」。
    if (window_mode && expert_ids->ne[1] == 1) {
        pimpl->miss_pos_steps++;
        for (size_t i = 0; i < count && i < 16; ++i) {
            if (experts[i] >= 0 && experts[i] < pimpl->n_expert &&
                state.expert_to_slot[experts[i]] < 0) {
                pimpl->miss_pos[i]++;
            }
        }
    }

    for (size_t i = 0; i < count; ++i) {
        if (experts[i] < 0 || experts[i] >= pimpl->n_expert) {
            throw std::runtime_error("MoE expert id is out of range");
        }
        if (request_index[experts[i]] < 0) {
            request_index[experts[i]] = n_unique++;
        }
    }

    if (pimpl->lookahead.enabled && !decode) {
        pimpl->lookahead.reset();
    }
    // 非窗口模式：在这里取预读结果（命中已在乒乓区，需搬到目标 slot）。
    // 窗口模式的结果由 worker 直接写进目标窗口了，这里无事可做。
    if (lookahead_step && !window_mode) {
        std::vector<lookahead_expert_prefetch::hit> hits;
        pimpl->lookahead.take(layer, hits);
        for (const auto & h : hits) {
            if (h.expert < 0 || h.expert >= pimpl->n_expert) {
                continue;
            }
            if (request_index[(size_t) h.expert] < 0 || state.expert_to_slot[h.expert] >= 0) {
                continue;
            }
            state.slot_to_expert[h.slot] = h.expert;
            state.expert_to_slot[h.expert] = h.slot;
            state.slot_age[h.slot] = ++state.age;
            pimpl->lookahead.n_hits.fetch_add(1, std::memory_order_relaxed);
        }
    }

    // 分配范围。窗口模式下只在**本层窗口**内找空位 / 淘汰 —— 这是整个机制的要点：
    // 每层有独立的 slot 段，所以层间的 LRU 互不干扰，缓存能跨 token 存活。
    // 非窗口模式仍是整块 bank（预读开启时让出尾部乒乓区）。
    int32_t alloc_lo = 0;
    int32_t alloc_hi = pimpl->n_slots;
    if (window_mode) {
        alloc_lo = state.window_start;
        // 分区模式：主路径只从缓存区分配，暂存区留给预读（互不挤占）。
        // 统一模式：主路径也可用整个窗口 —— 用到的专家因此天然进入跨 token LRU，
        // 不会被「预读区每步重填」冲掉。
        // 边界用**本层宽度**（各层不同，见 layer_state::window_width）。
        const int32_t w_il = state.window_width > 0
            ? state.window_width : (pimpl->decode_window + pimpl->prefetch_slots);
        alloc_hi = state.window_start + w_il -
                   (pimpl->prefetch_unified ? 0 : pimpl->prefetch_slots);
    } else if (pimpl->pf_k >= 2) {
        // Paged layout: restrict allocation to this layer view.
        alloc_hi = pimpl->pf_view_width;
        if (lookahead_step) {
            alloc_hi = std::min(alloc_hi, pimpl->lookahead.slot_floor());
        }
    } else if (lookahead_step) {
        alloc_hi = pimpl->lookahead.slot_floor();
    }

    if (window_mode && n_unique > alloc_hi - alloc_lo) {
        moe_log("decode-cache OVERFLOW: layer=%d tok=%d unique=%d > window_slots=%d "
                "(increase --moe-decode-window or lower LLAMA_MOE_WINDOW_MAX_ROWS)",
                layer, (int) n_rows, n_unique, (int) (alloc_hi - alloc_lo));
        throw std::runtime_error(format(
            "layer %d requires %d unique experts for %d rows, exceeding decode window capacity %d; "
            "increase --moe-decode-window or lower LLAMA_MOE_WINDOW_MAX_ROWS",
            layer, n_unique, (int) n_rows, (int) (alloc_hi - alloc_lo)));
    }

    // 「缓存 + 预测」的结合点（零 I/O 成本）：
    // 上一层给出的预测里，有些专家本层这次没用到、但**下一步**会用。淘汰时必须
    // 避开它们 —— 否则「刚被预测会用」的条目恰好是最老的，正好被换出去。
    //
    // 这不是预读（不读任何字节），只是把已有的预测信号用来改进淘汰决策。
    std::vector<uint8_t> keep;
    if (window_mode && pimpl->lookahead.enabled) {
        std::vector<int32_t> pred;
        {
            std::lock_guard<std::mutex> lk(pimpl->pred_mtx);
            auto & slot = pimpl->predicted[(size_t) layer];
            if (!slot.empty()) {
                pred.swap(slot);
            }
        }
        if (!pred.empty()) {
            keep.assign((size_t) pimpl->n_expert, 0);
            for (int32_t e : pred) {
                if (e >= 0 && e < pimpl->n_expert) {
                    keep[(size_t) e] = 1;
                }
            }
        }
    }

    std::vector<llama_moe_slot_runtime::impl::pending_install> pending;
    pending.reserve((size_t) std::min((int32_t) pimpl->n_slots, pimpl->n_expert));
    std::vector<llama_moe_slot_runtime::impl::pending_install> inflight_wait;

    auto & defer_list = pimpl->deferred[(size_t) layer];
    defer_list.clear();
    const int32_t n_used_row = (int32_t) expert_ids->ne[0];
    // Split point must match build_moe_ffn in llama-graph.cpp.
    const int32_t pf_split_pt = !window_mode ? pimpl->prefill_split_point(n_used_row) : 0;
    const int32_t split_at   = pf_split_pt > 0 ? pf_split_pt : (n_used_row - pimpl->matmul_split);
    // Diagnostic: split compute without deferring reads.
    static const bool no_defer = [] {
        const char * e = std::getenv("LLAMA_MOE_PREFILL_NO_DEFER");
        return e && *e && *e != '0';
    }();
    const bool defer_by_rank = !no_defer && split_at > 0 &&
                               (pf_split_pt > 0 || (window_mode && pimpl->matmul_split > 0 && state.split_built));
    const bool hit_first     = defer_by_rank && window_mode && n_rows == 1;

    // Hit-First Partitioning (single-token decode with matmul_split > 0):
    // Reorder [0..n_used-1] as [hits, inflights, pure_misses] so hits populate Split A
    // [0..split_at) (eliminating Phase A UFS stalls whenever hits >= split_at) and misses
    // populate Split B [split_at..n_used) (overlapped with Split A + shared expert compute).
    // The graph un-permutes `cat` via `ggml_get_rows(cat, inv_perm)` before weighting/summing
    // so output is 100% bit-exact.
    std::vector<int32_t> work_experts;
    const std::vector<int32_t> * active_experts = &experts;
    if (hit_first) {
        std::vector<int32_t> order;
        order.reserve((size_t) n_used_row);
        for (int32_t r = 0; r < n_used_row; ++r) {
            if (state.expert_to_slot[experts[(size_t) r]] >= 0) {
                order.push_back(r);
            }
        }
        for (int32_t r = 0; r < n_used_row; ++r) {
            const int32_t e = experts[(size_t) r];
            if (state.expert_to_slot[e] < 0 && state.inflight_slot[e] >= 0) {
                order.push_back(r);
            }
        }
        for (int32_t r = 0; r < n_used_row; ++r) {
            const int32_t e = experts[(size_t) r];
            if (state.expert_to_slot[e] < 0 && state.inflight_slot[e] < 0) {
                order.push_back(r);
            }
        }
        auto & inv = pimpl->inv_perm[(size_t) layer];
        inv.assign((size_t) n_used_row, 0);
        work_experts.resize((size_t) n_used_row);
        for (int32_t k = 0; k < n_used_row; ++k) {
            const int32_t orig_r = order[(size_t) k];
            inv[(size_t) orig_r] = k;
            work_experts[(size_t) k] = experts[(size_t) orig_r];
        }
        active_experts = &work_experts;
    } else if (n_rows == 1 && state.split_built) {
        auto & inv = pimpl->inv_perm[(size_t) layer];
        inv.resize((size_t) n_used_row);
        for (int32_t k = 0; k < n_used_row; ++k) {
            inv[(size_t) k] = k;
        }
    }

    // Track experts needed in Split A across ALL rows (prevents deferring an expert that
    // another row needs in Split A, and prevents duplicate deferred slot allocation).
    std::vector<uint8_t> needed_in_a;
    std::vector<int32_t> deferred_slot;
    std::vector<int32_t> inflight_wait_slot;
    if (defer_by_rank) {
        needed_in_a.assign((size_t) pimpl->n_expert, 0);
        deferred_slot.assign((size_t) pimpl->n_expert, -1);
        for (size_t pos = 0; pos < count; ++pos) {
            if ((int32_t) (pos % (size_t) n_used_row) < split_at) {
                needed_in_a[(size_t) (*active_experts)[pos]] = 1;
            }
        }
    }
    if (window_mode && pimpl->lookahead.enabled) {
        inflight_wait_slot.assign((size_t) pimpl->n_expert, -1);
    }

    const auto bank_full = [&]() {
        return std::runtime_error(format(
            "layer %d requires more than %d unique experts in one graph; reduce ubatch or increase --moe-slot-bank",
            layer, alloc_hi - alloc_lo));
    };
    if (separate_prefill && n_unique > alloc_hi) {
        throw bank_full();
    }
    std::vector<int32_t> free_for_next;
    if (separate_prefill) {
        free_for_next = pimpl->map_prefill(layer, n_rows, predict_prefill, experts, request_index, slots, pending);
    }
    for (int64_t pos = 0; !separate_prefill && pos < (int64_t) count; ++pos) {
        const int32_t expert = (*active_experts)[(size_t) pos];
        if (state.expert_to_slot[expert] >= 0) {
            slots[(size_t) pos] = state.expert_to_slot[expert];   // 已驻留，无需读取
            continue;
        }
        if (defer_by_rank && deferred_slot[expert] >= 0) {
            slots[(size_t) pos] = deferred_slot[expert];          // 已在 defer_list 中，复用同一槽位
            continue;
        }
        if (!inflight_wait_slot.empty() && inflight_wait_slot[expert] >= 0) {
            slots[(size_t) pos] = inflight_wait_slot[expert];     // 已在等待列表中，复用同一槽位
            continue;
        }

        const bool defer_this = defer_by_rank && !needed_in_a[(size_t) expert];

        // In-flight deduplication: if prefetch worker is already reading `expert` into a
        // kSlotPending slot, we *may* reuse that exact slot instead of issuing a duplicate
        // UFS read.  That saves bandwidth but costs latency: the foreground then blocks
        // until the worker reaches this expert, and the worker may be several experts
        // behind (it only runs while the NPU computes).  Measured: waiting here was the
        // single largest stall in window mode (~38 ms/token inside process()).
        // Policy (`LLAMA_MOE_INFLIGHT_WAIT`), measured on S25U + UFS 4.0:
        //   2 (default) = always reuse the worker's in-flight slot (wait for it),
        //   1           = only reuse when the window has no slot to allocate,
        //   0           = never reuse (always read ourselves).
        // 1 and 0 were 10-15% SLOWER: the duplicate UFS read costs more than the wait,
        // because the device is bandwidth-saturated and the worker reads 2 experts in
        // parallel while a lone foreground read is latency-bound (~780 MB/s).
        static const int inflight_policy = []() {
            const char * e = std::getenv("LLAMA_MOE_INFLIGHT_WAIT");
            const int v = e && *e ? std::atoi(e) : 2;
            return (v >= 0 && v <= 2) ? v : 2;
        }();
        const int32_t inf_hint = (window_mode && inflight_policy != 0)
            ? state.inflight_slot[expert] : -1;
        if (inf_hint >= 0 && inflight_policy == 2) {
            slots[(size_t) pos] = inf_hint;
            if (defer_this) {
                deferred_slot[expert] = inf_hint;
                defer_list.push_back({ expert, inf_hint, -1, /*wait_inflight=*/true });
            } else {
                if (!inflight_wait_slot.empty()) {
                    inflight_wait_slot[expert] = inf_hint;
                }
                inflight_wait.push_back({ expert, inf_hint, -1, /*wait_inflight=*/true });
            }
            continue;
        }

        int32_t slot = -1;
        for (int32_t candidate = alloc_lo; candidate < alloc_hi; ++candidate) {
            if (state.slot_to_expert[candidate] == kSlotFree) {
                slot = candidate;
                break;
            }
        }
        if (slot < 0) {
            // 淘汰时跳过 kSlotPending：那是预读 worker 正在写的 slot，
            // 动它会让 worker 把内容写到一个已经属于别人的位置。
            //
            // 两轮挑选：第一轮只考虑「预测下一步不会用」的条目（keep[]==0），
            // 第二轮才放宽。每轮内优先淘汰未命中的预读槽（slot_prefetched == 1），
            // 再按 LRU（slot_age 最小）淘汰真正用过的缓存槽。
            for (int pass = 0; pass < 2 && slot < 0; ++pass) {
                bool best_is_pf = false;
                uint64_t oldest = UINT64_MAX;
                for (int32_t candidate = alloc_lo; candidate < alloc_hi; ++candidate) {
                    const int32_t resident = state.slot_to_expert[candidate];
                    if (resident == kSlotPending) {
                        continue;
                    }
                    if (pass == 0 && !keep.empty() && keep[(size_t) resident]) {
                        continue;   // 预测下一步要用，先不动它
                    }
                    if (request_index[resident] < 0) {
                        const bool cand_pf = state.slot_prefetched[(size_t) candidate] != 0;
                        const uint64_t cand_age = state.slot_age[candidate];
                        if (slot < 0 ||
                            (cand_pf && !best_is_pf) ||
                            (cand_pf == best_is_pf && cand_age < oldest)) {
                            best_is_pf = cand_pf;
                            oldest = cand_age;
                            slot = candidate;
                        }
                    }
                }
                if (pass == 0) {
                    if (slot >= 0) {
                        pimpl->lookahead.n_evict_saved.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        // pass0 一个都没找到 —— 说明候选**全在预测集里**，
                        // 也就是「保护预测条目」这个策略真的起了约束作用。
                        pimpl->lookahead.n_evict_forced.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        }
        if (slot < 0 && inf_hint >= 0 && inflight_policy == 1) {
            // No slot to allocate right now: fall back to the worker's in-flight read.
            slots[(size_t) pos] = inf_hint;
            if (defer_this) {
                deferred_slot[expert] = inf_hint;
                defer_list.push_back({ expert, inf_hint, -1, /*wait_inflight=*/true });
            } else {
                if (!inflight_wait_slot.empty()) {
                    inflight_wait_slot[expert] = inf_hint;
                }
                inflight_wait.push_back({ expert, inf_hint, -1, /*wait_inflight=*/true });
            }
            continue;
        }
        if (slot < 0 && window_mode) {
            // If all remaining slots are temporarily kSlotPending from a background prefetch,
            // wait for in-flight prefetch reads on this layer to finish and retry this position.
            auto has_any_inflight = [&]() {
                for (int32_t s : state.inflight_slot) {
                    if (s >= 0) return true;
                }
                return false;
            };
            if (has_any_inflight()) {
                state.inflight_cv.wait(lock, [&]() { return !has_any_inflight(); });
                --pos;
                continue;
            }
        }
        if (slot < 0) {
            throw bank_full();
        }

        const int32_t evicted = state.slot_to_expert[slot];
        if (evicted >= 0) {
            state.expert_to_slot[evicted] = kSlotFree;
        }
        state.slot_prefetched[(size_t) slot] = 0;
        if ((size_t) slot < state.promoted.size()) {
            state.promoted[(size_t) slot] = 0;
        }
        state.slot_age[slot] = ++state.age;
        slots[(size_t) pos] = slot;
        if (defer_this) {
            // 延后：槽位标 kSlotPending 占住（别处不会动它），phase B 读完再发布。
            //
            // Mark the deferred slot pending and record its mapping before phase B.
            state.slot_to_expert[slot] = kSlotPending;
            deferred_slot[expert] = slot;
            state.expert_to_slot[expert] = slot;
            defer_list.push_back({ expert, slot, -1, /*wait_inflight=*/false });
        } else {
            state.slot_to_expert[slot] = expert;
            state.expert_to_slot[expert] = slot;
            pending.push_back({ expert, slot, -1, /*wait_inflight=*/false });
        }
    }

    pimpl->unique_sum.fetch_add(n_unique, std::memory_order_relaxed);

    llama_moe_slot_runtime::impl::install_timing timing;
    {
        lookahead_expert_prefetch::fg_guard fg(pimpl->lookahead.fg_active, !pending.empty());
        timing = pimpl->install_pending(state, pending, window_mode);
    }
    pimpl->install_ns.fetch_add(timing.wall_ns, std::memory_order_relaxed);
    if (predict_prefill) {
        pimpl->prefetch_next(layer + 1, n_rows, free_for_next, lookahead_pred);
    }
    if (separate_prefill && (int) expert_ids->ne[1] > 1) {
        pimpl->promote_prefill_to_window(layer, experts, slots);
    }

    // Wait for any Phase A experts that were already in-flight via the lookahead prefetch worker.
    if (!inflight_wait.empty()) {
        std::vector<llama_moe_slot_runtime::impl::pending_install> retry_reads;
        for (const auto & w : inflight_wait) {
            state.inflight_cv.wait(lock, [&]() {
                return state.inflight_slot[(size_t) w.expert] < 0;
            });
            if (state.expert_to_slot[(size_t) w.expert] < 0) {
                // Rare worker read error: claim the freed slot and read synchronously.
                state.slot_to_expert[(size_t) w.slot] = w.expert;
                state.expert_to_slot[(size_t) w.expert] = w.slot;
                state.slot_prefetched[(size_t) w.slot] = 0;
                retry_reads.push_back({ w.expert, w.slot, -1, false });
            }
        }
        if (!retry_reads.empty()) {
            lookahead_expert_prefetch::fg_guard fg(pimpl->lookahead.fg_active, true);
            const auto t_retry = pimpl->install_pending(state, retry_reads, window_mode);
            pimpl->install_ns.fetch_add(t_retry.wall_ns, std::memory_order_relaxed);
            timing.wall_ns += t_retry.wall_ns;
            timing.pread_sum_ns += t_retry.pread_sum_ns;
            timing.bytes += t_retry.bytes;
        }
    }

    if (!pending.empty()) {
        // 仅统计，不影响读取路径。按层取增量，避免 cur 累计后重复计数。
        const auto st = llama_moe_slot_runtime::impl::accumulate_runs(pending);
        llama_moe_slot_runtime::impl::add_runs(pimpl->cur.runs, st);
        llama_moe_slot_runtime::impl::add_runs(pimpl->g_runs, st);
    }

    if (lookahead_step && lookahead_pred) {
        std::vector<int32_t> pred;
        pimpl->read_i32_ids(lookahead_pred, pred);
        // 预测是用层 layer 的 hidden 算的（见 qwen35moe.cpp / minicpm5-moe.cpp），
        // 所以层 0 永远拿不到预测 —— 预读覆盖率的结构性上界是 39/40。
        pimpl->arm_lookahead(layer + 1, pred);
    }

    // 命中率扫描：decode 记录整批的 E（真实用到）；prefill 只记**最后一个 token** 的 E
    // （用于判断 prefill 能否给 decode 留初始缓存）。
    if (pimpl->sweep_fp) {
        if (decode) {
            std::vector<int32_t> used;
            used.reserve(32);
            for (int32_t e = 0; e < pimpl->n_expert; ++e) {
                if (request_index[e] >= 0) {
                    used.push_back(e);
                }
            }
            pimpl->sweep_write(layer, used, pimpl->sweep_pred[layer]);
        } else {
            pimpl->sweep_write_prefill(layer, experts.data(),
                                       (int) expert_ids->ne[0], (int) expert_ids->ne[1]);
        }
    }

    const int n_tokens = (int) expert_ids->ne[1];
    const int n_used = (int) expert_ids->ne[0];
    const int n_miss = timing.n;
    const int n_hit = n_unique - n_miss;

    // ubatch 级的记账与阶段判定都以**第一个 MoE 层**为起点，不是 layer 0：
    // 有些架构（如 minicpm5_moe）前面的层是 dense FFN，process() 根本不会被调到，
    // 用 layer 0 判会让累加器永远不重置，读到上一个 ubatch 的陈旧 token 数。
    if (layer == pimpl->first_moe_layer) {
        if (pimpl->cur.n_layers > 0) {
            pimpl->flush_ubatch(pimpl->cur.n_tokens <= 1 ? "decode" : "prefill",
                pimpl->cur.n_tokens <= 1 ? pimpl->n_decode_step : pimpl->n_prefill_ubatch);
        }
        if (n_tokens <= 1) {
            pimpl->n_decode_step++;
            pimpl->miss_per_layer_steps++;   // 每 decode 步一次（不是每层）
        } else {
            pimpl->n_prefill_ubatch++;
        }
        pimpl->cur.n_tokens = n_tokens;
        pimpl->cur.n_used = n_used;
    }

    pimpl->cur.n_layers++;
    pimpl->cur.unique_sum += n_unique;
    pimpl->cur.miss_sum += n_miss;
    pimpl->cur.win_sum += timing.n_win;
    if (n_tokens > 1) {
        pimpl->pf_unique += (uint64_t) n_unique;
        pimpl->pf_disk += (uint64_t) n_miss;
        pimpl->pf_win += (uint64_t) timing.n_win;
    }
    pimpl->cur.n_th = std::max(pimpl->cur.n_th, timing.n_th);
    pimpl->cur.pack_layers += state.pack_ok ? 1 : 0;
    if (!window_mode && n_tokens_ub > 1 && layer < (int) pimpl->prefill_bytes_per_layer.size()) {
        pimpl->prefill_bytes_per_layer[(size_t) layer] += (uint64_t) timing.bytes;
    }
    pimpl->cur.wall_ns += timing.wall_ns;
    pimpl->cur.pread_sum_ns += timing.pread_sum_ns;
    pimpl->cur.bytes += timing.bytes;
    if (window_mode && n_tokens <= 1 && layer < (int) pimpl->miss_per_layer.size()) {
        pimpl->miss_per_layer[(size_t) layer] += (uint64_t) n_miss;
    }

    const uint64_t ubatch_idx = n_tokens <= 1 ? pimpl->n_decode_step : pimpl->n_prefill_ubatch;
    const bool sample_layer = (layer == 0 || layer == 1 ||
        layer == pimpl->last_moe_layer / 2 || layer == pimpl->last_moe_layer);
    if (ubatch_idx <= 2 && sample_layer && (n_miss > 0 || layer == 0)) {
        moe_log("layer l=%d tok=%d used=%d unique=%d miss=%d hit=%d wincopy=%d pack=%d nth=%d "
                "pread_wall=%.1fms pread_sum=%.1fms pread_max=%.1fms bytes=%.1fMiB par=%.2f",
            layer, n_tokens, n_used, n_unique, n_miss, n_hit, timing.n_win,
            timing.pack ? 1 : 0, timing.n_th,
            llama_moe_slot_runtime::impl::ms_of(timing.wall_ns),
            llama_moe_slot_runtime::impl::ms_of(timing.pread_sum_ns),
            llama_moe_slot_runtime::impl::ms_of(timing.pread_max_ns),
            llama_moe_slot_runtime::impl::mib_of(timing.bytes),
            llama_moe_slot_runtime::impl::par_of(timing.pread_sum_ns, timing.wall_ns));
    }

    if (layer == pimpl->last_moe_layer) {
        const char * kind = n_tokens <= 1 ? "decode" : "prefill";
        const uint64_t idx = n_tokens <= 1 ? pimpl->n_decode_step : pimpl->n_prefill_ubatch;
        if (pimpl->should_log_ubatch(n_tokens, idx)) {
            pimpl->flush_ubatch(kind, idx);
        } else {
            pimpl->cur = llama_moe_slot_runtime::impl::ubatch_acc{};
        }
        if (idx == 8 || (idx > 8 && (idx % 8) == 0)) {
            pimpl->log_io(kind);
        }
    }

    // slots[] 已在分配循环里按位置填好（被延后的也有有效槽位地址）。这里补
    // LRU 时间戳，并把实际命中的预读槽升格为正常 MRU 缓存槽。
    for (size_t i = 0; i < count; ++i) {
        if (slots[i] < 0) {
            throw std::runtime_error("MoE expert was not installed");
        }
        const size_t s = (size_t) slots[i];
        if (s < state.slot_prefetched.size() && state.slot_prefetched[s]) {
            state.slot_prefetched[s] = 0;
            pimpl->lookahead.n_hits.fetch_add(1, std::memory_order_relaxed);
        }
        if (s < state.slot_age.size()) {
            state.slot_age[s] = ++state.age;
        }
        // 诊断：这个专家来自预读区吗？预读区每步重填，所以它**用完就没了** ——
        // 下次再需要就得重读。理想情况应该把它升格到缓存区。
        if (window_mode && pimpl->prefetch_slots > 0 &&
            slots[i] >= state.window_start + (state.window_width > 0
                        ? state.window_width - pimpl->prefetch_slots : pimpl->decode_window)) {
            pimpl->lookahead.n_used_from_pf.fetch_add(1, std::memory_order_relaxed);
        }
    }
    {
        const int64_t t0 = now_ns();
        pimpl->write_i32_ids(slot_ids, slots);
        pimpl->writeids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
    }

    // Optional eager deferred read for diagnostics.
    if (!pimpl->deferred[(size_t) layer].empty()) {
        static const bool eager = [] {
            const char * e = std::getenv("LLAMA_MOE_PREFILL_DEFER_EAGER");
            return e && *e && *e != '0';
        }();
        if (eager) {
            auto & dlist = pimpl->deferred[(size_t) layer];
            for (const auto & d : dlist) {
                pimpl->read_expert_directv(state, d.expert, d.slot, window_mode);
            }
            for (const auto & d : dlist) {
                state.slot_to_expert[(size_t) d.slot] = d.expert;
                state.expert_to_slot[(size_t) d.expert] = d.slot;
            }
            dlist.clear();
        }
    }

    // Prefetch the next layers while the GPU processes this one; depth must stay below pf_k.
    if (pimpl->pf_enabled && !window_mode && n_tokens_ub >= 8) {
        pimpl->pf_arm(layer + 1, layer + pimpl->pf_k);
    }
}

/// A2 的 phase B：把 phase A 里被延后的缺失专家读进来，并发布到窗口。
///
/// 调用时机：**与 Split A（前段已驻留专家 + shared expert）在 HTP0 上并发执行**。
/// 零同步 CPU split 不等 HTP0 结束即可立即发起 UFS 读，写入 disjoint 的 `kSlotPending` 槽位。
///
/// 锁：读盘不持锁（槽位在 phase A 已标 kSlotPending，别处不会动它）；只有发布
/// （写 expert_to_slot / slot_to_expert）或等待 in-flight 预读才持层锁。
void llama_moe_slot_runtime::process_deferred(int layer) {
    if (layer < 0 || layer >= (int) pimpl->deferred.size()) {
        return;
    }
    auto & list = pimpl->deferred[(size_t) layer];
    if (list.empty()) {
        return;
    }
    auto & st = pimpl->layers[(size_t) layer];
    if (!st.enabled) {
        list.clear();
        return;
    }

    // Select the tensor group from the recorded phase.
    const bool window_mode = pimpl->was_window;
    std::vector<llama_moe_slot_runtime::impl::pending_install> to_read;
    std::vector<llama_moe_slot_runtime::impl::pending_install> to_wait;
    for (const auto & d : list) {
        if (d.wait_inflight) {
            to_wait.push_back(d);
        } else {
            to_read.push_back(d);
        }
    }

    if (!to_read.empty()) {
        lookahead_expert_prefetch::fg_guard fg(pimpl->lookahead.fg_active, true);
        pimpl->install_pending(st, to_read, window_mode);
    }

    {
        std::unique_lock<std::mutex> lk(st.mutex);
        for (const auto & d : to_read) {
            st.slot_to_expert[(size_t) d.slot] = d.expert;
            st.expert_to_slot[(size_t) d.expert] = d.slot;
            st.slot_prefetched[(size_t) d.slot] = 0;
            st.slot_age[(size_t) d.slot] = ++st.age;
        }
        st.n_prefetch_published += to_read.size();

        if (!to_wait.empty()) {
            std::vector<llama_moe_slot_runtime::impl::pending_install> retry_reads;
            for (const auto & w : to_wait) {
                st.inflight_cv.wait(lk, [&]() {
                    return st.inflight_slot[(size_t) w.expert] < 0;
                });
                if (st.expert_to_slot[(size_t) w.expert] >= 0) {
                    const size_t s = (size_t) st.expert_to_slot[(size_t) w.expert];
                    if (st.slot_prefetched[s]) {
                        st.slot_prefetched[s] = 0;
                        pimpl->lookahead.n_hits.fetch_add(1, std::memory_order_relaxed);
                    }
                    st.slot_age[s] = ++st.age;
                } else {
                    // Rare worker read error: claim the freed slot and read synchronously.
                    st.slot_to_expert[(size_t) w.slot] = kSlotPending;
                    retry_reads.push_back({ w.expert, w.slot, -1, false });
                }
            }
            if (!retry_reads.empty()) {
                lk.unlock();
                {
                    lookahead_expert_prefetch::fg_guard fg(pimpl->lookahead.fg_active, true);
                    pimpl->install_pending(st, retry_reads, window_mode);
                }
                lk.lock();
                for (const auto & r : retry_reads) {
                    st.slot_to_expert[(size_t) r.slot] = r.expert;
                    st.expert_to_slot[(size_t) r.expert] = r.slot;
                    st.slot_prefetched[(size_t) r.slot] = 0;
                    st.slot_age[(size_t) r.slot] = ++st.age;
                }
                st.n_prefetch_published += retry_reads.size();
            }
        }
    }
    list.clear();
}
