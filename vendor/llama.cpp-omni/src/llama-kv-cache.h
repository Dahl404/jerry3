#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-kv-cells.h"
#include "llama-memory.h"

#include <unordered_map>
#include <vector>

struct llama_cparams;
struct llama_hparams;
struct llama_model;
struct llama_context;

//
// llama_kv_cache
//

class llama_kv_cache : public llama_memory_i {
public:
    struct stream_copy_info {
        bool empty() const {
            assert(ssrc.size() == sdst.size());
            return ssrc.empty();
        }

        std::vector<uint32_t> ssrc;
        std::vector<uint32_t> sdst;
    };

    // for each ubatch, create a slot_info that contains information about where the ubatch should be inserted in the
    //   KV cells. for example, cell indices for each token, such that: token[i] -> goes to cells[idxs[i]]
    struct slot_info {
        // data for ggml_set_rows
        using idx_vec_t = std::vector<uint32_t>;

        // number of streams: ns = s1 - s0 + 1
        uint32_t s0;
        uint32_t s1;

        std::vector<llama_seq_id> strm; // [ns]
        std::vector<idx_vec_t>    idxs; // [ns]

        uint32_t head() const {
            GGML_ASSERT(idxs.size() == 1);
            GGML_ASSERT(!idxs[0].empty());

            return idxs[0][0];
        }

        void resize(size_t n) {
            strm.resize(n);
            idxs.resize(n);
        }

        size_t size() const {
            GGML_ASSERT(idxs.size() == strm.size());
            GGML_ASSERT(!idxs.empty());

            return idxs[0].size();
        }

        size_t n_stream() const {
            return strm.size();
        }

        bool empty() const {
            return idxs.empty();
        }

        void clear() {
            idxs.clear();
        }

        // check if indices are contiguous starting from head()
        bool is_contiguous() const {
            if (idxs.empty() || idxs[0].empty()) {
                return true;
            }
            if (idxs.size() > 1) {
                return false;
            }
            const uint32_t h = idxs[0][0];
            for (size_t i = 0; i < idxs[0].size(); ++i) {
                if (idxs[0][i] != h + i) {
                    return false;
                }
            }
            return true;
        }
    };

    using slot_info_vec_t = std::vector<slot_info>;

    // TODO: refactor the memory instances to not depend on `llama_model`
    //       instead pass all necessary info (e.g. hparams, dev layers, arch, etc.) directly
    //       likely through `struct llama_memory_params`
    llama_kv_cache(
            const llama_model & model,
            const llama_hparams & hparams,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_pad,
                     uint32_t   n_swa,
               llama_swa_type   swa_type,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse);

    ~llama_kv_cache() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/load

    bool inject_kv(llama_seq_id seq_id, const llama_pos * pos, int32_t n,
            const void * K, const void * V, int32_t n_layer, int32_t n_head_kv, int32_t head_dim, bool q8) override;
    bool extract_kv_q8(llama_seq_id seq_id, const llama_pos * pos, int32_t n,
            void * K, void * V, int32_t n_layer, int32_t n_head_kv, int32_t head_dim) override;

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    // qwen4exp QSA: drop everything a sequence holds. A failed sparse-attention restore
    // needs the sequence gone before the retry, and the caller does not care whether the
    // stale K/V rows are zeroed (the cells are free, so no graph reads them).
    void state_clear(llama_seq_id seq_id) {
        if (seq_id == -1) {
            clear(true);
            return;
        }
        seq_rm(seq_id, -1, -1);
    }

    // qwen4exp QSA: storage accessors the sparse-attention graph needs
    ggml_tensor * get_k_storage(int32_t il) const {
        const int32_t ikv = map_layer_ids.at(il);
        return layers[ikv].k;
    }

    // ---- Jerry external translated KV region (xkv) ----
    //
    // Each layer's K/V tensors are allocated with (kv_size + xkv_rows) rows:
    // rows [0, kv_size) are the native llama_kv_cache cells (unchanged layout),
    // rows [kv_size, kv_size + xkv_rows) hold translated active-window KV
    // written by crosskv. Attention covers all rows; the mask drops empty /
    // non-causal / non-seq-0 rows. Resizing rebuilds the buffers and clears
    // the cache.
    bool xkv_resize(uint32_t n_rows) override;
    bool kv_sparse_pos() const override { return xkv_rows > 0; }
    uint32_t xkv_capacity() const override { return xkv_rows; }
    int32_t xkv_get_pos(uint32_t row) const override {
        return row < xkv_pos.size() ? (int32_t) xkv_pos[row] : -1;
    }
    // rows[i] in [0, xkv_rows); pos[i] absolute position (>=0) to expose to the
    // attention mask. K/V are Q8_0 rows (n_layer_in x n x n_head_kv x head_dim),
    // post-RoPE pre-cache-rotation; rotation + cache-type quantize happen here.
    bool xkv_write_rows(const uint32_t * rows, const llama_pos * pos, int32_t n,
            const void * K, const void * V, int32_t n_layer_in, int32_t n_head_kv, int32_t head_dim) override;
    void xkv_evict_rows(const uint32_t * rows, int32_t n) override;
    bool xkv_get_rows(const uint32_t * rows, int32_t n, void * K, void * V, int32_t n_layer_in, int32_t n_head_kv, int32_t head_dim) const override;
    bool xkv_put_rows(const uint32_t * rows, const llama_pos * pos, int32_t n, const void * K, const void * V, int32_t n_layer_in, int32_t n_head_kv, int32_t head_dim) override;
    // raw cache-format rows of the native cells (k_stream/v_stream) at the given
    // positions; false if any position is not resident. Same [n_layer][n][row]
    // layout as xkv_get_rows, so callers can treat a native row and an xkv row
    // identically once they have the bytes.
    bool cell_get_rows(llama_seq_id seq_id, const llama_pos * pos, int32_t n,
            void * K, void * V, int32_t n_layer_in, int32_t n_head_kv, int32_t head_dim) const override;
    const std::vector<llama_pos> & xkv_positions() const { return xkv_pos; }
    int32_t kv_first_missing_pos(llama_seq_id seq_id, const llama_pos * pos, int32_t n) const override;
    uint64_t kv_token_bytes() const override;

    uint32_t get_n_seq_max() const { return n_seq_max; }

    uint32_t get_stream(llama_seq_id seq_id) const {
        GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
        return seq_to_stream[seq_id];
    }

    // qwen4exp QSA: reads a stream's cell bookkeeping (positions, sequence sets) without
    // touching the K/V tensors, so the indexer can block-pool on the same occupancy.
    const llama_kv_cells & get_cells(llama_seq_id seq_id) const {
        GGML_ASSERT(seq_id >= -1 && (seq_id == -1 || (size_t) seq_id < seq_to_stream.size()));
        return v_cells[seq_id < 0 ? 0 : seq_to_stream[seq_id]];
    }

    // qwen4exp QSA: like state_read, but reports the slot layout it restored so a second
    // cache (the indexer) can be restored onto the same cells. sinfos_in is accepted for
    // call symmetry; this cache is the authority on layout, so it is not consulted.
    void state_read_sinfo(
            llama_io_read_i & io,
               llama_seq_id   seq_id,
      llama_state_seq_flags   flags,
          slot_info_vec_t *   sinfos_out,
    const slot_info_vec_t *   sinfos_in);

    //
    // llama_kv_cache specific API
    //

    uint32_t get_size()     const;
    uint32_t get_n_stream() const;

    bool get_has_shift() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    //
    // graph_build API
    //

    uint32_t get_n_kv(const slot_info & sinfo) const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;

    // store k_cur and v_cur in the cache based on the provided head location
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const;

    //
    // preparation API
    //

    // find places for the provided ubatches in the cache, returns the slot infos
    // return empty vector on failure
    slot_info_vec_t prepare(const std::vector<llama_ubatch> & ubatches);

    bool update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info);

    // find a slot of kv cells that can hold the ubatch
    // if cont == true, then the slot must be continuous
    // return empty slot_info on failure
    slot_info find_slot(const llama_ubatch & ubatch, bool cont) const;

    // emplace the ubatch context into slot: [sinfo.idxs[0...ubatch.n_tokens - 1]]
    void apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch);

    //
    // input API
    //

    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    ggml_tensor * build_input_k_rot(ggml_context * ctx) const;
    ggml_tensor * build_input_v_rot(ggml_context * ctx) const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;

    void set_input_k_shift(ggml_tensor * dst) const;

    void set_input_kq_mask   (ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_rot(ggml_tensor * dst) const;
    void set_input_v_rot(ggml_tensor * dst) const;

    // Collect pos-ordered (stable by cell index) T/H/W for seq_id. T=pos, H=ext.y, W=ext.x.
    bool collect_seq_thw(
            llama_seq_id              seq_id,
            std::vector<llama_pos> & out_t,
            std::vector<llama_pos> & out_h,
            std::vector<llama_pos> & out_w) const;

    // Canvas kv_surgery: inverse-rotate full-attn keys from old T/H/W onto new T/H/W
    // (IMROPE section-wise), then update cell pos/ext. `old_t/h/w` and `new_t/h/w`
    // describe the suffix starting at sequence index `start` (pos-ordered cells).
    // Empty `ils` = every layer in this cache. Caller must apply pending K-shift first.
    bool realign_seq_canvas_keys(
            llama_seq_id                 seq_id,
            int32_t                     start,
            const std::vector<llama_pos> & old_t,
            const std::vector<llama_pos> & old_h,
            const std::vector<llama_pos> & old_w,
            const std::vector<llama_pos> & new_t,
            const std::vector<llama_pos> & new_h,
            const std::vector<llama_pos> & new_w,
            const std::vector<int32_t>  * ils = nullptr);

private:
    const llama_model & model;
    const llama_hparams & hparams;

    struct kv_layer {
        // layer index in the model
        // note: can be different from the layer index in the KV cache
        uint32_t il;

        ggml_tensor * k;      // native cell view [n_embd_k_gqa, kv_size, n_stream]
        ggml_tensor * v;      // native cell view [n_embd_v_gqa, kv_size, n_stream]

        ggml_tensor * k_big;  // full [n_embd_k_gqa, kv_size + xkv_rows, n_stream]
        ggml_tensor * v_big;  // full [n_embd_v_gqa, kv_size + xkv_rows, n_stream]

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;
    };

    // external translated KV region (rows appended after the native cells)
    uint32_t xkv_rows = 0;
    std::vector<llama_pos> xkv_pos; // [xkv_rows], -1 = empty row

    // config kept for create_kv_tensors() (resize path)
    ggml_type cfg_type_k = GGML_TYPE_F16;
    ggml_type cfg_type_v = GGML_TYPE_F16;
    bool      cfg_offload = false;

    // callbacks kept for create_kv_tensors() (resize path)
    layer_filter_cb filter_cb;
    layer_reuse_cb  reuse_cb;

    bool v_trans = true;  // the value tensor is transposed

    const uint32_t n_seq_max = 1;
    const uint32_t n_stream  = 1;

    // required padding
    const uint32_t n_pad = 1;

    // SWA
    const uint32_t n_swa = 0;

    // env: LLAMA_ATTN_ROT_DISABLE
    bool attn_rot_k = false;
    bool attn_rot_v = false;

    // if all layers participating in the cache have constant head size, the value is stored here
    // otherwise the value is -1
    int32_t n_embd_head_k_all = 0;
    int32_t n_embd_head_v_all = 0;

    // pre-computed hadamard martrices
    std::unordered_map<int64_t, std::vector<float>> attn_rot_hadamard;

    // env: LLAMA_KV_CACHE_DEBUG
    int debug = 0;

    // this is the SWA type of the cache - not to be confused with the model SWA type
    const llama_swa_type swa_type = LLAMA_SWA_TYPE_NONE;

    // ggml contexts for the KV cache along with the allocated backend buffers:
    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> ctxs_bufs;

    // the current index from where we start searching for a free slot in the ring buffer of KV cells (see find_slot())
    // note: this is not part of the KV state and it's only used to speed-up the find_slot() method
    std::vector<uint32_t> v_heads;

    std::vector<llama_kv_cells> v_cells;

    // maps from a sequence id to a stream id
    std::vector<uint32_t> seq_to_stream;

    // pending stream copies that will be applied during the next update
    stream_copy_info sc_info;

    std::vector<kv_layer> layers;

    // model layer id -> KV cache layer id
    std::unordered_map<int32_t, int32_t> map_layer_ids;

    size_t total_size() const;

    size_t size_k_bytes() const;
    size_t size_v_bytes() const;

    // (re)create the per-layer KV tensors + buffers from the current xkv_rows
    void create_kv_tensors();

    ggml_tensor * build_rope_shift(
            const llama_cparams & cparams,
                   ggml_context * ctx,
                    ggml_tensor * cur,
                    ggml_tensor * shift,
                    ggml_tensor * rot,
                    ggml_tensor * factors,
                          float   freq_base,
                          float   freq_scale,
                       uint32_t   il) const;

    ggml_cgraph * build_graph_shift(
               llm_graph_result * res,
                  llama_context * lctx) const;

    struct cell_ranges_t {
        uint32_t strm;

        std::vector<std::pair<uint32_t, uint32_t>> data; // ranges, from inclusive, to exclusive
    };

    void state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const;

    bool state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count,       slot_info & sinfo, llama_seq_id dest_seq_id = -1);
    bool state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo);
};

class llama_kv_cache_context : public llama_memory_context_i {
public:
    // some shorthands
    using slot_info_vec_t  = llama_kv_cache::slot_info_vec_t;
    using stream_copy_info = llama_kv_cache::stream_copy_info;

    // used for errors
    llama_kv_cache_context(llama_memory_status status);

    // used to create a full-cache context
    llama_kv_cache_context(
            llama_kv_cache * kv);

    // used to create an update context
    llama_kv_cache_context(
            llama_kv_cache * kv,
            llama_context * lctx,
            bool do_shift,
            stream_copy_info sc_info);

    // used to create a batch processing context from a batch
    llama_kv_cache_context(
            llama_kv_cache * kv,
            slot_info_vec_t sinfos,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_kv_cache_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_kv_cache_context specific API
    //

    uint32_t get_n_kv() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    // note: the heads in k_cur and v_cur should be laid out contiguously in memory
    //   - k_cur  [n_embd_head_k, n_head_k, n_tokens]
    //   - k_idxs [n_tokens]
    //   - v_cur  [n_embd_head_v, n_head_v, n_tokens]
    //   - v_idxs [n_tokens] or [n_tokens*n_embd_v_gqa] depending if V cache is transposed
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const;

    // create destination indices for each head of the current batch for where it would be written in the KV cache
    // the indices address the global KV cache (not per stream) - this is not relevant for the user of this API, but
    //   helps understand the implementation logic of cpy_k and cpy_v
    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    // qwen4exp PLE: for each token of `ubatch`, find the token ids at the `n_prev`
    // preceding positions in its sequence. A position with no cached cell reads as -1.
    // apply() has already stored the current ubatch, so its own tokens are visible.
    void get_prev_tokens(const llama_ubatch & ubatch, int32_t n_prev, std::vector<llama_token> & out) const;    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    ggml_tensor * build_input_k_rot(ggml_context * ctx) const;
    ggml_tensor * build_input_v_rot(ggml_context * ctx) const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_shift   (ggml_tensor * dst) const;
    void set_input_kq_mask   (ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_rot(ggml_tensor * dst) const;
    void set_input_v_rot(ggml_tensor * dst) const;

private:
    llama_memory_status status;

    llama_kv_cache * kv;
    llama_context * lctx;

    //
    // update context
    //

    bool do_shift = false;

    stream_copy_info sc_info;

    //
    // batch processing context
    //

    // the index of the cur ubatch to process
    size_t i_cur = 0;

    slot_info_vec_t sinfos;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    //

    // a heuristic, to avoid attending the full cache if it is not yet utilized
    // as the cache gets filled, the benefit from this heuristic disappears
    int32_t n_kv;
};
