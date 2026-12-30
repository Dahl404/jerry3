#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

typedef int HVX_Vector     __attribute__((__vector_size__(128))) __attribute__((aligned(128)));
typedef int HVX_VectorPred __attribute__((__vector_size__(128))) __attribute__((aligned(128)));

// ============================================================================
// ABI-verified Hexagon v79 HTP structs (matched byte-for-byte against
// libggml-htp-v79.so.orig disassembly via _Static_assert).
// ============================================================================

typedef uint32_t dma_addr_t;

typedef struct {
    dma_addr_t dst;
    dma_addr_t src;
} dma_data_t;

typedef struct {
    uint32_t w[8]; // 32-byte hardware 2D descriptor (v75-v79)
} dma_desc_2d_t;
_Static_assert(sizeof(dma_desc_2d_t) == 32, "dma_desc_2d_t size");

typedef struct {
    dma_desc_2d_t * desc;      // +0x00
    dma_desc_2d_t * tail;      // +0x04
    dma_data_t *    data;      // +0x08
    uint32_t        push_idx;  // +0x0c
    uint32_t        pop_idx;   // +0x10
    uint32_t        capacity;  // +0x14
    uint32_t        idx_mask;  // +0x18
    void *          trace;     // +0x1c
} dma_ring_t;
_Static_assert(offsetof(dma_ring_t, push_idx) == 0x0c, "dma_ring push_idx");
_Static_assert(offsetof(dma_ring_t, pop_idx)  == 0x10, "dma_ring pop_idx");
_Static_assert(offsetof(dma_ring_t, idx_mask) == 0x18, "dma_ring idx_mask");

typedef struct {
    dma_ring_t * ring0;        // +0x00
    dma_ring_t * ring1;        // +0x04
    uint8_t      alias;        // +0x08
} dma_queue_t;

typedef struct {
    uint32_t      tid;         // +0x00
    dma_queue_t * dma_q;       // +0x04
    void *        trace;       // +0x08
} htp_thread_t;
_Static_assert(offsetof(htp_thread_t, dma_q) == 0x04, "htp_thread dma_q");

struct htp_tensor {
    uint64_t data;             // +0x00
    uint32_t size;             // +0x08
    uint32_t flags;            // +0x0c
    uint32_t type;             // +0x10
    uint32_t bi_ti;            // +0x14
    uint32_t ne[4];            // +0x18
    uint32_t nb[4];            // +0x28
};
_Static_assert(offsetof(struct htp_tensor, type) == 0x10, "tensor type");
_Static_assert(offsetof(struct htp_tensor, ne)   == 0x18, "tensor ne");
_Static_assert(offsetof(struct htp_tensor, nb)   == 0x28, "tensor nb");

struct htp_mm_kparams_view {
    uint8_t  _pad0[7];         // +0x00..0x06
    uint8_t  n_prefetch;       // +0x07 (octx + 0x4f)
    uint8_t  n_weights;        // +0x08 (octx + 0x50)
    uint8_t  _pad1[11];        // +0x09..0x13
    uint32_t tile_size;        // +0x14 (octx + 0x5c)
    uint32_t aligned_tile_size;// +0x18 (octx + 0x60)
};

struct htp_ops_context_view {
    uint8_t *                  ctx;       // +0x00 (mdev.count is uint16_t at ctx + 0x71a)
    uint32_t                   op;        // +0x04 (HTP_OP_MUL_MAT_ADD == 8)
    uint8_t                    _pad0[0x40];
    struct htp_mm_kparams_view kparams;   // +0x48
    uint8_t                    _pad1[0xc8 - 0x48 - sizeof(struct htp_mm_kparams_view)];
    const struct htp_tensor *  src[10];   // +0xc8
    const struct htp_tensor *  dsts[4];   // +0xf0
};
_Static_assert(offsetof(struct htp_ops_context_view, op) == 0x04, "octx op");
_Static_assert(offsetof(struct htp_ops_context_view, kparams) + offsetof(struct htp_mm_kparams_view, n_prefetch) == 0x4f, "kparams n_prefetch");
_Static_assert(offsetof(struct htp_ops_context_view, kparams) + offsetof(struct htp_mm_kparams_view, n_weights) == 0x50, "kparams n_weights");
_Static_assert(offsetof(struct htp_ops_context_view, kparams) + offsetof(struct htp_mm_kparams_view, tile_size) == 0x5c, "kparams tile_size");
_Static_assert(offsetof(struct htp_ops_context_view, kparams) + offsetof(struct htp_mm_kparams_view, aligned_tile_size) == 0x60, "kparams aligned_tile_size");
_Static_assert(offsetof(struct htp_ops_context_view, src) == 0xc8, "octx src");
_Static_assert(offsetof(struct htp_ops_context_view, dsts) == 0xf0, "octx dsts");

struct mmid_row_mapping {
    uint32_t i1;
    uint32_t i2;
};

typedef void (*vec_dot_32x1_fn_t)(
    const uint32_t n, void * restrict s,
    const void * restrict vx, const void * restrict vy,
    uint32_t valid_rows, const void * restrict sz, void * store_row);

typedef void (*vec_dot_32x2_fn_t)(
    const uint32_t n, void * restrict s0, void * restrict s1,
    const void * restrict vx, const void * restrict vy0, const void * restrict vy1,
    uint32_t valid_rows, const void * restrict sz0, const void * restrict sz1, void * store_row);

struct htp_mm_context_view {
    const char *                    type;                    // +0x00
    struct htp_ops_context_view *   octx;                    // +0x04
    const struct htp_tensor *       act;                     // +0x08
    const int32_t *                 ids_data;                // +0x0c
    void *                          _fn0[3];                 // +0x10..0x1b
    vec_dot_32x1_fn_t               vec_dot_32x1;            // +0x1c
    vec_dot_32x2_fn_t               vec_dot_32x2;            // +0x20
    void *                          store_row;               // +0x24
    void *                          _fn1[2];                 // +0x28..0x2f
    uint32_t                        src0_nrows_per_hvx;      // +0x30
    uint32_t                        src0_row_start;          // +0x34
    uint32_t                        src0_row_end;            // +0x38
    uint8_t                         _pad0[0xfc - 0x3c];
    const uint32_t *                matrix_row_counts;       // +0xfc
    const struct mmid_row_mapping * matrix_rows;             // +0x100
    uint32_t                        mapping_stride;          // +0x104
    uint8_t *                       vtcm_src0;               // +0x108
    uint8_t *                       vtcm_act;                // +0x10c
    uint8_t *                       vtcm_bias;               // +0x110
    float *                         vtcm_scale;              // +0x114
    uint8_t *                       vtcm_dst;                // +0x118
    uint8_t *                       vtcm_act_raw;            // +0x11c
    uint32_t                        scale_ct_stride;         // +0x120
    uint32_t                        scale_exp_stride;        // +0x124
    float *                         vtcm_scales[4];          // +0x128..0x137
    uint32_t                        scales_ct_stride[4];     // +0x138..0x147
    uint8_t                         _pad1[0x160 - 0x148];
    uint32_t                        vtcm_act_stride;         // +0x160
    uint32_t                        vtcm_act_raw_stride;     // +0x164
    uint32_t                        vtcm_src0_size_per_hvx;  // +0x168
    uint32_t                        vtcm_act_size_per_hvx;   // +0x16c
    uint32_t                        vtcm_dst_size_per_hvx;   // +0x170
};
_Static_assert(offsetof(struct htp_mm_context_view, octx)                   == 0x04,  "mmctx octx");
_Static_assert(offsetof(struct htp_mm_context_view, ids_data)               == 0x0c,  "mmctx ids_data");
_Static_assert(offsetof(struct htp_mm_context_view, vec_dot_32x1)           == 0x1c,  "mmctx vec_dot_32x1");
_Static_assert(offsetof(struct htp_mm_context_view, vec_dot_32x2)           == 0x20,  "mmctx vec_dot_32x2");
_Static_assert(offsetof(struct htp_mm_context_view, store_row)              == 0x24,  "mmctx store_row");
_Static_assert(offsetof(struct htp_mm_context_view, src0_row_start)         == 0x34,  "mmctx src0_row_start");
_Static_assert(offsetof(struct htp_mm_context_view, src0_row_end)           == 0x38,  "mmctx src0_row_end");
_Static_assert(offsetof(struct htp_mm_context_view, matrix_row_counts)      == 0xfc,  "mmctx matrix_row_counts");
_Static_assert(offsetof(struct htp_mm_context_view, matrix_rows)            == 0x100, "mmctx matrix_rows");
_Static_assert(offsetof(struct htp_mm_context_view, mapping_stride)         == 0x104, "mmctx mapping_stride");
_Static_assert(offsetof(struct htp_mm_context_view, vtcm_src0)              == 0x108, "mmctx vtcm_src0");
_Static_assert(offsetof(struct htp_mm_context_view, vtcm_act)               == 0x10c, "mmctx vtcm_act");
_Static_assert(offsetof(struct htp_mm_context_view, vtcm_bias)              == 0x110, "mmctx vtcm_bias");
_Static_assert(offsetof(struct htp_mm_context_view, vtcm_scale)             == 0x114, "mmctx vtcm_scale");
_Static_assert(offsetof(struct htp_mm_context_view, vtcm_dst)               == 0x118, "mmctx vtcm_dst");
_Static_assert(offsetof(struct htp_mm_context_view, scale_ct_stride)        == 0x120, "mmctx scale_ct_stride");
_Static_assert(offsetof(struct htp_mm_context_view, scale_exp_stride)       == 0x124, "mmctx scale_exp_stride");
_Static_assert(offsetof(struct htp_mm_context_view, vtcm_scales)            == 0x128, "mmctx vtcm_scales");
_Static_assert(offsetof(struct htp_mm_context_view, scales_ct_stride)       == 0x138, "mmctx scales_ct_stride");
_Static_assert(offsetof(struct htp_mm_context_view, vtcm_act_stride)        == 0x160, "mmctx vtcm_act_stride");
_Static_assert(offsetof(struct htp_mm_context_view, vtcm_src0_size_per_hvx) == 0x168, "mmctx vtcm_src0_size_per_hvx");
_Static_assert(offsetof(struct htp_mm_context_view, vtcm_dst_size_per_hvx)  == 0x170, "mmctx vtcm_dst_size_per_hvx");

// Existing symbols in libggml-htp-v79.so.orig (hidden -> PC-relative, zero GOT!)
extern void orig_hvx_mm_id_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) __attribute__((visibility("hidden")));
extern void orig_hvx_mv_id_nx_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) __attribute__((visibility("hidden")));
extern void orig_hvx_mm_nx_2d_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) __attribute__((visibility("hidden")));
extern void orig_hvx_mv_2d_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) __attribute__((visibility("hidden")));
extern void orig_store_row_f16_none(void) __attribute__((visibility("hidden")));
extern void orig_store_row_f32_none(void) __attribute__((visibility("hidden")));
extern void orig_store_row_f16_scale(void) __attribute__((visibility("hidden")));
extern void orig_store_row_f32_scale(void) __attribute__((visibility("hidden")));
extern const HVX_Vector orig_argsort_ramp_lut __attribute__((visibility("hidden")));

// ============================================================================
// 0. Fast HVX TOP_K (placed in-place at 0x1584f0 replacing sort256_top_k_hvx!)
//    Replaces 36-stage unrolled 256-elem bitonic sort (19,812 bytes, ~52K cyc)
//    with register-resident HVX iterative tree-vmax + stable tie-break (~1.5K cyc)
// ============================================================================
#ifndef OMIT_TOPK  // top-k replacement (optional; cave-specific)

static inline HVX_Vector hvx_float_to_ord_key(
    HVX_Vector vf, HVX_Vector v_abs_mask, HVX_Vector v_inf, HVX_Vector v_nan_key
) {
    HVX_Vector v_abs      = __builtin_HEXAGON_V6_vand_128B(vf, v_abs_mask);
    HVX_VectorPred q_nan  = __builtin_HEXAGON_V6_vgtw_128B(v_abs, v_inf);
    HVX_Vector v_sign     = __builtin_HEXAGON_V6_vasrw_128B(vf, 31);
    HVX_Vector v_flip     = __builtin_HEXAGON_V6_vlsrw_128B(v_sign, 1);
    HVX_Vector v_key      = __builtin_HEXAGON_V6_vxor_128B(vf, v_flip);
    return __builtin_HEXAGON_V6_vmux_128B(q_nan, v_nan_key, v_key);
}

static inline HVX_Vector hvx_load_ord_vec(
    const HVX_Vector * restrict vvals, uint32_t v, uint32_t n_full, uint32_t rem,
    HVX_Vector r0, HVX_Vector v_abs_mask, HVX_Vector v_inf, HVX_Vector v_nan_key, HVX_Vector v_pad
) {
    if (v < n_full) {
        return hvx_float_to_ord_key(vvals[v], v_abs_mask, v_inf, v_nan_key);
    }
    if (v == n_full && rem != 0u) {
        HVX_VectorPred q_tail = __builtin_HEXAGON_V6_vgtw_128B(__builtin_HEXAGON_V6_lvsplatw_128B((int32_t) rem), r0);
        HVX_Vector vk = hvx_float_to_ord_key(vvals[v], v_abs_mask, v_inf, v_nan_key);
        return __builtin_HEXAGON_V6_vmux_128B(q_tail, vk, v_pad);
    }
    return v_pad;
}

static inline int32_t hvx_hmax32_idx(HVX_Vector mk, HVX_Vector mi) {
    #define HMAX_STEP(SH) do { \
        HVX_Vector rk = __builtin_HEXAGON_V6_vror_128B(mk, (SH)); \
        HVX_Vector ri = __builtin_HEXAGON_V6_vror_128B(mi, (SH)); \
        HVX_VectorPred q_gt  = __builtin_HEXAGON_V6_vgtw_128B(rk, mk); \
        HVX_VectorPred q_eq  = __builtin_HEXAGON_V6_veqw_128B(rk, mk); \
        HVX_VectorPred q_idx = __builtin_HEXAGON_V6_vgtw_128B(mi, ri); \
        HVX_VectorPred q_win = __builtin_HEXAGON_V6_pred_or_128B(q_gt, __builtin_HEXAGON_V6_pred_and_128B(q_eq, q_idx)); \
        mk = __builtin_HEXAGON_V6_vmux_128B(q_win, rk, mk); \
        mi = __builtin_HEXAGON_V6_vmux_128B(q_win, ri, mi); \
    } while (0)
    HMAX_STEP(64);
    HMAX_STEP(32);
    HMAX_STEP(16);
    HMAX_STEP(8);
    HMAX_STEP(4);
    #undef HMAX_STEP
    return __builtin_HEXAGON_V6_extractw_128B(mi, 0);
}

static __attribute__((noinline)) void sort256_top_k_hvx_gt160(
    const HVX_Vector * restrict vvals, int32_t * restrict indices,
    uint32_t n_full, uint32_t rem, uint32_t k,
    HVX_Vector v0, HVX_Vector v1, HVX_Vector v2, HVX_Vector v3, HVX_Vector v4,
    HVX_Vector r0, HVX_Vector v_abs_mask, HVX_Vector v_inf, HVX_Vector v_nan_key, HVX_Vector v_pad
) {
    HVX_Vector v5 = hvx_load_ord_vec(vvals, 5u, n_full, rem, r0, v_abs_mask, v_inf, v_nan_key, v_pad);
    HVX_Vector v6 = hvx_load_ord_vec(vvals, 6u, n_full, rem, r0, v_abs_mask, v_inf, v_nan_key, v_pad);
    HVX_Vector v7 = hvx_load_ord_vec(vvals, 7u, n_full, rem, r0, v_abs_mask, v_inf, v_nan_key, v_pad);
    const HVX_Vector v_step = __builtin_HEXAGON_V6_lvsplatw_128B(32);
    const HVX_Vector r1 = __builtin_HEXAGON_V6_vaddw_128B(r0, v_step);
    const HVX_Vector r2 = __builtin_HEXAGON_V6_vaddw_128B(r1, v_step);
    const HVX_Vector r3 = __builtin_HEXAGON_V6_vaddw_128B(r2, v_step);
    const HVX_Vector r4 = __builtin_HEXAGON_V6_vaddw_128B(r3, v_step);
    const HVX_Vector r5 = __builtin_HEXAGON_V6_vaddw_128B(r4, v_step);
    const HVX_Vector r6 = __builtin_HEXAGON_V6_vaddw_128B(r5, v_step);
    const HVX_Vector r7 = __builtin_HEXAGON_V6_vaddw_128B(r6, v_step);

    // The reference implementation writes ceil(k/32) FULL index vectors (the whole
    // sorted window), so downstream vector readers can observe up to 32 lanes.
    // Match that exactly to stay bit-compatible.
    const uint32_t k_dst = (k + 31u) & ~31u;
    for (uint32_t iter = 0; iter < k_dst; ++iter) {
        HVX_VectorPred q01 = __builtin_HEXAGON_V6_vgtw_128B(v1, v0);
        HVX_Vector m01 = __builtin_HEXAGON_V6_vmux_128B(q01, v1, v0);
        HVX_Vector i01 = __builtin_HEXAGON_V6_vmux_128B(q01, r1, r0);

        HVX_VectorPred q23 = __builtin_HEXAGON_V6_vgtw_128B(v3, v2);
        HVX_Vector m23 = __builtin_HEXAGON_V6_vmux_128B(q23, v3, v2);
        HVX_Vector i23 = __builtin_HEXAGON_V6_vmux_128B(q23, r3, r2);

        HVX_VectorPred q45 = __builtin_HEXAGON_V6_vgtw_128B(v5, v4);
        HVX_Vector m45 = __builtin_HEXAGON_V6_vmux_128B(q45, v5, v4);
        HVX_Vector i45 = __builtin_HEXAGON_V6_vmux_128B(q45, r5, r4);

        HVX_VectorPred q67 = __builtin_HEXAGON_V6_vgtw_128B(v7, v6);
        HVX_Vector m67 = __builtin_HEXAGON_V6_vmux_128B(q67, v7, v6);
        HVX_Vector i67 = __builtin_HEXAGON_V6_vmux_128B(q67, r7, r6);

        HVX_VectorPred q03 = __builtin_HEXAGON_V6_vgtw_128B(m23, m01);
        HVX_Vector m03 = __builtin_HEXAGON_V6_vmux_128B(q03, m23, m01);
        HVX_Vector i03 = __builtin_HEXAGON_V6_vmux_128B(q03, i23, i01);

        HVX_VectorPred q47 = __builtin_HEXAGON_V6_vgtw_128B(m67, m45);
        HVX_Vector m47 = __builtin_HEXAGON_V6_vmux_128B(q47, m67, m45);
        HVX_Vector i47 = __builtin_HEXAGON_V6_vmux_128B(q47, i67, i45);

        HVX_VectorPred q07 = __builtin_HEXAGON_V6_vgtw_128B(m47, m03);
        HVX_Vector mk  = __builtin_HEXAGON_V6_vmux_128B(q07, m47, m03);
        HVX_Vector mi  = __builtin_HEXAGON_V6_vmux_128B(q07, i47, i03);

        int32_t best_idx = hvx_hmax32_idx(mk, mi);
        indices[iter] = best_idx;

        HVX_Vector v_bidx = __builtin_HEXAGON_V6_lvsplatw_128B(best_idx);
        v0 = __builtin_HEXAGON_V6_vmux_128B(__builtin_HEXAGON_V6_veqw_128B(r0, v_bidx), v_pad, v0);
        v1 = __builtin_HEXAGON_V6_vmux_128B(__builtin_HEXAGON_V6_veqw_128B(r1, v_bidx), v_pad, v1);
        v2 = __builtin_HEXAGON_V6_vmux_128B(__builtin_HEXAGON_V6_veqw_128B(r2, v_bidx), v_pad, v2);
        v3 = __builtin_HEXAGON_V6_vmux_128B(__builtin_HEXAGON_V6_veqw_128B(r3, v_bidx), v_pad, v3);
        v4 = __builtin_HEXAGON_V6_vmux_128B(__builtin_HEXAGON_V6_veqw_128B(r4, v_bidx), v_pad, v4);
        v5 = __builtin_HEXAGON_V6_vmux_128B(__builtin_HEXAGON_V6_veqw_128B(r5, v_bidx), v_pad, v5);
        v6 = __builtin_HEXAGON_V6_vmux_128B(__builtin_HEXAGON_V6_veqw_128B(r6, v_bidx), v_pad, v6);
        v7 = __builtin_HEXAGON_V6_vmux_128B(__builtin_HEXAGON_V6_veqw_128B(r7, v_bidx), v_pad, v7);
    }
}

__attribute__((used, visibility("hidden")))
void custom_sort256_top_k_hvx(const float * restrict values, int32_t * restrict indices, uint32_t n, uint32_t k) {
    if (__builtin_expect(n == 0u || k == 0u, 0)) return;
    if (n > 256u) n = 256u;
    if (k > n) k = n;

    const HVX_Vector * restrict vvals = (const HVX_Vector *) values;
    const HVX_Vector v_abs_mask = __builtin_HEXAGON_V6_lvsplatw_128B(0x7fffffff);
    const HVX_Vector v_inf      = __builtin_HEXAGON_V6_lvsplatw_128B(0x7f800000);
    const HVX_Vector v_nan_key  = __builtin_HEXAGON_V6_lvsplatw_128B((int32_t) 0x80000001u);
    const HVX_Vector v_pad      = __builtin_HEXAGON_V6_lvsplatw_128B((int32_t) 0x80000000u);

    const uint32_t n_full = n >> 5;
    const uint32_t rem    = n & 31u;

    const HVX_Vector v_step = __builtin_HEXAGON_V6_lvsplatw_128B(32);
    const HVX_Vector r0 = orig_argsort_ramp_lut;
    const HVX_Vector r1 = __builtin_HEXAGON_V6_vaddw_128B(r0, v_step);
    const HVX_Vector r2 = __builtin_HEXAGON_V6_vaddw_128B(r1, v_step);
    const HVX_Vector r3 = __builtin_HEXAGON_V6_vaddw_128B(r2, v_step);
    const HVX_Vector r4 = __builtin_HEXAGON_V6_vaddw_128B(r3, v_step);

    HVX_Vector v0 = hvx_load_ord_vec(vvals, 0u, n_full, rem, r0, v_abs_mask, v_inf, v_nan_key, v_pad);
    HVX_Vector v1 = hvx_load_ord_vec(vvals, 1u, n_full, rem, r0, v_abs_mask, v_inf, v_nan_key, v_pad);
    HVX_Vector v2 = hvx_load_ord_vec(vvals, 2u, n_full, rem, r0, v_abs_mask, v_inf, v_nan_key, v_pad);
    HVX_Vector v3 = hvx_load_ord_vec(vvals, 3u, n_full, rem, r0, v_abs_mask, v_inf, v_nan_key, v_pad);
    HVX_Vector v4 = hvx_load_ord_vec(vvals, 4u, n_full, rem, r0, v_abs_mask, v_inf, v_nan_key, v_pad);

    if (__builtin_expect(n > 160u, 0)) {
        sort256_top_k_hvx_gt160(vvals, indices, n_full, rem, (k + 31u) & ~31u, v0, v1, v2, v3, v4, r0, v_abs_mask, v_inf, v_nan_key, v_pad);
        return;
    }

    // Fast path for MiniCPM5 (n <= 160, 5 HVX vectors, 100% register-resident, zero stack spills!)
    const uint32_t k_dst = (k + 31u) & ~31u;
    for (uint32_t iter = 0; iter < k_dst; ++iter) {
        HVX_VectorPred q01 = __builtin_HEXAGON_V6_vgtw_128B(v1, v0);
        HVX_Vector m01 = __builtin_HEXAGON_V6_vmux_128B(q01, v1, v0);
        HVX_Vector i01 = __builtin_HEXAGON_V6_vmux_128B(q01, r1, r0);

        HVX_VectorPred q23 = __builtin_HEXAGON_V6_vgtw_128B(v3, v2);
        HVX_Vector m23 = __builtin_HEXAGON_V6_vmux_128B(q23, v3, v2);
        HVX_Vector i23 = __builtin_HEXAGON_V6_vmux_128B(q23, r3, r2);

        HVX_VectorPred q03 = __builtin_HEXAGON_V6_vgtw_128B(m23, m01);
        HVX_Vector m03 = __builtin_HEXAGON_V6_vmux_128B(q03, m23, m01);
        HVX_Vector i03 = __builtin_HEXAGON_V6_vmux_128B(q03, i23, i01);

        HVX_VectorPred q4  = __builtin_HEXAGON_V6_vgtw_128B(v4, m03);
        HVX_Vector mk  = __builtin_HEXAGON_V6_vmux_128B(q4, v4, m03);
        HVX_Vector mi  = __builtin_HEXAGON_V6_vmux_128B(q4, r4, i03);

        int32_t best_idx = hvx_hmax32_idx(mk, mi);
        indices[iter] = best_idx;

        HVX_Vector v_bidx = __builtin_HEXAGON_V6_lvsplatw_128B(best_idx);
        v0 = __builtin_HEXAGON_V6_vmux_128B(__builtin_HEXAGON_V6_veqw_128B(r0, v_bidx), v_pad, v0);
        v1 = __builtin_HEXAGON_V6_vmux_128B(__builtin_HEXAGON_V6_veqw_128B(r1, v_bidx), v_pad, v1);
        v2 = __builtin_HEXAGON_V6_vmux_128B(__builtin_HEXAGON_V6_veqw_128B(r2, v_bidx), v_pad, v2);
        v3 = __builtin_HEXAGON_V6_vmux_128B(__builtin_HEXAGON_V6_veqw_128B(r3, v_bidx), v_pad, v3);
        v4 = __builtin_HEXAGON_V6_vmux_128B(__builtin_HEXAGON_V6_veqw_128B(r4, v_bidx), v_pad, v4);
    }
}

#endif // OMIT_TOPK
// ============================================================================
// Generic safe fallback for the sacrificed sort128_top_k_hvx code cave.
// If anything ever calls sort128_top_k_hvx (ne00 in (64,128], chunk 128) it lands
// here instead of into the matmul blob: correct descending top-k, no HVX.
// ============================================================================
__attribute__((used, visibility("hidden")))
void custom_sort_top_k_fallback(const float * restrict values, int32_t * restrict indices,
                                unsigned int n, unsigned int k) {
    if (n == 0u || k == 0u) return;
    if (k > n) k = n;
    const unsigned int k_dst = (k + 31u) & ~31u;
    for (unsigned int it = 0; it < k_dst; ++it) {
        int32_t best = 0;
        float   bestv = 0.0f;
        int     have  = 0;
        for (unsigned int i = 0; i < n; ++i) {
            int used = 0;
            for (unsigned int j = 0; j < it; ++j) {
                if ((unsigned int) indices[j] == i) { used = 1; break; }
            }
            if (used) continue;
            const float v = values[i];
            if (!have || v > bestv) { bestv = v; best = (int32_t) i; have = 1; }
        }
        indices[it] = best;
    }
}

// ============================================================================
// Shared Hexagon v79 DMA + Utility Helpers
// ============================================================================

static inline void dmlink_asm(void * cur, void * next) {
    asm volatile(" release(%0):at" : : "r"(next) : "memory");
    asm volatile(" dmlink(%0, %1)" : : "r"(cur), "r"(next) : "memory");
}

static inline unsigned int dmpoll_asm(void) {
    unsigned int ret = 0;
    asm volatile(" %0 = dmpoll" : "=r"(ret) : : "memory");
    return ret;
}

static __attribute__((noinline)) void dma_ring_push_2d_fast(
    dma_ring_t * restrict r,
    uint32_t dst,
    uint32_t src,
    uint32_t dst_stride,
    uint32_t src_stride,
    uint32_t row_size,
    uint32_t nrows
) {
    const uint32_t idx = r->push_idx;
    dma_desc_2d_t * restrict desc = &r->desc[idx];

    desc->w[0] = 0u;
    desc->w[1] = (dst_stride & 0x00FFFFFFu) | 0x31000000u;
    desc->w[2] = src;
    desc->w[3] = dst;
    desc->w[4] = 9u;
    desc->w[5] = (row_size & 0x00FFFFFFu) | ((nrows & 0xFFu) << 24);
    desc->w[6] = ((nrows >> 8) & 0xFFu) | ((src_stride & 0x00FFFFFFu) << 8);
    desc->w[7] = 0u;

    r->data[idx].dst = dst;
    r->data[idx].src = src;

    dmlink_asm(r->tail, desc);
    r->tail     = desc;
    r->push_idx = (idx + 1u) & r->idx_mask;
}

static __attribute__((noinline)) dma_data_t dma_ring_pop_fast(dma_ring_t * restrict r) {
    const uint32_t idx = r->pop_idx;
    const dma_data_t d = r->data[idx];
    const volatile uint32_t * w1 = &r->desc[idx].w[1];

    if ((int32_t)(*w1) >= 0) {
        do {
            dmpoll_asm();
        } while ((int32_t)(*w1) >= 0);
    }

    r->pop_idx = (idx + 1u) & r->idx_mask;
    return d;
}

static __attribute__((noinline)) uint32_t udiv32(uint32_t n, uint32_t d, uint32_t * rem_out) {
    if (n < d) {
        if (rem_out) *rem_out = n;
        return 0;
    }
    uint32_t q = 0;
    int shift = __builtin_clz(d) - __builtin_clz(n);
    uint32_t dd = d << shift;
    for (int i = shift; i >= 0; --i) {
        q <<= 1;
        if (n >= dd) {
            n -= dd;
            q |= 1u;
        }
        dd >>= 1;
    }
    if (rem_out) *rem_out = n;
    return q;
}

static inline uint32_t tile_k_shift_for_type(uint32_t t) {
    if (t == 42u) return 6u;
    if (t == 41u) return 7u;
    return 5u;
}

static inline void dma_push_weight_tile(
    dma_ring_t * restrict ring, uint32_t dst_vtcm, uint32_t src_ddr,
    bool is_contig, uint32_t tile_row_stride, uint32_t aligned_tile_size,
    uint32_t tile_size, uint32_t n_k_tiles_w
) {
    if (is_contig) {
        dma_ring_push_2d_fast(ring, dst_vtcm, src_ddr, tile_row_stride, tile_row_stride, tile_row_stride, 1u);
    } else {
        dma_ring_push_2d_fast(ring, dst_vtcm, src_ddr, aligned_tile_size, tile_size, tile_size, n_k_tiles_w);
    }
}

static inline void dma_flush_chunk(
    dma_ring_t * restrict ring,
    uint32_t dst_row_base, uint32_t vtcm_dst_lo,
    uint32_t chunk_start_slot, uint32_t tile_dst_bytes,
    uint32_t chunk_ct_start, uint32_t chunk_tiles,
    uint32_t ne0, uint32_t dst_elem_shift
) {
    const uint32_t first_row = chunk_ct_start << 5;
    uint32_t end_row = first_row + (chunk_tiles << 5);
    if (end_row > ne0) end_row = ne0;
    if (end_row > first_row) {
        const uint32_t bytes = (end_row - first_row) << dst_elem_shift;
        dma_ring_push_2d_fast(ring, dst_row_base + (first_row << dst_elem_shift),
                              vtcm_dst_lo + chunk_start_slot * tile_dst_bytes,
                              bytes, bytes, bytes, 1u);
    }
}

// ============================================================================
// Unified Continuous MoE Streaming Engine (ids->ne[1] == 1)
// ============================================================================

typedef struct {
    dma_ring_t *      ring;
    const int32_t *   ids_data;
    uint8_t *         vtcm_src0_ptr;
    uint8_t *         vtcm_dst_ptr;
    uint32_t          vtcm_dst_sz;
    const uint8_t *   act_data;
    const float *     vtcm_scale;
    vec_dot_32x1_fn_t vec_dot;
    void *            store_row;

    uint32_t          src_bases[2];
    uint32_t          src_nb02[2];
    uint32_t          dst_bases[2];
    uint32_t          dst_nb1[2];

    uint32_t          nx_shift;          // 0 for MoE down (1 weight), 1 for MoE gate+up (2 weights)
    uint32_t          n_prefetch;
    uint32_t          tile_size;
    uint32_t          aligned_tile_size;
    uint32_t          n_k_tiles_w;
    uint32_t          tile_row_stride;
    uint32_t          vtcm_row_stride;
    uint32_t          dst_elem_shift;    // 1=F16, 2=F32
    uint32_t          ne0;
    uint32_t          ne10;
    uint32_t          ne11;              // 1 for gate+up; 16 for MoE down
    uint32_t          act_stride;
    uint32_t          scale_ct_stride;
    uint32_t          scale_exp_stride;
    uint32_t          n_aids;
    uint32_t          ct_base;
    uint32_t          ct_limit;
    uint32_t          nth;
    uint32_t          ith;
} moe_stream_cfg_t;

static __attribute__((noinline)) void run_moe_tiled_stream(const moe_stream_cfg_t * restrict c) {
    const uint32_t ct_base  = c->ct_base;
    const uint32_t ct_limit = c->ct_limit;
    const uint32_t n_ct     = ct_limit - ct_base;
    const uint32_t nx_shift = c->nx_shift;
    const uint32_t n_groups = c->n_aids << nx_shift;

    const uint32_t total_items = n_groups * n_ct;
    const uint32_t item_start  = udiv32(total_items * c->ith, c->nth, NULL);
    const uint32_t item_end    = udiv32(total_items * (c->ith + 1u), c->nth, NULL);
    if (item_start >= item_end) return;

    uint32_t start_ct_rel = 0;
    const uint32_t start_grp = udiv32(item_start, n_ct, &start_ct_rel);
    const uint32_t start_ct  = ct_base + start_ct_rel;
    const uint32_t total_rem = item_end - item_start;

    dma_ring_t * restrict ring = c->ring;
    const int32_t * restrict ids_data = c->ids_data;

    const uint32_t dst_elem_shift = c->dst_elem_shift;
    const uint32_t tile_dst_bytes = 32u << dst_elem_shift;
    const uint32_t ring_slots     = c->vtcm_dst_sz >> (5u + dst_elem_shift);
    const uint32_t vtcm_dst_lo    = (uint32_t)(uintptr_t) c->vtcm_dst_ptr;
    const uint32_t vtcm_dst_hi    = vtcm_dst_lo + c->vtcm_dst_sz;

    const uint32_t tile_size         = c->tile_size;
    const uint32_t aligned_tile_size = c->aligned_tile_size;
    const uint32_t n_k_tiles_w       = c->n_k_tiles_w;
    const uint32_t tile_row_stride   = c->tile_row_stride;
    const uint32_t vtcm_row_stride   = c->vtcm_row_stride;
    const bool     is_contig         = (aligned_tile_size == tile_size);

    uint32_t push_grp = start_grp, push_ct = start_ct, push_rem = total_rem;
    uint32_t comp_grp = start_grp, comp_ct = start_ct, comp_rem = total_rem;

    uint32_t in_flight_reads = 0;
    uint32_t buf_addr = (uint32_t)(uintptr_t) c->vtcm_src0_ptr;
    for (uint32_t d = 0; d < c->n_prefetch; ++d) {
        while (push_rem > 0u && ids_data[push_grp >> nx_shift] < 0) {
            const uint32_t skip = ct_limit - push_ct;
            if (skip >= push_rem) { push_rem = 0u; break; }
            push_rem -= skip; push_grp++; push_ct = ct_base;
        }
        if (push_rem == 0u) break;

        const uint32_t peid = (uint32_t) ids_data[push_grp >> nx_shift];
        const uint32_t pp   = nx_shift ? (push_grp & 1u) : 0u;
        const uint32_t src_addr = c->src_bases[pp] + peid * c->src_nb02[pp] + push_ct * tile_row_stride;
        dma_push_weight_tile(ring, buf_addr, src_addr, is_contig, tile_row_stride, aligned_tile_size, tile_size, n_k_tiles_w);
        buf_addr += vtcm_row_stride;
        in_flight_reads++;
        push_rem--;
        if (++push_ct == ct_limit) { push_ct = ct_base; push_grp++; }
    }

    uint32_t slot = 0u, chunk_start_slot = 0u, chunk_ct_start = 0u, chunk_tiles = 0u;
    uint32_t chunk_dst_row_base = 0u;
    uint32_t cached_grp = 0xFFFFFFFFu;
    const uint8_t * act_col = c->act_data;
    const float * exp_scale = NULL;

    const uint32_t ne0 = c->ne0;
    const uint32_t ne10 = c->ne10;
    const uint32_t ne11 = c->ne11;
    const vec_dot_32x1_fn_t vec_dot = c->vec_dot;
    void * const store_row = c->store_row;

    while (in_flight_reads > 0u) {
        while (comp_rem > 0u && ids_data[comp_grp >> nx_shift] < 0) {
            const uint32_t skip = ct_limit - comp_ct;
            if (skip >= comp_rem) { comp_rem = 0u; break; }
            comp_rem -= skip; comp_grp++; comp_ct = ct_base;
        }

        dma_data_t d;
        do {
            d = dma_ring_pop_fast(ring);
        } while (d.src >= vtcm_dst_lo && d.src < vtcm_dst_hi);
        in_flight_reads--;
        const uint32_t w_tile_addr = d.dst;

        if (comp_grp != cached_grp) {
            if (chunk_tiles > 0u) {
                dma_flush_chunk(ring, chunk_dst_row_base, vtcm_dst_lo, chunk_start_slot, tile_dst_bytes,
                                chunk_ct_start, chunk_tiles, ne0, dst_elem_shift);
                chunk_tiles = 0u;
            }
            cached_grp = comp_grp;
            const uint32_t ie1 = comp_grp >> nx_shift;
            const uint32_t eid = (uint32_t) ids_data[ie1];
            uint32_t ir1 = 0u;
            if (ne11 > 1u) {
                ir1 = ie1;
                if (ir1 >= ne11) udiv32(ir1, ne11, &ir1);
            }
            act_col   = c->act_data + ir1 * c->act_stride;
            exp_scale = c->vtcm_scale ? (c->vtcm_scale + (size_t) eid * c->scale_exp_stride) : NULL;
        }

        if (chunk_tiles == 0u) {
            const uint32_t ie1 = comp_grp >> nx_shift;
            const uint32_t cp  = nx_shift ? (comp_grp & 1u) : 0u;
            chunk_start_slot   = slot;
            chunk_ct_start     = comp_ct;
            chunk_dst_row_base = c->dst_bases[cp] + ie1 * c->dst_nb1[cp];
        }

        const float * w_scale_ptr = exp_scale ? (exp_scale + (size_t) comp_ct * c->scale_ct_stride) : NULL;
        int valid_rows = (int) ne0 - (int)(comp_ct << 5);
        if (valid_rows > 32) valid_rows = 32;
        if (valid_rows < 0)  valid_rows = 0;

        vec_dot(ne10, c->vtcm_dst_ptr + slot * tile_dst_bytes,
                (const void *)(uintptr_t) w_tile_addr, act_col, (uint32_t) valid_rows, w_scale_ptr, store_row);

        while (push_rem > 0u && ids_data[push_grp >> nx_shift] < 0) {
            const uint32_t skip = ct_limit - push_ct;
            if (skip >= push_rem) { push_rem = 0u; break; }
            push_rem -= skip; push_grp++; push_ct = ct_base;
        }
        if (push_rem > 0u) {
            const uint32_t peid = (uint32_t) ids_data[push_grp >> nx_shift];
            const uint32_t pp   = nx_shift ? (push_grp & 1u) : 0u;
            const uint32_t src_addr = c->src_bases[pp] + peid * c->src_nb02[pp] + push_ct * tile_row_stride;
            dma_push_weight_tile(ring, w_tile_addr, src_addr, is_contig, tile_row_stride, aligned_tile_size, tile_size, n_k_tiles_w);
            in_flight_reads++;
            push_rem--;
            if (++push_ct == ct_limit) { push_ct = ct_base; push_grp++; }
        }

        slot++;
        chunk_tiles++;
        if (chunk_tiles == 8u || slot == ring_slots) {
            dma_flush_chunk(ring, chunk_dst_row_base, vtcm_dst_lo, chunk_start_slot, tile_dst_bytes,
                            chunk_ct_start, chunk_tiles, ne0, dst_elem_shift);
            chunk_tiles = 0u;
            if (slot == ring_slots) slot = 0u;
        }

        comp_rem--;
        if (++comp_ct == ct_limit) { comp_ct = ct_base; comp_grp++; }
    }

    if (chunk_tiles > 0u) {
        dma_flush_chunk(ring, chunk_dst_row_base, vtcm_dst_lo, chunk_start_slot, tile_dst_bytes,
                        chunk_ct_start, chunk_tiles, ne0, dst_elem_shift);
    }
    while (ring->push_idx != ring->pop_idx) {
        dma_ring_pop_fast(ring);
    }
}

// ============================================================================
// 1. Custom MoE Down Entry (hooked at 0x92310 in hvx_mm_matmul_id)
//    - ids->ne[1] == 1: continuous flattened 1-token stream
//    - ids->ne[1] == 2..4: continuous pipelined DSpark multi-token verification
//      with vec_dot_32x2 + async scatter writes + cross-expert DMA prefetch!
// ============================================================================

static __attribute__((noinline)) bool run_moe_id_batched_stream(
    const htp_thread_t * th, unsigned int nth, unsigned int ith,
    struct htp_mm_context_view * restrict mmctx
) {
    struct htp_ops_context_view * restrict octx = mmctx->octx;
    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = octx->src[1];
    const struct htp_tensor * restrict dst  = octx->dsts[0];

    const uint32_t n_as = src0->ne[2];
    if (n_as == 0u || n_as > 256u || mmctx->vec_dot_32x2 == NULL) return false;

    const uint32_t * restrict counts = mmctx->matrix_row_counts;
    const struct mmid_row_mapping * restrict rows_base = mmctx->matrix_rows;
    if (!counts || !rows_base) return false;

    uint16_t active_a[256];
    uint32_t n_active = 0u;
    uint32_t max_cne1 = 0u;
    for (uint32_t a = 0; a < n_as; ++a) {
        const uint32_t c = counts[a];
        if (c > 0u) {
            if (c > max_cne1) max_cne1 = c;
            active_a[n_active++] = (uint16_t) a;
        }
    }
    if (n_active == 0u) return true;
    if (max_cne1 > 4u) return false;

    const uint32_t row_start = mmctx->src0_row_start;
    const uint32_t row_end   = mmctx->src0_row_end;
    if (row_start >= row_end) return true;

    const uint32_t n_prefetch        = octx->kparams.n_prefetch;
    const uint32_t tile_size         = octx->kparams.tile_size;
    const uint32_t aligned_tile_size = octx->kparams.aligned_tile_size;
    const uint32_t dst_elem_shift    = (dst->type == 1u) ? 1u : 2u;
    const uint32_t tile_dst_bytes    = 32u << dst_elem_shift;
    const uint32_t n_k_tiles_w       = src0->ne[0] >> tile_k_shift_for_type(src0->type);
    const uint32_t tile_row_stride   = n_k_tiles_w * tile_size;
    const uint32_t vtcm_row_stride   = n_k_tiles_w * aligned_tile_size;
    const uint32_t vtcm_dst_sz       = mmctx->vtcm_dst_size_per_hvx;
    const uint32_t vtcm_src0_sz      = mmctx->vtcm_src0_size_per_hvx;
    const uint32_t ne0               = dst->ne[0];
    const uint32_t ring_slots        = vtcm_dst_sz >> (5u + dst_elem_shift);

    if (n_prefetch < 2u || n_prefetch > 16u || n_k_tiles_w == 0u || ne0 == 0u ||
        tile_row_stride > 0x00FFFFFFu || vtcm_src0_sz < n_prefetch * vtcm_row_stride) {
        return false;
    }

    // Ensure (eff_prefetch + 2) * max_cne1 <= ring_slots so circular slots never collide
    const uint32_t max_pf_slots = udiv32(ring_slots, max_cne1, NULL);
    if (max_pf_slots < 4u) return false;
    uint32_t eff_prefetch = max_pf_slots - 2u;
    if (eff_prefetch > n_prefetch) eff_prefetch = n_prefetch;

    const uint32_t ct_base  = row_start >> 5;
    const uint32_t ct_limit = (row_end + 31u) >> 5;
    if (ct_limit <= ct_base) return true;
    const uint32_t n_ct = ct_limit - ct_base;

    const uint32_t total_items = n_active * n_ct;
    const uint32_t item_start  = udiv32(total_items * ith, nth, NULL);
    const uint32_t item_end    = udiv32(total_items * (ith + 1u), nth, NULL);
    if (item_start >= item_end) return true;

    uint32_t start_ct_rel = 0u;
    const uint32_t start_ai  = udiv32(item_start, n_ct, &start_ct_rel);
    const uint32_t start_ct  = ct_base + start_ct_rel;
    const uint32_t total_rem = item_end - item_start;

    dma_ring_t * restrict ring = th->dma_q->ring0;
    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + vtcm_src0_sz * ith;
    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + vtcm_dst_sz  * ith;
    const uint32_t vtcm_dst_lo = (uint32_t)(uintptr_t) vtcm_dst_ptr;
    const uint32_t vtcm_dst_hi = vtcm_dst_lo + vtcm_dst_sz;

    const uint32_t src_base = (uint32_t) src0->data;
    const uint32_t src_nb02 = src0->nb[2];
    const uint32_t dst_base = (uint32_t) dst->data;
    const uint32_t dst_nb1  = dst->nb[1];
    const uint32_t dst_nb2  = dst->nb[2];
    const uint32_t ne10     = act->ne[0];
    const uint32_t ne11     = act->ne[1];
    const uint32_t act_stride       = mmctx->vtcm_act_stride;
    const uint32_t mapping_stride   = mmctx->mapping_stride;
    const uint32_t scale_ct_stride  = mmctx->scale_ct_stride;
    const uint32_t scale_exp_stride = mmctx->scale_exp_stride;
    const uint8_t * restrict act_data = mmctx->vtcm_act;
    const float * restrict vtcm_scale = mmctx->vtcm_scale;
    const vec_dot_32x1_fn_t vec_dot1  = mmctx->vec_dot_32x1;
    const vec_dot_32x2_fn_t vec_dot2  = mmctx->vec_dot_32x2;
    void * const store_row            = mmctx->store_row;
    const bool is_contig              = (aligned_tile_size == tile_size);

    uint32_t push_ai = start_ai, push_ct = start_ct, push_rem = total_rem;
    uint32_t comp_ai = start_ai, comp_ct = start_ct;

    // 1. Prime continuous DMA read pipeline across all active experts
    uint32_t in_flight_reads = 0u;
    uint32_t buf_addr = (uint32_t)(uintptr_t) vtcm_src0_ptr;
    for (uint32_t d = 0; d < eff_prefetch && push_rem > 0u; ++d) {
        const uint32_t pa = active_a[push_ai];
        const uint32_t src_addr = src_base + pa * src_nb02 + push_ct * tile_row_stride;
        dma_push_weight_tile(ring, buf_addr, src_addr, is_contig, tile_row_stride, aligned_tile_size, tile_size, n_k_tiles_w);
        buf_addr += vtcm_row_stride;
        in_flight_reads++;
        push_rem--;
        if (++push_ct == ct_limit) { push_ct = ct_base; push_ai++; }
    }

    // 2. Steady-state compute (using vec_dot_32x2!) + prefetch + async scatter writes
    uint32_t slot = 0u;
    while (in_flight_reads > 0u) {
        dma_data_t d;
        do {
            d = dma_ring_pop_fast(ring);
        } while (d.src >= vtcm_dst_lo && d.src < vtcm_dst_hi);
        in_flight_reads--;
        const uint32_t w_tile_addr = d.dst;

        const uint32_t cur_a = active_a[comp_ai];
        const uint32_t cne1  = counts[cur_a];
        const struct mmid_row_mapping * restrict rmap = rows_base + cur_a * mapping_stride;
        const float * w_scale_ptr = vtcm_scale
            ? (vtcm_scale + (size_t) cur_a * scale_exp_stride + (size_t) comp_ct * scale_ct_stride)
            : NULL;

        int valid_rows = (int) ne0 - (int)(comp_ct << 5);
        if (valid_rows > 32) valid_rows = 32;
        if (valid_rows < 0)  valid_rows = 0;

        uint32_t out_slots[4];
        for (uint32_t r = 0; r < cne1; ++r) {
            out_slots[r] = slot;
            if (++slot == ring_slots) slot = 0u;
        }

        uint32_t r = 0u;
        for (; r + 1u < cne1; r += 2u) {
            const uint32_t rm1_0 = rmap[r].i1,      rm2_0 = rmap[r].i2;
            const uint32_t rm1_1 = rmap[r + 1u].i1, rm2_1 = rmap[r + 1u].i2;
            uint32_t ir1_0 = rm1_0; if (ir1_0 >= ne11) udiv32(ir1_0, ne11, &ir1_0);
            uint32_t ir1_1 = rm1_1; if (ir1_1 >= ne11) udiv32(ir1_1, ne11, &ir1_1);
            const uint8_t * act0 = act_data + (ir1_0 + rm2_0 * ne11) * act_stride;
            const uint8_t * act1 = act_data + (ir1_1 + rm2_1 * ne11) * act_stride;
            vec_dot2(ne10,
                     vtcm_dst_ptr + out_slots[r] * tile_dst_bytes,
                     vtcm_dst_ptr + out_slots[r + 1u] * tile_dst_bytes,
                     (const void *)(uintptr_t) w_tile_addr, act0, act1,
                     (uint32_t) valid_rows, w_scale_ptr, w_scale_ptr, store_row);
        }
        if (r < cne1) {
            const uint32_t rm1 = rmap[r].i1, rm2 = rmap[r].i2;
            uint32_t ir1 = rm1; if (ir1 >= ne11) udiv32(ir1, ne11, &ir1);
            const uint8_t * act_col = act_data + (ir1 + rm2 * ne11) * act_stride;
            vec_dot1(ne10, vtcm_dst_ptr + out_slots[r] * tile_dst_bytes,
                     (const void *)(uintptr_t) w_tile_addr, act_col,
                     (uint32_t) valid_rows, w_scale_ptr, store_row);
        }

        // Immediately recycle w_tile_addr for next prefetched tile
        if (push_rem > 0u) {
            const uint32_t pa = active_a[push_ai];
            const uint32_t src_addr = src_base + pa * src_nb02 + push_ct * tile_row_stride;
            dma_push_weight_tile(ring, w_tile_addr, src_addr, is_contig, tile_row_stride, aligned_tile_size, tile_size, n_k_tiles_w);
            in_flight_reads++;
            push_rem--;
            if (++push_ct == ct_limit) { push_ct = ct_base; push_ai++; }
        }

        // Emit async scatter writes (NO dma_queue_flush!)
        if (valid_rows > 0) {
            const uint32_t ct_dst_off = (comp_ct << 5) << dst_elem_shift;
            const uint32_t row_bytes  = (uint32_t) valid_rows << dst_elem_shift;
            for (uint32_t j = 0; j < cne1; ++j) {
                const uint32_t dst_addr = dst_base + rmap[j].i1 * dst_nb1 + rmap[j].i2 * dst_nb2 + ct_dst_off;
                dma_ring_push_2d_fast(ring, dst_addr, vtcm_dst_lo + out_slots[j] * tile_dst_bytes,
                                      row_bytes, row_bytes, row_bytes, 1u);
            }
        }

        if (++comp_ct == ct_limit) { comp_ct = ct_base; comp_ai++; }
    }

    while (ring->push_idx != ring->pop_idx) {
        dma_ring_pop_fast(ring);
    }
    return true;
}

__attribute__((used, visibility("hidden")))
void custom_hvx_mm_id_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_mm_context_view * restrict mmctx = (struct htp_mm_context_view *) data;
    struct htp_ops_context_view * restrict octx = mmctx->octx;

    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = octx->src[1];
    const struct htp_tensor * restrict ids  = octx->src[2];
    const struct htp_tensor * restrict dst  = octx->dsts[0];

    if (__builtin_expect(nth == 0u, 0)) {
        orig_hvx_mm_id_tiled(th, nth, ith, data);
        return;
    }

    // DSpark multi-token verification fast path (ids->ne[1] == 2..4)
    if (ids->ne[1] >= 2u && ids->ne[1] <= 4u) {
        if (!run_moe_id_batched_stream(th, nth, ith, mmctx)) {
            orig_hvx_mm_id_tiled(th, nth, ith, data);
        }
        return;
    }

    if (__builtin_expect(ids->ne[1] != 1u, 0)) {
        orig_hvx_mm_id_tiled(th, nth, ith, data);
        return;
    }

    const uint32_t row_start = mmctx->src0_row_start;
    const uint32_t row_end   = mmctx->src0_row_end;
    if (row_start >= row_end) return;

    const uint32_t n_prefetch        = octx->kparams.n_prefetch;
    const uint32_t tile_size         = octx->kparams.tile_size;
    const uint32_t aligned_tile_size = octx->kparams.aligned_tile_size;
    const uint32_t dst_elem_shift    = (dst->type == 1u) ? 1u : 2u;
    const uint32_t n_k_tiles_w       = src0->ne[0] >> tile_k_shift_for_type(src0->type);
    const uint32_t tile_row_stride   = n_k_tiles_w * tile_size;
    const uint32_t vtcm_row_stride   = n_k_tiles_w * aligned_tile_size;
    const uint32_t vtcm_dst_sz       = mmctx->vtcm_dst_size_per_hvx;
    const uint32_t vtcm_src0_sz      = mmctx->vtcm_src0_size_per_hvx;
    const uint32_t n_aids            = ids->ne[0];
    const uint32_t ne0               = dst->ne[0];
    const uint32_t ring_slots        = vtcm_dst_sz >> (5u + dst_elem_shift);

    if (__builtin_expect(
            n_prefetch < 2u || n_prefetch > 16u ||
            n_k_tiles_w == 0u || n_aids == 0u || ne0 == 0u ||
            tile_row_stride > 0x00FFFFFFu ||
            ring_slots < (n_prefetch + 9u) ||
            vtcm_src0_sz < n_prefetch * vtcm_row_stride, 0)) {
        orig_hvx_mm_id_tiled(th, nth, ith, data);
        return;
    }

    const uint32_t ct_base  = row_start >> 5;
    const uint32_t ct_limit = (row_end + 31u) >> 5;
    if (ct_limit <= ct_base) return;

    moe_stream_cfg_t cfg;
    cfg.ring              = th->dma_q->ring0;
    cfg.ids_data          = mmctx->ids_data;
    cfg.vtcm_src0_ptr     = mmctx->vtcm_src0 + vtcm_src0_sz * ith;
    cfg.vtcm_dst_ptr      = mmctx->vtcm_dst  + vtcm_dst_sz  * ith;
    cfg.vtcm_dst_sz       = vtcm_dst_sz;
    cfg.act_data          = mmctx->vtcm_act;
    cfg.vtcm_scale        = mmctx->vtcm_scale;
    cfg.vec_dot           = mmctx->vec_dot_32x1;
    cfg.store_row         = mmctx->store_row;
    cfg.src_bases[0]      = (uint32_t) src0->data;
    cfg.src_bases[1]      = 0u;
    cfg.src_nb02[0]       = src0->nb[2];
    cfg.src_nb02[1]       = 0u;
    cfg.dst_bases[0]      = (uint32_t) dst->data;
    cfg.dst_bases[1]      = 0u;
    cfg.dst_nb1[0]        = dst->nb[1];
    cfg.dst_nb1[1]        = 0u;
    cfg.nx_shift          = 0u;
    cfg.n_prefetch        = n_prefetch;
    cfg.tile_size         = tile_size;
    cfg.aligned_tile_size = aligned_tile_size;
    cfg.n_k_tiles_w       = n_k_tiles_w;
    cfg.tile_row_stride   = tile_row_stride;
    cfg.vtcm_row_stride   = vtcm_row_stride;
    cfg.dst_elem_shift    = dst_elem_shift;
    cfg.ne0               = ne0;
    cfg.ne10              = act->ne[0];
    cfg.ne11              = act->ne[1];
    cfg.act_stride        = mmctx->vtcm_act_stride;
    cfg.scale_ct_stride   = mmctx->scale_ct_stride;
    cfg.scale_exp_stride  = mmctx->scale_exp_stride;
    cfg.n_aids            = n_aids;
    cfg.ct_base           = ct_base;
    cfg.ct_limit          = ct_limit;
    cfg.nth               = nth;
    cfg.ith               = ith;

    run_moe_tiled_stream(&cfg);
}

// ============================================================================
// 2. Custom MoE Gate+Up Entry (hooked at 0x93654 in hvx_mm_matmul_id_nx)
// ============================================================================

__attribute__((used, visibility("hidden")))
void custom_hvx_mv_id_nx_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_mm_context_view * restrict mmctx = (struct htp_mm_context_view *) data;
    struct htp_ops_context_view * restrict octx = mmctx->octx;

    const uint32_t n_weights = octx->kparams.n_weights;
    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict src1 = octx->src[1];
    const struct htp_tensor * restrict act  = octx->src[2];
    const struct htp_tensor * restrict ids  = octx->src[3];
    const struct htp_tensor * restrict dst0 = octx->dsts[0];
    const struct htp_tensor * restrict dst1 = octx->dsts[1];

    const uint16_t mdev_count = *(const uint16_t *)(octx->ctx + 0x71a);

    if (__builtin_expect(
            n_weights != 2u || nth == 0u || mdev_count > 1u ||
            !src0 || !src1 || !act || !ids || !dst0 || !dst1 ||
            mmctx->vtcm_scales[0] != NULL || mmctx->vtcm_scales[1] != NULL ||
            src0->ne[0] != src1->ne[0] || src0->ne[1] != src1->ne[1] || src0->type != src1->type ||
            dst0->ne[0] != dst1->ne[0] || dst0->type != dst1->type, 0)) {
        orig_hvx_mv_id_nx_tiled(th, nth, ith, data);
        return;
    }

    const uint32_t n_prefetch        = octx->kparams.n_prefetch;
    const uint32_t tile_size         = octx->kparams.tile_size;
    const uint32_t aligned_tile_size = octx->kparams.aligned_tile_size;
    const uint32_t dst_elem_shift    = (dst0->type == 1u) ? 1u : 2u;
    const uint32_t n_k_tiles_w       = src0->ne[0] >> tile_k_shift_for_type(src0->type);
    const uint32_t tile_row_stride   = n_k_tiles_w * tile_size;
    const uint32_t vtcm_row_stride   = n_k_tiles_w * aligned_tile_size;
    const uint32_t vtcm_dst_sz       = mmctx->vtcm_dst_size_per_hvx;
    const uint32_t vtcm_src0_sz      = mmctx->vtcm_src0_size_per_hvx;
    const uint32_t n_aids            = ids->ne[0];
    const uint32_t ne0               = dst0->ne[0];
    const uint32_t ct_limit          = (src0->ne[1] + 31u) >> 5;
    const uint32_t ring_slots        = vtcm_dst_sz >> (5u + dst_elem_shift);

    if (__builtin_expect(
            n_prefetch < 2u || n_prefetch > 16u ||
            n_k_tiles_w == 0u || n_aids == 0u || ne0 == 0u || ct_limit == 0u ||
            tile_row_stride > 0x00FFFFFFu ||
            ring_slots < (n_prefetch + 9u) ||
            vtcm_src0_sz < n_prefetch * vtcm_row_stride, 0)) {
        orig_hvx_mv_id_nx_tiled(th, nth, ith, data);
        return;
    }

    moe_stream_cfg_t cfg;
    cfg.ring              = th->dma_q->ring0;
    cfg.ids_data          = mmctx->ids_data;
    cfg.vtcm_src0_ptr     = mmctx->vtcm_src0 + vtcm_src0_sz * ith;
    cfg.vtcm_dst_ptr      = mmctx->vtcm_dst  + vtcm_dst_sz  * ith;
    cfg.vtcm_dst_sz       = vtcm_dst_sz;
    cfg.act_data          = mmctx->vtcm_act;
    cfg.vtcm_scale        = NULL;
    cfg.vec_dot           = mmctx->vec_dot_32x1;
    cfg.store_row         = (dst0->type == 1u) ? (void *) orig_store_row_f16_none : (void *) orig_store_row_f32_none;
    cfg.src_bases[0]      = (uint32_t) src0->data;
    cfg.src_bases[1]      = (uint32_t) src1->data;
    cfg.src_nb02[0]       = src0->nb[2];
    cfg.src_nb02[1]       = src1->nb[2];
    cfg.dst_bases[0]      = (uint32_t) dst0->data;
    cfg.dst_bases[1]      = (uint32_t) dst1->data;
    cfg.dst_nb1[0]        = dst0->nb[1];
    cfg.dst_nb1[1]        = dst1->nb[1];
    cfg.nx_shift          = 1u;
    cfg.n_prefetch        = n_prefetch;
    cfg.tile_size         = tile_size;
    cfg.aligned_tile_size = aligned_tile_size;
    cfg.n_k_tiles_w       = n_k_tiles_w;
    cfg.tile_row_stride   = tile_row_stride;
    cfg.vtcm_row_stride   = vtcm_row_stride;
    cfg.dst_elem_shift    = dst_elem_shift;
    cfg.ne0               = ne0;
    cfg.ne10              = act->ne[0];
    cfg.ne11              = 1u;
    cfg.act_stride        = 0u;
    cfg.scale_ct_stride   = 0u;
    cfg.scale_exp_stride  = 0u;
    cfg.n_aids            = n_aids;
    cfg.ct_base           = 0u;
    cfg.ct_limit          = ct_limit;
    cfg.nth               = nth;
    cfg.ith               = ith;

    run_moe_tiled_stream(&cfg);
}

// ============================================================================
// 3. Continuous Flattened hvx_mm_nx_2d_tiled (hooked at 0x95084 in hvx_mm_matmul_nx)
//    Used by shexp_gate_up (2w), attn_QKG_proj (3w), attn_QKVG_proj (4w), blk0_gate_up (2w)
//    Eliminates inter-weight DMA drain + dma_sync_write + cumulative thread imbalance!
// ============================================================================

__attribute__((used, visibility("hidden")))
void custom_hvx_mm_nx_2d_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_mm_context_view * restrict mmctx = (struct htp_mm_context_view *) data;
    struct htp_ops_context_view * restrict octx = mmctx->octx;

    const uint32_t n_weights = octx->kparams.n_weights;
    if (__builtin_expect(n_weights == 0u || n_weights > 4u || nth == 0u, 0)) {
        orig_hvx_mm_nx_2d_tiled(th, nth, ith, data);
        return;
    }

    const struct htp_tensor * restrict act = octx->src[n_weights];
    const uint32_t act_nrows = act->ne[1] * act->ne[2] * act->ne[3];
    const uint16_t mdev_count = *(const uint16_t *)(octx->ctx + 0x71a);
    if (__builtin_expect(act_nrows != 1u || mdev_count > 1u, 0)) {
        orig_hvx_mm_nx_2d_tiled(th, nth, ith, data);
        return;
    }

    uint32_t w_src_base[4];
    uint32_t w_dst_base[4];
    uint32_t w_dst_ne0[4];
    uint32_t w_ct_cnt[4];
    const float * w_scale_base[4];
    uint32_t w_scale_stride[4];
    void * w_store_row[4];

    uint32_t nw = 0u;
    uint32_t total_items = 0u;
    uint32_t ref_ne00 = 0u, ref_wtype = 0u, ref_dtype = 0u;

    for (uint32_t widx = 0; widx < n_weights; ++widx) {
        const struct htp_tensor * restrict sw = octx->src[widx];
        const struct htp_tensor * restrict dt = octx->dsts[widx];
        if (!sw || !dt) continue;
        if (nw == 0u) {
            ref_ne00  = sw->ne[0];
            ref_wtype = sw->type;
            ref_dtype = dt->type;
        } else if (sw->ne[0] != ref_ne00 || sw->type != ref_wtype || dt->type != ref_dtype) {
            orig_hvx_mm_nx_2d_tiled(th, nth, ith, data);
            return;
        }
        const uint32_t ct_cnt = (sw->ne[1] + 31u) >> 5;
        if (ct_cnt == 0u) continue;
        w_src_base[nw]     = (uint32_t) sw->data;
        w_dst_base[nw]     = (uint32_t) dt->data;
        w_dst_ne0[nw]      = dt->ne[0];
        w_ct_cnt[nw]       = ct_cnt;
        w_scale_base[nw]   = mmctx->vtcm_scales[widx];
        w_scale_stride[nw] = mmctx->scales_ct_stride[widx];
        if (w_scale_base[nw]) {
            w_store_row[nw] = (ref_dtype == 1u) ? (void *) orig_store_row_f16_scale : (void *) orig_store_row_f32_scale;
        } else {
            w_store_row[nw] = (ref_dtype == 1u) ? (void *) orig_store_row_f16_none : (void *) orig_store_row_f32_none;
        }
        total_items += ct_cnt;
        nw++;
    }
    if (nw == 0u || total_items == 0u) return;

    const uint32_t n_prefetch        = octx->kparams.n_prefetch;
    const uint32_t tile_size         = octx->kparams.tile_size;
    const uint32_t aligned_tile_size = octx->kparams.aligned_tile_size;
    const uint32_t dst_elem_shift    = (ref_dtype == 1u) ? 1u : 2u;
    const uint32_t tile_dst_bytes    = 32u << dst_elem_shift;
    const uint32_t n_k_tiles_w       = ref_ne00 >> tile_k_shift_for_type(ref_wtype);
    const uint32_t tile_row_stride   = n_k_tiles_w * tile_size;
    const uint32_t vtcm_row_stride   = n_k_tiles_w * aligned_tile_size;
    const uint32_t vtcm_dst_sz       = mmctx->vtcm_dst_size_per_hvx;
    const uint32_t vtcm_src0_sz      = mmctx->vtcm_src0_size_per_hvx;
    const uint32_t ring_slots        = vtcm_dst_sz >> (5u + dst_elem_shift);

    if (__builtin_expect(
            n_prefetch < 2u || n_prefetch > 16u || n_k_tiles_w == 0u ||
            tile_row_stride > 0x00FFFFFFu ||
            ring_slots < (n_prefetch + 9u) ||
            vtcm_src0_sz < n_prefetch * vtcm_row_stride, 0)) {
        orig_hvx_mm_nx_2d_tiled(th, nth, ith, data);
        return;
    }

    const uint32_t item_start = udiv32(total_items * ith, nth, NULL);
    const uint32_t item_end   = udiv32(total_items * (ith + 1u), nth, NULL);
    if (item_start >= item_end) return;

    uint32_t start_w = 0u, start_ct = item_start;
    while (start_w + 1u < nw && start_ct >= w_ct_cnt[start_w]) {
        start_ct -= w_ct_cnt[start_w];
        start_w++;
    }
    const uint32_t total_rem = item_end - item_start;

    dma_ring_t * restrict ring       = th->dma_q->ring0;
    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + vtcm_src0_sz * ith;
    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + vtcm_dst_sz  * ith;
    const uint32_t vtcm_dst_lo       = (uint32_t)(uintptr_t) vtcm_dst_ptr;
    const uint32_t vtcm_dst_hi       = vtcm_dst_lo + vtcm_dst_sz;
    const uint8_t * restrict act_data = mmctx->vtcm_act;
    const uint32_t ne10              = act->ne[0];
    const vec_dot_32x1_fn_t vec_dot  = mmctx->vec_dot_32x1;
    const bool is_contig             = (aligned_tile_size == tile_size);

    uint32_t push_w = start_w, push_ct = start_ct, push_rem = total_rem;
    uint32_t comp_w = start_w, comp_ct = start_ct;

    // 1. Prime continuous DMA read pipeline across all weights (Q->K->V->G or gate->up!)
    uint32_t in_flight_reads = 0u;
    uint32_t buf_addr = (uint32_t)(uintptr_t) vtcm_src0_ptr;
    for (uint32_t d = 0; d < n_prefetch && push_rem > 0u; ++d) {
        const uint32_t src_addr = w_src_base[push_w] + push_ct * tile_row_stride;
        dma_push_weight_tile(ring, buf_addr, src_addr, is_contig, tile_row_stride, aligned_tile_size, tile_size, n_k_tiles_w);
        buf_addr += vtcm_row_stride;
        in_flight_reads++;
        push_rem--;
        if (++push_ct == w_ct_cnt[push_w]) { push_ct = 0u; push_w++; }
    }

    // 2. Steady-state compute + continuous prefetch + coalesced async writes
    uint32_t slot = 0u, chunk_start_slot = 0u, chunk_ct_start = 0u, chunk_tiles = 0u;
    uint32_t cached_w = 0xFFFFFFFFu;
    uint32_t cur_dst_base = 0u, cur_ne0 = 0u, cur_scale_stride = 0u;
    const float * cur_scale_base = NULL;
    void * cur_store_row = NULL;

    while (in_flight_reads > 0u) {
        dma_data_t d;
        do {
            d = dma_ring_pop_fast(ring);
        } while (d.src >= vtcm_dst_lo && d.src < vtcm_dst_hi);
        in_flight_reads--;
        const uint32_t w_tile_addr = d.dst;

        if (comp_w != cached_w) {
            if (chunk_tiles > 0u) {
                dma_flush_chunk(ring, cur_dst_base, vtcm_dst_lo, chunk_start_slot, tile_dst_bytes,
                                chunk_ct_start, chunk_tiles, cur_ne0, dst_elem_shift);
                chunk_tiles = 0u;
            }
            cached_w         = comp_w;
            cur_dst_base     = w_dst_base[comp_w];
            cur_ne0          = w_dst_ne0[comp_w];
            cur_scale_base   = w_scale_base[comp_w];
            cur_scale_stride = w_scale_stride[comp_w];
            cur_store_row    = w_store_row[comp_w];
        }

        if (chunk_tiles == 0u) {
            chunk_start_slot = slot;
            chunk_ct_start   = comp_ct;
        }

        const float * w_scale_ptr = cur_scale_base ? (cur_scale_base + (size_t) comp_ct * cur_scale_stride) : NULL;
        int valid_rows = (int) cur_ne0 - (int)(comp_ct << 5);
        if (valid_rows > 32) valid_rows = 32;
        if (valid_rows < 0)  valid_rows = 0;

        vec_dot(ne10, vtcm_dst_ptr + slot * tile_dst_bytes,
                (const void *)(uintptr_t) w_tile_addr, act_data,
                (uint32_t) valid_rows, w_scale_ptr, cur_store_row);

        // Recycle w_tile immediately (zero drain between weights!)
        if (push_rem > 0u) {
            const uint32_t src_addr = w_src_base[push_w] + push_ct * tile_row_stride;
            dma_push_weight_tile(ring, w_tile_addr, src_addr, is_contig, tile_row_stride, aligned_tile_size, tile_size, n_k_tiles_w);
            in_flight_reads++;
            push_rem--;
            if (++push_ct == w_ct_cnt[push_w]) { push_ct = 0u; push_w++; }
        }

        slot++;
        chunk_tiles++;
        if (chunk_tiles == 8u || slot == ring_slots) {
            dma_flush_chunk(ring, cur_dst_base, vtcm_dst_lo, chunk_start_slot, tile_dst_bytes,
                            chunk_ct_start, chunk_tiles, cur_ne0, dst_elem_shift);
            chunk_tiles = 0u;
            if (slot == ring_slots) slot = 0u;
        }

        if (++comp_ct == w_ct_cnt[comp_w]) { comp_ct = 0u; comp_w++; }
    }

    if (chunk_tiles > 0u) {
        dma_flush_chunk(ring, cur_dst_base, vtcm_dst_lo, chunk_start_slot, tile_dst_bytes,
                        chunk_ct_start, chunk_tiles, cur_ne0, dst_elem_shift);
    }
    while (ring->push_idx != ring->pop_idx) {
        dma_ring_pop_fast(ring);
    }
}

// ============================================================================
// 4. Pipelined hvx_mv_2d_tiled (hooked at 0x7fbb8 in hvx_mm_matmul)
//    Used by attn_O_proj+add, shexp_down+add, blk0_down+add, attn_V_proj,
//    ffn_gate_inp, output.weight!
//    - Balanced tile partitioning (fixes attn_V_proj 2-idle-thread imbalance!)
//    - Overlaps bias DMA with weight prefetch (zero sync bias stall!)
//    - Single-pass fused bias+F16 store inside vec_dot_32x1 (zero 2nd VTCM pass!)
//    - Async coalesced 8-tile output writes (eliminates blocking dma_sync_write!)
#ifndef OMIT_MV2D  // hvx_mv_2d_tiled replacement (optional)
// ============================================================================

__attribute__((used, visibility("hidden")))
void custom_hvx_mv_2d_tiled(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct htp_mm_context_view * restrict mmctx = (struct htp_mm_context_view *) data;
    struct htp_ops_context_view * restrict octx = mmctx->octx;

    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = octx->src[1];
    const struct htp_tensor * restrict bias = ((octx->op & 0xFFu) == 8u) ? octx->src[2] : NULL;
    const struct htp_tensor * restrict dst  = octx->dsts[0];

    const uint32_t row_start = mmctx->src0_row_start;
    const uint32_t row_end   = mmctx->src0_row_end;
    if (row_start >= row_end) return;

    const uint32_t n_prefetch        = octx->kparams.n_prefetch;
    const uint32_t tile_size         = octx->kparams.tile_size;
    const uint32_t aligned_tile_size = octx->kparams.aligned_tile_size;
    const uint32_t dst_elem_shift    = (dst->type == 1u) ? 1u : 2u;
    const uint32_t bias_elem_shift   = (bias && bias->type == 1u) ? 1u : 2u;
    const uint32_t tile_dst_bytes    = 32u << dst_elem_shift;
    const uint32_t n_k_tiles_w       = src0->ne[0] >> tile_k_shift_for_type(src0->type);
    const uint32_t tile_row_stride   = n_k_tiles_w * tile_size;
    const uint32_t vtcm_row_stride   = n_k_tiles_w * aligned_tile_size;
    const uint32_t vtcm_dst_sz       = mmctx->vtcm_dst_size_per_hvx;
    const uint32_t vtcm_src0_sz      = mmctx->vtcm_src0_size_per_hvx;
    const uint32_t ne0               = dst->ne[0];
    const uint32_t ring_slots        = vtcm_dst_sz >> (5u + dst_elem_shift);

    if (__builtin_expect(
            nth == 0u || mmctx->vtcm_scale != NULL || (row_start & 31u) != 0u ||
            n_prefetch < 2u || n_prefetch > 16u || n_k_tiles_w == 0u || ne0 == 0u ||
            tile_row_stride > 0x00FFFFFFu ||
            (bias && ((ne0 << bias_elem_shift) > 0x00FFFFFFu || mmctx->vtcm_bias == NULL)) ||
            ring_slots < (n_prefetch + 9u) ||
            vtcm_src0_sz < n_prefetch * vtcm_row_stride, 0)) {
        orig_hvx_mv_2d_tiled(th, nth, ith, data);
        return;
    }

    // Balanced tile partitioning across all nth HVX threads
    const uint32_t ct_base  = row_start >> 5;
    const uint32_t ct_limit = (row_end + 31u) >> 5;
    const uint32_t n_ct     = ct_limit - ct_base;
    const uint32_t ct_start = ct_base + udiv32(n_ct * ith, nth, NULL);
    const uint32_t ct_end   = ct_base + udiv32(n_ct * (ith + 1u), nth, NULL);
    if (ct_start >= ct_end) return;

    dma_ring_t * restrict ring       = th->dma_q->ring0;
    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + vtcm_src0_sz * ith;
    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + vtcm_dst_sz  * ith;
    const uint32_t vtcm_dst_lo       = (uint32_t)(uintptr_t) vtcm_dst_ptr;
    const uint32_t vtcm_dst_hi       = vtcm_dst_lo + vtcm_dst_sz;
    const uint32_t src_base          = (uint32_t) src0->data;
    const uint32_t dst_base          = (uint32_t) dst->data;
    const uint8_t * restrict act_data = mmctx->vtcm_act;
    const uint8_t * restrict vtcm_bias = bias ? mmctx->vtcm_bias : NULL;
    const uint32_t ne10              = act->ne[0];
    const vec_dot_32x1_fn_t vec_dot  = mmctx->vec_dot_32x1;
    void * const store_row           = mmctx->store_row;
    const bool is_contig             = (aligned_tile_size == tile_size);

    // 1. Push bias DMA asynchronously FIRST (if present), then IMMEDIATELY queue all
    //    n_prefetch weight DMAs behind it before waiting for bias!
    bool bias_pushed = false;
    if (vtcm_bias) {
        const uint32_t first_row = ct_start << 5;
        uint32_t end_row = ct_end << 5;
        if (end_row > ne0) end_row = ne0;
        if (end_row > first_row) {
            const uint32_t slice_bytes = (end_row - first_row) << bias_elem_shift;
            const uint32_t bias_vtcm   = (uint32_t)(uintptr_t) vtcm_bias + (first_row << bias_elem_shift);
            const uint32_t bias_ddr    = (uint32_t) bias->data + (first_row << bias_elem_shift);
            dma_ring_push_2d_fast(ring, bias_vtcm, bias_ddr, slice_bytes, slice_bytes, slice_bytes, 1u);
            bias_pushed = true;
        }
    }

    uint32_t push_ct = ct_start;
    uint32_t in_flight_reads = 0u;
    uint32_t buf_addr = (uint32_t)(uintptr_t) vtcm_src0_ptr;
    for (uint32_t d = 0; d < n_prefetch && push_ct < ct_end; ++d, ++push_ct) {
        dma_push_weight_tile(ring, buf_addr, src_base + push_ct * tile_row_stride,
                             is_contig, tile_row_stride, aligned_tile_size, tile_size, n_k_tiles_w);
        buf_addr += vtcm_row_stride;
        in_flight_reads++;
    }

    // Pop bias DMA now that all n_prefetch weight DMAs are already streaming on DDR!
    if (bias_pushed) {
        dma_ring_pop_fast(ring);
    }

    // 2. Single-pass compute (with fused bias add + F16 conversion!) + async coalesced writes
    uint32_t slot = 0u, chunk_start_slot = 0u, chunk_ct_start = ct_start, chunk_tiles = 0u;
    uint32_t comp_ct = ct_start;

    while (in_flight_reads > 0u) {
        dma_data_t d;
        do {
            d = dma_ring_pop_fast(ring);
        } while (d.src >= vtcm_dst_lo && d.src < vtcm_dst_hi);
        in_flight_reads--;
        const uint32_t w_tile_addr = d.dst;

        if (chunk_tiles == 0u) {
            chunk_start_slot = slot;
            chunk_ct_start   = comp_ct;
        }

        const void * bias_ptr = vtcm_bias ? (const void *)(vtcm_bias + ((comp_ct << 5) << bias_elem_shift)) : NULL;
        int valid_rows = (int) ne0 - (int)(comp_ct << 5);
        if (valid_rows > 32) valid_rows = 32;
        if (valid_rows < 0)  valid_rows = 0;

        vec_dot(ne10, vtcm_dst_ptr + slot * tile_dst_bytes,
                (const void *)(uintptr_t) w_tile_addr, act_data,
                (uint32_t) valid_rows, bias_ptr, store_row);

        if (push_ct < ct_end) {
            dma_push_weight_tile(ring, w_tile_addr, src_base + push_ct * tile_row_stride,
                                 is_contig, tile_row_stride, aligned_tile_size, tile_size, n_k_tiles_w);
            in_flight_reads++;
            push_ct++;
        }

        slot++;
        chunk_tiles++;
        if (chunk_tiles == 8u || slot == ring_slots) {
            dma_flush_chunk(ring, dst_base, vtcm_dst_lo, chunk_start_slot, tile_dst_bytes,
                            chunk_ct_start, chunk_tiles, ne0, dst_elem_shift);
            chunk_tiles = 0u;
            if (slot == ring_slots) slot = 0u;
        }

        comp_ct++;
    }

    if (chunk_tiles > 0u) {
        dma_flush_chunk(ring, dst_base, vtcm_dst_lo, chunk_start_slot, tile_dst_bytes,
                        chunk_ct_start, chunk_tiles, ne0, dst_elem_shift);
    }
    while (ring->push_idx != ring->pop_idx) {
        dma_ring_pop_fast(ring);
    }
}
#endif // OMIT_MV2D
