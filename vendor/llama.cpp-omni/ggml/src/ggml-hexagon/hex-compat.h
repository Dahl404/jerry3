// Compatibility definitions for building the llama.cpp b12952 Hexagon host backend
// against llama.cpp-omni's ggml headers so it matches the prebuilt Hexagon v79 DSP skeleton.
#pragma once

#include "ggml.h"

#if defined(__cplusplus)

#include <stdint.h>

// Trailing ggml_type values from b12952 (existing 0..41 match identically).
#ifndef GGML_TYPE_Q1_0
#define GGML_TYPE_Q1_0    41
#endif
#define GGML_TYPE_Q2_0    42
#define GGML_TYPE_F8_E4M3 43

// Ops added after llama.cpp-omni's snapshot; values > GGML_OP_COUNT and <= 127 so they
// are valid constant expressions for enum ggml_op switches and never collide.
#define GGML_OP_TOP_K_MASK   ((enum ggml_op) 125)
#define GGML_OP_DSV4_HC_PRE  ((enum ggml_op) 126)
#define GGML_OP_DSV4_HC_POST ((enum ggml_op) 127)

// Q2_0 block layout (needed for htp-repack.cpp compilation; never loaded by MiniCPM5).
#define QK2_0 64
typedef struct {
    uint16_t d;
    uint8_t  qs[QK2_0 / 4];
} block_q2_0;

// GLU variant added after this fork's snapshot (within enum ggml_glu_op range, > GGML_GLU_OP_COUNT).
#define GGML_GLU_OP_SWIGLU_CLAMP ((enum ggml_glu_op) 7)

// Extended ggml_prec values from b12952 (GGML_PREC_DEFAULT=0, GGML_PREC_F32=10 match).
#define GGML_PREC_UNDEFINED ((enum ggml_prec) 0)
#define GGML_PREC_BF16      ((enum ggml_prec) 15)
#define GGML_PREC_F16       ((enum ggml_prec) 20)
#define GGML_PREC_Q8        ((enum ggml_prec) 30)
#define GGML_PREC_Q4        ((enum ggml_prec) 40)

static inline bool ggml_needs_scale(enum ggml_type type) {
    return (int) type == (int) GGML_TYPE_NVFP4 || (int) type == (int) GGML_TYPE_F8_E4M3;
}

static inline bool ggml_is_contiguous_to_2(const struct ggml_tensor * tensor) {
    return tensor->nb[0] == ggml_type_size(tensor->type) &&
           tensor->nb[1] == (tensor->ne[0] / ggml_blck_size(tensor->type)) * tensor->nb[0];
}

static inline enum ggml_prec ggml_prec_get_acc(const struct ggml_tensor * a) {
    const int32_t * p = (const int32_t *) a->op_params;
    switch (a->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            return (enum ggml_prec) p[0];
        case GGML_OP_FLASH_ATTN_EXT:
            return (enum ggml_prec) p[3];
        default:
            return GGML_PREC_UNDEFINED;
    }
}

static inline enum ggml_prec ggml_prec_get_src(const struct ggml_tensor * a, int idx) {
    (void) a;
    (void) idx;
    return GGML_PREC_DEFAULT;
}

static inline bool ggml_rope_get_truncate(const struct ggml_tensor * a) {
    return ((const int32_t *) a->op_params)[3] == 0;
}

static inline struct ggml_tensor * ggml_get_src_scale(const struct ggml_tensor * a, int idx) {
    (void) a;
    (void) idx;
    return NULL;
}

static inline bool ggml_flash_attn_ext_has_bias(const struct ggml_tensor * op) {
    (void) op;
    return false;
}

#endif // __cplusplus
