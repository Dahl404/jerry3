#include "les2/les2.h"
#include "les2/les2-series.h"

// LES 2.0 presets for the MiniCPM5 MoE series (minicpm5_moe arch).
//
// Preset names follow <phase>-<op><value> (see docs/les/les2-config.md).
// MiniCPM5-15B-A2.5B has 28 layers: block 0 is dense (table entry 0 = use the
// model default), blocks 1..27 are routed MoE with n_expert = 160,
// n_expert_used = 16. The tables below are uniform per-layer budgets; M in the
// preset id is the mean top-k across all 28 layers (0 counted as n_expert_used).
namespace {

// MoE layers L1 -> L27 keep top-6.
static const int16_t k_k6[28] = {
    0, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
};

// MoE layers L1 -> L27 keep top-8.
static const int16_t k_k8[28] = {
    0, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
};

// MoE layers L1 -> L27 keep top-10.
static const int16_t k_k10[28] = {
    0, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
};

// MoE layers L1 -> L27 keep top-12.
static const int16_t k_k12[28] = {
    0, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
};

// MoE layers L1 -> L27 keep top-14.
static const int16_t k_k14[28] = {
    0, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
};

static const llama_les2_preset k_minicpm5_15b_presets[] = {
    {
        "off",
        "no pruning (model default top-k)",
        nullptr, 0, nullptr, 0, LLAMA_LES2_FLAG_NONE,
        nullptr, 0, nullptr, 0,
    },
    {
        "d-k14.1",
        "decode top-k 14 (MoE layers L1-L27)",
        k_k14, 28, nullptr, 0, LLAMA_LES2_FLAG_NONE,
        nullptr, 0, nullptr, 0,
    },
    {
        "d-k12.1",
        "decode top-k 12 (MoE layers L1-L27)",
        k_k12, 28, nullptr, 0, LLAMA_LES2_FLAG_NONE,
        nullptr, 0, nullptr, 0,
    },
    {
        "d-k10.2",
        "decode top-k 10 (MoE layers L1-L27)",
        k_k10, 28, nullptr, 0, LLAMA_LES2_FLAG_NONE,
        nullptr, 0, nullptr, 0,
    },
    {
        "d-k8.3",
        "decode top-k 8 (MoE layers L1-L27)",
        k_k8, 28, nullptr, 0, LLAMA_LES2_FLAG_NONE,
        nullptr, 0, nullptr, 0,
    },
    {
        "d-k6.4",
        "decode top-k 6 (MoE layers L1-L27)",
        k_k6, 28, nullptr, 0, LLAMA_LES2_FLAG_NONE,
        nullptr, 0, nullptr, 0,
    },
    {
        "p-k14.1",
        "prefill top-k 14 (MoE layers L1-L27)",
        nullptr, 0, k_k14, 28, LLAMA_LES2_FLAG_NONE,
        nullptr, 0, nullptr, 0,
    },
    {
        "p-k12.1",
        "prefill top-k 12 (MoE layers L1-L27)",
        nullptr, 0, k_k12, 28, LLAMA_LES2_FLAG_NONE,
        nullptr, 0, nullptr, 0,
    },
    {
        "p-k10.2",
        "prefill top-k 10 (MoE layers L1-L27)",
        nullptr, 0, k_k10, 28, LLAMA_LES2_FLAG_NONE,
        nullptr, 0, nullptr, 0,
    },
    {
        "p-k8.3",
        "prefill top-k 8 (MoE layers L1-L27)",
        nullptr, 0, k_k8, 28, LLAMA_LES2_FLAG_NONE,
        nullptr, 0, nullptr, 0,
    },
    {
        "p-k6.4",
        "prefill top-k 6 (MoE layers L1-L27)",
        nullptr, 0, k_k6, 28, LLAMA_LES2_FLAG_NONE,
        nullptr, 0, nullptr, 0,
    },
    {
        "d-k8.3+p-k8.3",
        "decode top-k 8 + prefill top-k 8",
        k_k8, 28, k_k8, 28, LLAMA_LES2_FLAG_NONE,
        nullptr, 0, nullptr, 0,
    },
    {
        "d-k8.3+p-k12.1",
        "decode top-k 8 + prefill top-k 12",
        k_k8, 28, k_k12, 28, LLAMA_LES2_FLAG_NONE,
        nullptr, 0, nullptr, 0,
    },
    {
        "d-k10.2+p-k10.2",
        "decode top-k 10 + prefill top-k 10",
        k_k10, 28, k_k10, 28, LLAMA_LES2_FLAG_NONE,
        nullptr, 0, nullptr, 0,
    },
    {
        "d-k12.1+p-k12.1",
        "decode top-k 12 + prefill top-k 12",
        k_k12, 28, k_k12, 28, LLAMA_LES2_FLAG_NONE,
        nullptr, 0, nullptr, 0,
    },
    {
        "d-k8.3+p-k14.1",
        "decode top-k 8 + prefill top-k 14",
        k_k8, 28, k_k14, 28, LLAMA_LES2_FLAG_NONE,
        nullptr, 0, nullptr, 0,
    },
    {
        "d-k6.4+p-k8.3",
        "decode top-k 6 + prefill top-k 8",
        k_k6, 28, k_k8, 28, LLAMA_LES2_FLAG_NONE,
        nullptr, 0, nullptr, 0,
    },
    {
        "d-k8.3+p-k6.4",
        "decode top-k 8 + prefill top-k 6",
        k_k8, 28, k_k6, 28, LLAMA_LES2_FLAG_NONE,
        nullptr, 0, nullptr, 0,
    },
    {
        "d-k6.4+p-k6.4",
        "decode top-k 6 + prefill top-k 6",
        k_k6, 28, k_k6, 28, LLAMA_LES2_FLAG_NONE,
        nullptr, 0, nullptr, 0,
    },
    {
        "d-k6.4+p-k10.2",
        "decode top-k 6 + prefill top-k 10",
        k_k6, 28, k_k10, 28, LLAMA_LES2_FLAG_NONE,
        nullptr, 0, nullptr, 0,
    },
    {
        "d-k10.2+p-k6.4",
        "decode top-k 10 + prefill top-k 6",
        k_k10, 28, k_k6, 28, LLAMA_LES2_FLAG_NONE,
        nullptr, 0, nullptr, 0,
    },
};

static const char * const k_minicpm5_15b_aliases[] = {
    "minicpm5",
    "minicpm5-15b-a2.5b",
    "minicpm5-15b-a25b",
    "lco-minicpm5-15b-a2.5b-q3_gud",
    "minicpm5-15b-a2.5b-q3_gud",
};

static const llama_les2_model k_minicpm5_models[] = {
    {
        "15b-a2.5b",
        k_minicpm5_15b_aliases,
        (uint32_t) (sizeof(k_minicpm5_15b_aliases) / sizeof(k_minicpm5_15b_aliases[0])),
        LLM_ARCH_MINICPM5_MOE,
        28,   // n_layer
        2048, // n_embd
        160,  // n_expert
        16,   // n_expert_used
        k_minicpm5_15b_presets,
        (uint32_t) (sizeof(k_minicpm5_15b_presets) / sizeof(k_minicpm5_15b_presets[0])),
        "off",
    },
};

static const llama_les2_series k_minicpm5_series = {
    "minicpm5",
    "MiniCPM5",
    k_minicpm5_models,
    (uint32_t) (sizeof(k_minicpm5_models) / sizeof(k_minicpm5_models[0])),
};

} // namespace

const llama_les2_series * llama_les2_series_minicpm5() {
    return &k_minicpm5_series;
}
