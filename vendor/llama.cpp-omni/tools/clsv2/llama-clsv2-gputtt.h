#pragma once

#include "clsv2.h"
#include "llama-clsv2.h"
#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct llama_clsv2_gputtt_config {
    int         layer_lo       = 0;
    int         layer_hi       = 27;   /* inclusive, clamped to n_layer - 1 */
    uint32_t    rank           = 8;
    float       lr             = 3e-3f;
    float       weight_decay   = 0.01f;
    float       grad_clip      = 1.0f;
    float       lora_scale     = 1.0f;
    float       trust_max_norm = 0.15f;
    float       hab_skip_nll   = 0.35f;
    float       hab_tok_nll    = 0.55f;
    int32_t     vocab_tile     = 8192;
    std::string model_path;
    std::string slab_dir;
    std::string out_gguf_path;
    /* W27: optional LoRA GGUF to resume from (same format as out_gguf_path).
     * Empty, missing or corrupt -> fresh random init. */
    std::string init_gguf_path;
    /* W34: adapter-array mode for the CLS register neocortex. When `adapters`
     * is non-null it must point to 7*(layer_hi-layer_lo+1) clsv2_lora_adapter_t
     * in layer-major order [q,k,v,o,gate,up,down], with A/B allocated for
     * rank*(d_in+d_out); they are copied in before the pass and copied back
     * (updated A/B) after it. out_gguf_path may be empty in this mode. */
    const float * neo_gate = nullptr; size_t neo_gate_len = 0;
    clsv2_lora_adapter_t * adapters = nullptr;
    size_t num_adapters = 0;
};

struct llama_clsv2_gputtt_stats {
    std::string vk_device;
    int         chunks_total      = 0;
    int         chunks_trained    = 0;
    int         chunks_habituated = 0;
    int         layers_adapted    = 0;
    int         tensors_adapted   = 0;
    int         rank              = 0;
    double      npu_fwd_ms        = 0.0;
    double      gpu_bwd_ms        = 0.0;
    double      wall_ms           = 0.0;
    double      overlap_ratio     = 0.0;
    double      ssd_mb_written    = 0.0;
    float       first_loss        = 0.0f;
    float       last_loss         = 0.0f;
    float       max_fro_norm      = 0.0f;
    int         trust_clamps      = 0;
    int         leftover_slabs    = 0;
    /* W27 continuation: adapters loaded from cfg.init_gguf_path before this
     * turn's update (init_tensors counts LoRA A+B tensors, 2 per projection). */
    int         init_resumed      = 0;
    int         init_tensors      = 0;
    int         init_projs        = 0;
    int         init_fallback     = 0;
    float       init_max_fro_norm = 0.0f;
};

/* Pipeline-parallel NPU-forward (HTP0 + LES) + Adreno 830 GPU-backward (Vulkan0)
 * LoRA TTT across all configured layers and all 7 dense projections per layer:
 *   attn_q, attn_k, attn_v, attn_output, ffn_gate[_shexp], ffn_up[_shexp], ffn_down[_shexp].
 * Exports a native GGUF LoRA file attachable via llama_adapter_lora_init().
 * W27: when cfg.init_gguf_path is set, the adapters start from the LoRA A/B
 * tensors in that file (continual TTT across turns/chunks); the export replaces
 * cfg.out_gguf_path atomically (temp file + rename). */
bool llama_clsv2_gputtt_run(llama_clsv2_bridge * bridge,
                            llama_clsv2_tap_ctx * tap,
                            const std::vector<int32_t> & tokens,
                            const llama_clsv2_gputtt_config & cfg,
                            llama_clsv2_gputtt_stats * out_stats);
