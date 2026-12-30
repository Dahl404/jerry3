/* j3_hooks.h — residual-stream capture + steering inside llama.cpp's forward.
 * Jerry-3 R6/R7/R8. C API; implemented in src/j3-hooks.cpp and exported by libllama.
 *
 * Layer index convention (standard J3): layer L = residual stream ENTERING transformer
 * block L, before block L's RMS norm. L = 0 is the post-embedding residual.
 * Capture works for L = 0 .. n_layer-1. Steering is supported for L >= 1
 * (L = 0 returns J3_ERR_UNSUPPORTED in v1).
 *
 * Semantics:
 *   capture layer L : the residual entering block L (t_layer_inp[L]). If steering is
 *                     active at L, the value is read after the layer-L steer (steer L
 *                     is applied at the end of block L-1, upstream of block L's input);
 *                     keep steering off while capturing clean probes (W3 §5.1).
 *   steer  layer L  : x' = x + amp * rms(x) * d_L          (J3_STEER_ADD)
 *                     x' = x - amp * rms(x) * d_L          (J3_STEER_SUB)
 *                     x' = x - amp * ((x.d)/(d.d)) d       (J3_STEER_ABLATE, amp 0..1)
 *   where rms(x) is per token row, d_L is the direction for layer L (unit-RMS
 *   normalised on set), and vectors are laid out as vectors[L*n_embd + i].
 *   Every mode also multiplies the steering delta by a per-layer dynamic gain
 *   (default 1.0, range [0, 1], set with j3_steer_set_gain); the gain is a
 *   scalar [1] tensor in the graph, so changing it needs no graph rebuild.
 *
 * Determinism: no RNG; identical inputs and identical eval chunking give identical
 * results. With capture off and steering cleared (or amp == 0), the graph is
 * unchanged from a build without J3 hooks (bit-exact).
 */
#ifndef J3_HOOKS_H
#define J3_HOOKS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct llama_context;

enum j3_status {
    J3_OK              =  0,
    J3_ERR_INVALID     = -1,   /* bad argument / not in a valid state */
    J3_ERR_UNSUPPORTED = -2,   /* arch has no residual hook for this layer */
    J3_ERR_SHAPE       = -3,   /* n_embd/n_layers mismatch or out of range */
    J3_ERR_NOMEM       = -4,   /* allocation failure */
};

enum j3_steer_mode {
    J3_STEER_ADD    = 0,
    J3_STEER_SUB    = 1,
    J3_STEER_ABLATE = 2,
};

/* ---- capture (read-only probe) -------------------------------------------
 * j3_capture_start: capture the residual entering blocks [il_lo, il_hi]
 *   (inclusive) for every subsequent eval. Stores only the last token row per
 *   ubatch (the effective last token after a prompt-only eval, or the token of
 *   a T=1 decode step). Forces a graph rebuild on the next decode.
 * j3_capture_fetch: copy the most recent captured residual for layer il into
 *   out[0..n) (n must be n_embd). Returns J3_ERR_UNSUPPORTED if layer il was
 *   not captured (or arch lacks t_layer_inp instrumentation).
 * j3_capture_stop: stop capturing and release capture buffers/flags.
 */
int j3_capture_start(struct llama_context * ctx, int il_lo, int il_hi);
int j3_capture_set_decode_only(struct llama_context * ctx, int on);
int j3_capture_fetch(struct llama_context * ctx, int il, float * out, size_t n);
int j3_capture_stop (struct llama_context * ctx);

/* ---- steering ------------------------------------------------------------
 * j3_steer_set: install direction rows for a layer band. `vectors` is
 *   n_layers*n_embd floats (row L = direction for layer L; rows outside
 *   [il_lo, il_hi] or L=0 are ignored). Each used row is normalised to unit RMS.
 *   Returns J3_ERR_SHAPE if n_embd != model n_embd or n_layers too small,
 *   J3_ERR_UNSUPPORTED if no layer in the band is steerable.
 *   Calling again with the same (band, mode, amp) only updates direction
 *   tensors in place (no graph rebuild); changing band/mode/amp rebuilds once.
 *   amp == 0 is a no-op: no J3 nodes are added, output equals the off path.
 * j3_steer_set_amp: change amp without re-supplying vectors (rebuilds graph).
 * j3_steer_set_gain: set the dynamic per-layer gain multiplier applied to the
 *   steering delta (range [0, 1], default 1.0 after j3_steer_set; values > 1.0
 *   are clamped to 1.0, negative or non-finite -> J3_ERR_INVALID). Writes the
 *   gain tensors directly and does NOT rebuild the graph (no gen bump), so it
 *   can be called per token. Returns J3_ERR_INVALID if steering is not active
 *   or directions are not allocated. A topology change in j3_steer_set resets
 *   gain to 1.0; same-topology direction updates leave gain untouched.
 * j3_steer_clear: remove all J3 steering nodes from the graph (bit-exact path).
 */
int j3_steer_set(struct llama_context * ctx, int il_lo, int il_hi,
                 const float * vectors, int n_layers, int n_embd,
                 float amp, enum j3_steer_mode mode);
int j3_steer_set_amp (struct llama_context * ctx, float amp);
int j3_steer_set_gain(struct llama_context * ctx, float gain);
int j3_steer_clear   (struct llama_context * ctx);

/* ---- introspection --------------------------------------------------------
 * j3_hooks_n_layer / j3_hooks_n_embd: model dimensions (-1 if ctx is NULL).
 * j3_hooks_support: bit 0 = capture hooks seen in a built graph (t_layer_inp
 *   populated); bit 1 = steering hooks seen in a built graph (build_cvec called
 *   with matching n_embd). The bits are learned on the first graph build, so
 *   query after one llama_decode for an arch-accurate answer.
 */
int j3_hooks_n_layer(const struct llama_context * ctx);
int j3_hooks_n_embd (const struct llama_context * ctx);
int j3_hooks_support(const struct llama_context * ctx);

#ifdef __cplusplus
}
#endif
#endif /* J3_HOOKS_H */
