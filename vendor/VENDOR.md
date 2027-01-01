# Vendored dependencies

Two third-party trees are copied into this repository and built as part of
`jerry3`. Both keep their own license file; see `LICENSE` at the repo root for
the project-wide summary.

| Path | Upstream | License |
|---|---|---|
| `vendor/llama.cpp-omni/` | llama.cpp fork with a Hexagon NPU (HTP) backend, MiniCPM5 MoE support and the J3 capture/steering hooks | MIT (`vendor/llama.cpp-omni/LICENSE`) |
| `vendor/cls/` | C11 / AArch64-NEON port of the Hybrid CLS-v2 reference design (upstream: `Symbolia-Assurance/hybrid-cls-v2`, HEAD `a04ce55`, Python reference 6,134 lines; the C port itself has never been committed upstream) | MITNC-1.0 (`vendor/cls/LICENSE`) — flow-down from the reference, see below |

## vendor/llama.cpp-omni

| Field | Value |
|---|---|
| Pinned commit | `ae64ecfbc8967750853b0161bc70cdd8a7872327` |
| Commit date | 2026-12-16 |
| Vendored at | `vendor/llama.cpp-omni/` |

Copy method: a tar of the fork working tree at the pinned commit, excluding
build-only directories (`build-npu/`, `build-npu-vk/`, `tools/ui/node_modules/`).
Everything else is a byte copy.

### Fork-specific scope

The following lives inside the vendored tree and is not upstream llama.cpp:

- `ggml/src/ggml-hexagon/` — host-only Hexagon backend (`hex-compat.h`,
  `idl_shim.c`, `fastrpc/inc`)
- `src/llama-moe-slot.{cpp,h}`, `src/llama-moe-experts.{cpp,h}`,
  `src/models/minicpm5-moe.cpp` — routed-expert slot bank / lookahead scheduling
- LES/arch hooks in `src/llama-model*.cpp`, `src/llama-arch.*`,
  `src/llama-vocab.cpp`, `src/llama-quant.cpp`, `include/llama.h`,
  `ggml/src/ggml-backend-reg.cpp`
- `tools/clsv2/` — the CLS-v2 LLM bridge (`llama-clsv2.{cpp,h}`,
  `llama-clsv2-gputtt.{cpp,h}`): Stage-1 salience from real logits, Stage-2 TTT,
  KV materialize/query, and the dual NPU-forward / GPU-backward GGUF-LoRA TTT path

### Jerry-3's own edits to the fork

These are applied **in place** in the vendored tree (there is no patch series in
this repository). No model/arch file is touched by them.

- `include/j3_hooks.h`, `src/j3-hooks.{h,cpp}`, `src/CMakeLists.txt` — the J3 hook
  API: `j3_capture_start/fetch/stop`, `j3_steer_set/set_amp/set_gain/clear`
- `src/llama-graph.{h,cpp}` — `build_cvec` steering injection, `set_outputs`
  capture flags, graph-reuse check
- `src/llama-context.{h,cpp}` — context ownership, decode-time capture extract,
  graph params; capture/steering gated to single-token decode ubatches (no
  capture readbacks, output pinning or steering nodes during prefill)
- `common/chat-auto-parser.h`, `common/chat-auto-parser-generator.cpp`,
  `common/chat-diff-analyzer.cpp` — XML-attribute `<function name="...">`
  tool-call detection, needed for MiniCPM5's GGUF chat template when
  `common/chat` is compiled natively by this project
- `tools/clsv2/llama-clsv2.cpp`, `llama-clsv2-gputtt.{h,cpp}` — CLS ingest/TTT
  scratch decodes on sequence 1 (never clearing generation prefix/prompt KV on
  sequence 0), efficiency work (mat-pipeline column tiles for the output head,
  row-fused dequantize, OpenMP host parallelism, buffer reuse, per-stage timing
  in `llama_clsv2_gputtt_stats`)

### LES 2.0 update (ported from llama.cpp-omni)

Ported 2027-01-02 from upstream `tc-mb/llama.cpp-omni` master (`dd762b1`), in
place in this tree. Upstream commits: `2a86c8c` (prune table scaffold),
`5a3e3ec` (per-layer prefill prune), `c12682f`, `e4488f3` (in-engine profile
registry). Reference clone kept outside the repo.

- `src/les2/{les2.h,les2.cpp,les2-series.h,minicpm-o.cpp,minicpm5.cpp}` — the
  compiled-in profile registry (series -> model -> preset). Model match is by
  name alias (lowercased, alphanumerics only) **and** structural fingerprint
  (arch, n_layer, n_embd, n_expert, n_expert_used), so a preset cannot apply to
  a different model. Selection precedence: `llama_model_params.les2_profile` /
  `LLAMA_LES2_PROFILE` > GGUF `les2.profile` > legacy GGUF prune tables >
  registry default > model default. See `docs/les/les2-config.md`.
- `src/llama-arch.{cpp,h}`, `src/llama-hparams.h`, `src/llama-model.cpp`,
  `src/llama-model-saver.cpp` — per-layer MoE top-k budgets:
  `{arch}.moe_expert_prun` (decode) and `{arch}.moe_expert_prun_prefill`
  (prefill), independent tables. `llama_model_params.les2_profile` added.
- `src/llama-graph.{h,cpp}` — `llm_graph_context::moe_n_expert_used()` applies
  the decode/prefill table to `build_moe_ffn` top-k and the aggregation loop,
  with env overrides `LLAMA_MOE_PREFILL_TOPK[_LAYERS]`,
  `LLAMA_MOE_DECODE_TOPK[_LAYERS]`. The two j3 hooks and the slot split path
  are untouched.
- `src/llama-moe-slot.{cpp,h}` — `llama_moe_decode_k()` (same budget used by
  the graph) and lookahead prediction truncation to the decode k.
- `src/les2/minicpm5.cpp` — MiniCPM5 series entry for this project's model:
  fingerprint `minicpm5_moe` / 28 layers / 2048 embd / 160 experts / 16 used,
  presets `off`, `d-k*`, `p-k*`, `d-k*+p-k*` (uniform per-layer budgets; mean
  top-k in the id per the format spec). Default preset is `off` — select one
  with `LLAMA_LES2_PROFILE=<preset>` or `minicpm5/15b-a2.5b/<preset>`.
- `tools/moe/{set_topk.py,moe_prune_cfg.py,prune_experts.py}` — upstream table
  writers / expert-pool pruning tools (not built by cmake).

#### LES 2.0 runtime port: prefill prefetch + prefill-resident decode window

Also ported from upstream (2027-01-03): `9549eee` (slot runtime prefill
prefetch, I/O thread pool, prefill read ordering) and `3af26ee` (prefill-resident
decode window + routing cache policies), merged onto this fork's custom slot
runtime. Both features are **quality-neutral** (they change where expert bytes
come from / when they are read, never which experts run).

- Prefill prefetch: `map_prefill()` / `prefetch_next()` / `fence_prefill()` /
  `rank_prefill_experts()` in `src/llama-moe-slot.cpp`; during prefill the graph
  emits a per-layer routing prediction (from the previous block's ffn norm) and
  the runtime reads the predicted experts for layer L+1 into the free slots of
  the prefill bank while layer L computes. Reads are ordered by file offset
  (`order_prefill_reads`). Gated by `LLAMA_MOE_PREFETCH_PREDICT` (default on) and
  `LLAMA_MOE_PREFETCH_WIDTH_ALIGN` (default on); active only with a decode
  window, shared bank (`pf_k < 2`), and a single context (`window_users->exclusive`).
- Prefill-resident decode window: `configure_window_reuse()` /
  `promote_prefill_to_window()` / `window_users` / `copy_slot`; after a prefill
  layer, up to `moe_prefill_resident` used experts are copied from the prefill
  bank into that layer's decode window, and later prefill passes copy resident
  experts straight from the decode window instead of re-reading disk
  (`pending_install.window_slot`, `wincopy`). Exposed as
  `--moe-prefill-resident N` / `LLAMA_MOE_PREFILL_RESIDENT=N` (Jerry-3 default
  `-1` = auto = promote up to the decode-window size; 0 = off). Plumbed through
  `src/llm_jerry.{c,h}`, `src/main.c`, `src/agent_cli.c`, `src/agent.c`,
  `src/ui_cli.c`.
- `src/models/minicpm5-moe.cpp` — prefill prediction wiring equivalent to
  upstream's qwen35moe change: `routing_prediction_width(ubatch.n_tokens)` +
  prefetch width aligned to the target layer's (possibly LES2-pruned) top-k.
- `src/llama-graph.{h,cpp}` — `build_moe_ffn` takes both this fork's
  `split_a_extra` (HTP shared-expert overlap) and upstream's `filter_decode`
  (default false; only qwen35moe passes it); prefill split point from
  `llama_moe_slot_runtime::prefill_split_point()` (off by default,
  `LLAMA_MOE_PREFILL_SPLIT`, upstream notes concurrent GPU compute and CPU slot
  writes race). Hit-first `inv_perm` decode path kept.
- `src/llama-kv-cache.{cpp,h}`, `src/llama-kv-cells.h` — upstream routing cache
  policies from `3af26ee` (merged as-is).
- `tests/test-moe-slot-window.cpp`, `tools/moe/{bench_read_bw.py,test_experts.py}`
  — upstream files carried along (not built by Jerry-3's cmake).
- `src/models/qwen35moe.cpp` — upstream `3af26ee` refactor merged for parity
  (LES2 stale/filter/fold switches are env-gated and default off; they are
  lossy and not used by `minicpm5_moe`).

Bugfix in the port (Jerry-3 fork only): the Hexagon tiled backend pads each
expert slot to whole 32x32 tiles, so a slot's byte stride is the binding's
`tiled_slice_bytes` (524288 per family here), **not** the GGUF flat
`bytes_per_expert` (450560). Upstream's promote/copy loops used
`entry->bytes_per_expert` for both stride and length, which silently copied
wrong bytes into the decode window on this backend (greedy output diverged once
the window got promoted entries). Both `promote_prefill_to_window()` and the
`window_slot` copy path in `install_packed_wave()` now use
`binding_slot_bytes()` (`tiled_slice_bytes` when non-zero, else
`bytes_per_expert`) and reject mismatched source/dest slot layouts.

Verified: greedy output of the 463-token benchmark prompt is byte-identical
across `LLAMA_MOE_PREFILL_RESIDENT=0/8/12/16`, `LLAMA_MOE_PREFETCH_PREDICT=0/1`,
and defaults. 463-tok prefill + 64-tok decode medians of 3 (profile `off`,
HTP0): default pp 196.1 tok/s / 120.7 ms per decode token; prefill-prefetch off
pp 181.2; prefill-resident off pp 194.3. Agent long-document run
(`docs/ARCHITECTURE.md`): prefill experts served from decode-window copies
19.7% + slot prefetch 6.6%.

Not ported: the external output-head context (`939958a`), and qwen35moe-specific
stale/filter/fold decode switches are present but off by default (lossy).

### Jerry-3 bugfix: HTP logits readback race

`src/llama-context.cpp` `logits_store_fp16()` replaced upstream's
`ggml_backend_tensor_get_async()` (which flushes the HTP session) with a plain
`ggml_backend_tensor_get()`; the Hexagon backend's synchronous `get_tensor`
did not wait for the DSP (`set_tensor` did). The logits tensor could be read
back while the output-head matmul was still running, occasionally copying a
half-written vocab row (corrupted greedy token / repetition loop, ~10-30 % of
runs, more likely under memory pressure). Two fixes, both in this tree:

- `logits_store_fp16()` calls `ggml_backend_synchronize(backend)` before the
  first chunk read.
- `ggml_backend_hexagon_buffer_get_tensor()` calls `sess->flush_sync()` before
  reading (mirrors `set_tensor`), so any synchronous read of an HTP tensor sees
  completed device writes.

Verified against a clean checkout of `Dahl404/jerry3@53b8306` (which shows the
same flake on its own), 24/24 clean runs under memory pressure after the fix,
logits bit-identical to the pre-fix good path.

### Ownership boundary

`vendor/llama.cpp-omni/` is the fork as delivered. Jerry-3's own code (`src/`)
calls only the public `llama.h` / `ggml-backend.h` API plus the J3 hook header,
and contains no model constants: model facts (routed-expert geometry, context
size, layer count, embedding length, chat template) are read from the GGUF.

### Build wiring

Built as a static subproject by the top-level `CMakeLists.txt`
(`BUILD_SHARED_LIBS=OFF`, `GGML_BACKEND_DL=OFF`, `GGML_HEXAGON`, `GGML_VULKAN`,
`GGML_OPENMP`, `GGML_NATIVE` under `JERRY3_*` options, all `LLAMA_BUILD_*`
tools/tests/examples/server/app/ui/common OFF, `LLAMA_CURL=OFF`,
`LLAMA_OPENSSL=OFF`). `jerry_cls_bridge` and `jerry_chat_native` compile the two
hand-picked subsets (`tools/clsv2` and `common/chat*`) that Jerry-3 needs.

Because Jerry-3 keeps `LLAMA_BUILD_COMMON=OFF`, the chat-template machinery
(`common/chat.cpp`, the PEG parser, the auto-parser generator,
`json-schema-to-grammar`, `regex-partial`, `log.cpp`) is compiled into its own
target from this tree, against the Jinja engine extracted to `src/jinja/`
(see `src/jinja/README` comments in `CMakeLists.txt`).

## vendor/cls — CLS-v2 C core

The bare-metal C core that backs Jerry-3's memory (`src/memory.{c,h}`): Stage-1
salience router, Stage-2 neocortex fast weights, Stage-3 hippocampus episodic
store, Stage-4 O(1) Bloom spill boundary.

Only `include/`, `src/` and `tests/test_clsv2.c` plus the license/readme are
vendored; the upstream Python reference, ctypes bindings and parity harness stay
in the upstream `hybrid-cls-v2` repository.

Built as the static `clsv2` library and validated by `make cls-test`. The four
files carrying the per-token `w_chunk` ABI (`include/clsv2.h`,
`src/clsv2_engine.c`, `src/clsv2_neocortex.c`, `tests/test_clsv2.c`) are edited
in-tree relative to the upstream snapshot; the rest is unchanged. See
`vendor/cls/README.md` for checksums and the update procedure.

## Runtime data next to the binary (`npu-libs/`) — NOT IN GIT

`npu-libs/` is a **local-only** runtime data directory, gitignored and never
redistributed with this repository. It holds:

- the compiled Hexagon HTP skeleton libraries (`libggml-htp-v79.so` and the
  other arch variants), which are loaded by FastRPC at model load. The
  pristine `libggml-htp-v79.so.orig` is the base `make` patches the custom HVX
  kernels into (`scripts/htp-custom/`, see `docs/ARCHITECTURE.md` §8.1); both
  the pristine and the patched skeleton are user-supplied, never shipped
- Qualcomm/Android vendor libraries extracted from the device
  (`libcdsprpc.so`, `libadsprpc.so`, `libhidlbase.so`, `libhardware.so`,
  `libutils.so`, `libcutils.so`, `libbinder_ndk.so`, `libdmabufheap.so`,
  `libvmmem.so`, `vendor.qti.hardware.dsp-V1-ndk.so`)

The vendor libraries are **not** ours and are not licensed for redistribution.
Populate the directory yourself from your own device (or copy the HTP skeletons
from your own build of the fork). `jerry3` self-reexecs once with
`LD_LIBRARY_PATH`/`ADSP_LIBRARY_PATH` pointing at `<exe_dir>/npu-libs` (Bionic
ignores in-process `setenv` and RPATH for the transitive `libcdsprpc.so` deps)
and passes `GGML_HEXAGON_LIBHTP_DIR=<exe_dir>/npu-libs` before model load.
CPU-only runs need no `npu-libs/`.

See `docs/ARCHITECTURE.md` §"Hexagon / NPU runtime" for the full explanation.
