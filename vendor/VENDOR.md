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
