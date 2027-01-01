# Jerry-3

<img src="docs/images/jerry-room.jpg" width="760" alt="Jerry's room in the ncurses UI: a braille-drawn 3D room, Jerry's face and hands as dithered particle fields of 0/1 glyphs, a greeting drawn in braille beneath the face, and the input bar at the bottom">

A phone-native agent in one binary. `jerry3` bundles the model runtime, a
tool-using agent, a bounded-memory system, and a terminal interface — it links
llama.cpp in-process, so there is no server and no IPC.

It reads and writes files, runs shell commands, remembers across sessions, and
reports from inside its own room on a terminal rendered with braille
sub-pixels. It also reads a 24-state affect signal out of the model's residual
stream and regulates it with bounded corrective steering.

Everything runs on-device: Hexagon NPU (HTP) via FastRPC, Adreno Vulkan for the
backward pass and the room rasterizer, or plain CPU.


## What is in the binary

| Layer | What it does |
|---|---|
| **Runtime** | llama.cpp built in (vendored fork with a Hexagon backend, MoE slot paging, and capture/steering hooks inside the forward pass), plus hand-written Hexagon HVX kernels for the MoE projections |
| **Agent** | GGUF chat template, grammar-constrained tool calls, a tool loop, JSONL session log, plugin-free fallbacks |
| **Memory** | A trimmed conversation window that compacts into a handoff summary at ~40k tokens; underneath it a persisted CLS-v2 register (32 MiB, O(1)) whose bounded hippocampus (4,096 tokens / 48 spans) is replayed into the context as a **native KV prefix** — not prompt text — and whose spill boundary forces an exact re-read of the source when a queried symbol was evicted. `jerry3 sleep` consolidates the day's logs into the register's INT8 LoRA adapters |
| **Affect** | 24 emotion directions probed per decoded token, a homeostat that corrects only when a state leaves its calibrated band |
| **Interface** | ncurses TUI: braille 3D room, particle face with real expression art, the todo board on the room wall, full event feed, 3-row input |

Six tools are exposed to the agent: `read`, `write`, `edit`, `bash`,
`todo_write`, `todo_read`. All of them are confined to a workspace root; `bash`
has a hard timeout and is killed by process group on cancel. The todo tools use
the standard shape — `{content, status: pending|in_progress|completed}`, optional
`activeForm` — and the list is written on the board on the room wall.

The model is not hardcoded. Layer count, embedding size, vocabulary, context
size, routed-expert geometry and the chat template are read from the GGUF, so
any architecture this llama.cpp can host will load. The reference model is
MiniCPM5-15B-A2.5B with its `.htp-tiled` expert sidecar.

## Requirements

- A C/C++ toolchain and CMake ≥ 3.22 with Ninja
- `ncursesw` (`JERRY3_UI=OFF` builds a headless binary without it)
- Vulkan headers + `glslc` for the GPU paths (`JERRY3_VULKAN=OFF` to skip)
- A GGUF model
- For NPU runs on Android: the Hexagon HTP skeletons in `npu-libs/` (see below)

## Build

```sh
make                 # configure + build ./jerry3
make tests           # build the unit-test binaries
make cls-test        # build and run the in-tree CLS-v2 C core suite
make ui-demo         # standalone model-free UI harness (src/ui)
```

`make` also populates `npu-libs/` on an Android device (see below). On a
desktop or CI machine there is no vendor partition, so that step just prints a
notice and the build continues.

Desktop / CI build with no NPU and no Vulkan:

```sh
cmake -S . -B build-dev -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DJERRY3_HEXAGON=OFF -DJERRY3_VULKAN=OFF
cmake --build build-dev --target jerry3 -j$(nproc)
```

Build options: `JERRY3_HEXAGON`, `JERRY3_VULKAN`, `JERRY3_OPENMP`, `JERRY3_UI`
(all ON by default, which is the phone configuration).

## npu-libs/

`npu-libs/` is local runtime data next to the binary. It is **gitignored and
never published**, because it holds two different kinds of file:

1. **Android/Qualcomm vendor libraries** (`libcdsprpc.so`, `libadsprpc.so`,
   `libvmmem.so`, `vendor.qti.hardware.dsp-V1-ndk.so`, `libhidlbase.so`,
   `libhardware.so`, `libutils.so`, `libcutils.so`, `libbinder_ndk.so`,
   `libdmabufheap.so`). These are already on the phone and are not ours to
   redistribute, so `scripts/fetch-npu-libs.sh` reads them out of the ROM on
   the device you are building on:

   ```sh
   make npu-libs                  # fill in what is missing (never clobbers)
   ./scripts/fetch-npu-libs.sh --check     # diagnose, exit 1 if incomplete
   ./scripts/fetch-npu-libs.sh --force     # re-copy the vendor libs
   ```

   Nothing is downloaded and nothing leaves the device.

2. **Hexagon DSP skeletons** (`libggml-htp-v79.so` and its variants). These are
   the module FastRPC loads, resolved for the autodetected Hexagon arch
   (v73…v85). They are **not** on the device and **cannot** be built without
   the Qualcomm Hexagon SDK, which is not available on-device — supply your own
   build of `vendor/llama.cpp-omni/ggml/src/ggml-hexagon/htp` (or a prebuilt
   skeleton for your arch) in `npu-libs/`. The fetch script only reports
   whether they are present.

CPU-only runs (`-dev CPU`) need none of this.

### Custom Hexagon kernels

`make` also builds the hand-written HVX kernels into the v79 skeleton, from
`scripts/htp-custom/`. On a Snapdragon 8 Elite (Hexagon v79) this replaces the
MoE ops with HVX-tiled versions assembled with Termux `clang -target hexagon`
and injected into a code cave in `libggml-htp-v79.so` — no Hexagon SDK, no
Qualcomm toolchain, and no signature to bypass (the module is unsigned and the
patcher only recomputes the SWIV CRC32, the same CRC llama.cpp's own
`htp-swiv.py` writes):

| op | before | after |
|---|---|---|
| MoE down `MUL_MAT_ID` (`Q3_K`, 512×2048, 16 experts) | 265 µs/layer | **135 µs/layer** (~32 → ~53 GB/s) |
| MoE gate+up `MUL_MAT_ID_NX` | 301 µs/layer | **270 µs/layer** |
| `MUL_MAT_NX` (attn QKVG, shared-expert gate+up) | 43 µs/op | **36 µs/op** |

That is **30.6 vs 34.9 ms/token** (28.8 → 32.7 tok/s, +13.9 %) on pure
decode compute, and it is **bit-exact**: `--temp 0` 48-token generations are
byte-identical before and after. See `scripts/htp-custom/README.md` for the
kernel source, the patcher, and the profiling notes.

It needs `npu-libs/libggml-htp-v79.so.orig` (the pristine skeleton) to patch
from — that is yours to supply; no Qualcomm binaries ship here. Patching the
DSP library voids warranties and may violate your device's terms; nothing here
is affiliated with or endorsed by Qualcomm.

## Run

```sh
# the TUI (emotion probe + homeostat on by default)
./jerry3 ui -m model.gguf

# agent, one shot
./jerry3 agent -m model.gguf -p "What is in this directory?" --emotion

# agent, interactive
./jerry3 agent -m model.gguf --interactive --emotion

# list the backends the build actually found
./jerry3 --list-devices

# overnight consolidation of session logs into the memory register
./jerry3 sleep -m model.gguf

# TTT-train the register on documents or a dataset instead of the session log
./jerry3 ttt -m model.gguf --corpus ~/docs/ --corpus dataset.jsonl
```

Only one model process at a time on Termux — the app's memory ceiling is shared
by everything under it.

### Useful flags (`agent` / `ui`)

`--emotion`, `--emotion-stride <n>`, `--emotion-log <jsonl>`,
`--homeostat on|off`, `--no-cls` (no register / KV prefix / escalation — the window is still trimmed and compacted),
`--session <path>`, `--session-dir <dir>`, `--system <text>`,
`--system-file <path>`, `--no-think`, `--max-steps <n>`, `-c <n_ctx>`,
`-n <max tokens>`, `-t <threads>`, `-dev HTP0|Vulkan0|CPU`, `--corpus <path>`
(sleep / `jerry3 ttt` only: train the register's neocortex on documents or a
dataset — raw text, `.jsonl`/`.ndjson` records or `.json` — instead of the
session log; see `docs/ARCHITECTURE.md` §3.4).
Add `--show-prompt` to dump each rendered prompt to stderr, `--verbose` for raw
tokens and step timings.

### Raw runtime mode

`./jerry3 -m model.gguf -p "The capital of France is"` skips the chat template
entirely and does a plain load → prefill → greedy decode, printing timing and
memory. It is also the steering/capture workbench:

```sh
./jerry3 -m model.gguf --capture out.bin --capture-prompts prompts.txt \
         --capture-layers 0:27        # prompt-only residual capture
./jerry3 -m model.gguf --steer vec.bin --steer-layers 8:24 \
         --steer-amp 0.08 --steer-mode add
```

Layer *L* is the residual entering block *L* (pre-norm); layer 0 is
capture-only. Amplitude is in residual-RMS units.

### In the TUI

| Key | Action |
|---|---|
| `Enter` | submit |
| `Esc` | stop the current turn in place (the session keeps going) |
| `F3` / `Ctrl+R` | toggle room ↔ full log |
| `F4` | expand tool calls |
| `Tab` / `Shift-Tab` | focus the queued-message list |
| `Space` | page dialogue |
| `Ctrl+C` | quit |

`/log [on|off]`, `/theme [dark|light|auto]`, `/face [show|hide|toggle]`,
`/chat_threshold <n>`, `/help`, `/quit`.

## Tests

```sh
make tests && (cd build && for t in test_toolparse test_session test_tools \
    test_memory test_escalate test_emotion test_homeostat; do ./$t; done)
make cls-test
```

Model-free: `test_toolparse` (64 checks), `test_session` (32), `test_tools`
(41), `test_memory` (169), `test_escalate`, `test_emotion`, `test_homeostat`,
and the CLS-v2 core suite `test_clsv2`. `test_chat`, `test_chat_native` and
`render_chat` need a GGUF path at runtime:
`./build/test_chat_native model.gguf`.

## Layout

```
src/                    runtime, agent, memory host, affect, UI, Jinja engine
src/ui/                 model-independent ncurses UI (buildable standalone)
vendor/llama.cpp-omni/  llama.cpp fork: Hexagon backend, MiniCPM5 MoE, J3 hooks
vendor/cls/             CLS-v2 C core (MITNC-1.0)
assets/emotions/        24 emotion directions, probe sentences, index, homeostat calibration
assets/faces/           face art grids (ink grid + per-cell colour, JSON)
scripts/                emotion asset pipeline, fetch-npu-libs.sh,
                        htp-custom/ (Hexagon HVX kernels + binary patcher)
docs/ARCHITECTURE.md    how every layer actually works
docs/images/            screenshots (the room, for the README)
npu-libs/               LOCAL ONLY (gitignored) — vendor libs + HTP skeletons
deprecated/             LOCAL ONLY (gitignored) — removed systems, old notes, evidence
```

`docs/ARCHITECTURE.md` is the real documentation: the forward-pass hook layer,
the two chat-template paths, the memory register's anatomy, the homeostat
control loop, the UI threading model, the build graph, plus the full
environment-variable reference.

## Not in this repository

- **Cross-KV / reader-model KV translation** — an experimental path that mapped
  a small reader model's KV into the main model's KV space. Removed; only a
  hardcoded-off branch remains, and its research harnesses and design notes are
  in `deprecated/`.
- **Roles, rooms, characters, `/role`** — persona switching. Removed; there is
  one agent and one system prompt.
- **A patch series for the vendored fork** — the edits are applied in place.
  `vendor/VENDOR.md` lists what was changed and where the boundary is.
- **Internal design notes, ledger entries and gate evidence** — in
  `deprecated/`, not tracked.

## License

MIT — see `LICENSE` (Copyright (c) 2026 Dahl404).

`vendor/llama.cpp-omni/` is MIT (llama.cpp).

The CLS-v2 **design and Python reference** are the upstream project
`Symbolia-Assurance/hybrid-cls-v2` (MITNC-1.0, authored by Symbolia
Engineering and Veloc1tyE). The C11 / AArch64-NEON core in `vendor/cls/` is
this project's port of that reference, written for Android and never committed
upstream; because it derives from an MITNC-1.0 work, it stays under that notice
(MIT plus an Anthropic-exclusion clause), which flows down to anyone
redistributing it. Details and the exact delta are in `vendor/cls/README.md`;
read `vendor/cls/LICENSE` before you redistribute.

Qualcomm/Hexagon runtime binaries that Jerry-3 needs at runtime are **not**
included; see [npu-libs/](#npu-libs).

---

Built on [llama.cpp](https://github.com/ggml-org/llama.cpp) and ggml.
