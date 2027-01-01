# Jerry-3 architecture

One Termux/Android binary, `jerry3`, that is at the same time:

- the **model runtime** — llama.cpp built in-process (no server, no IPC),
  with Hexagon NPU / Vulkan / CPU backends,
- an **agent** — chat template, tool-call grammar, tool loop, JSONL session log,
- the **memory** — a bounded CLS-v2 register that replaces unbounded KV growth,
- an **affect regulator** — a 24-state emotion probe read from the residual
  stream, driving bounded corrective steering,
- the **interface** — a phone-first ncurses TUI with a braille 3D room.

Everything below is what the code in `src/` actually does. Section anchors are
file paths plus the symbol to look for.

---

## 1. Process model

`src/main.c` is a dispatcher over four entry points:

| Invocation | Handler | What it does |
|---|---|---|
| `jerry3 --list-devices` | `jerry_llm_list_devices` | enumerate ggml backends (`HTP0`, `Vulkan0`, `CPU`) and exit |
| `jerry3 -m m.gguf -p "…"` | `jerry_llm_generate` | raw runtime pass: load, prefill, greedy decode, print stats. No chat template. Also the capture/steering test path (`--capture`, `--steer*`) |
| `jerry3 agent …` | `agent_cli_main` | the agent harness (one-shot `-p`, `--interactive`, `--sleep`) |
| `jerry3 ui …` | `ui_cli_main` | ncurses TUI front end |
| `jerry3 sleep …` | alias of `agent --sleep` | overnight TTT consolidation |

Before dispatching `agent`/`ui`, `main.c` looks for `<exe_dir>/npu-libs` and, if
present, **re-execs itself once** with `LD_LIBRARY_PATH` and
`ADSP_LIBRARY_PATH` pointing at it (`ensure_npu_runtime_env`). Bionic ignores
in-process `setenv` and RPATH for the transitive `libcdsprpc.so` dependencies,
so the environment has to be right at exec time. Re-exec is guarded by
`JERRY3_REEXEC` so it cannot loop.

The `ui` path is two-threaded (`src/ui_cli.c`):

- **UI thread** owns curses, all drawing and the rendered snapshot. It runs the
  ~10 fps `ui_run()` loop.
- **Worker thread** owns the model and the agent: `agent_open`,
  `agent_run_turn`. Agent callbacks run here and do nothing but push
  `pending_t` messages onto a mutex/condvar queue; they never touch curses.
- The UI drains the queue at the start of each tick, so rendering is never
  blocked by generation. `Esc` cancels a turn in place via `agent_cancel()`
  without killing the worker.

---

## 2. Model runtime — `src/llm_jerry.{c,h}`

`struct jerry_llm_session` keeps the loaded model and context alive across
turns. Nothing in here is model-specific: layer count, embedding length, vocab,
context size, routed-expert geometry and the chat template are all read from
the GGUF header.

### 2.1 Options and knobs

`struct jerry_llm_options` (device, threads, `n_ctx`, `n_predict`), plus
routed-expert controls applied only when the model actually declares experts
(`moe_slot_bank`, `moe_decode_window`, `moe_prefetch_k`; `-1` = auto from GGUF).
`load_model_and_ctx()` builds the `llama_context_params`, choosing the KV type
from `JERRY3_KV_TYPE` (`q8_0` default, `f16` selects the HMX FP16
flash-attention path).

### 2.2 The J3 hook layer

Steering and capture live inside the forward pass, not in the agent, so they
work on every backend. The fork exposes a small API (`include/j3_hooks.h` in
`vendor/llama.cpp-omni`):

```
j3_capture_start / j3_capture_fetch / j3_capture_stop
j3_steer_set / j3_steer_set_amp / j3_steer_set_gain / j3_steer_clear
```

Two conventions matter:

- **Layer indexing.** J3 layer *L* is the residual *entering* block *L*
  (pre-norm). Steering is injected at `build_cvec(cur, L-1)`. **Layer 0 capture
  only.** Default steer band is `1..n_layer-1`, default capture band is
  `0..n_layer-1`.
- **Amplitude units.** `--steer-amp` is in units of residual RMS, so
  `delta = amp · rms(x_t) · d` per token and layer, not a raw vector add.

Steering modes: `add`, `sub`, `ablate`. Capture and steering are gated to
single-token decode ubatches, so prefill never carries capture readbacks,
output pinning or steering nodes (`--steer` off is the bit-exact path).

A steering file can be any of four containers, all little-endian:

| File | Layout |
|---|---|
| `JR3CAP1` | `magic[8]`, `u32 n_layer`, `u32 n_embd`, `u32 n_cap`, `u32 layers[n_cap]`, `f32 means[n_cap][n_embd]` |
| `JR3VEC1` | `magic[8]`, `u32 n_layers`, `u32 n_embd`, `f32 data[n_layers*n_embd]` |
| `JR3ROL1` | `magic[8]`, `u32 n_stored`, `u32 n_embd`, `u32 first_layer`, `u32 flags` (bit0 = unit-RMS rows), `f32 diff[n_stored][n_embd]` |
| `QMAPVEC1` | `magic[8]`, `u32 n_layers`, `u32 n_embd`, then `a`, `b`, `diff` as `f32[L][D]` row-major |

`scripts/vecfmt.py` is the Python side of these formats.

### 2.3 Chat templating — two paths

1. **Native (authoritative).** `src/chat_native.{h,cpp}` is a thin C facade over
   the fork's `common/chat` machinery: `common_chat_templates_init` /
   `common_chat_templates_apply` → rendered prompt, GBNF tool grammar, lazy
   triggers, parser; then `common_chat_parse` back into `jerry_msg_t`. This is
   the llama-server path, including grammar-constrained decoding
   (`llama_sampler_init_grammar_lazy_patterns`).
2. **Built-in fallback.** `src/chat.c` + `src/chat_shim.cpp` +
   `src/jinja/` render the GGUF `tokenizer.chat_template` with a minimal Jinja
   engine extracted from the fork's `common/jinja` (byte-identical apart from
   `[[maybe_unused]]` attributes and an added array `min`/`max` filter).
   `src/toolparse.c` parses the `<function name="…"><param name="…">…`
   markup as a fallback when the native parse fails; `jerry_toolparse_unwrap_value`
   is the single place that unwraps `<![CDATA[…]]>` arguments.

The agent prefers the native path and falls back per generation.

### 2.4 Memory-facing seams

`jerry_llm_session_geometry` (vocab, layers, embd, ctx) feeds the memory config;
`jerry_llm_session_memory_tokenizer` hands the session's real
tokenize/detokenize callbacks to `memory_t`; `jerry_llm_session_token_count`
counts a rendered prompt exactly as the agent renders it, for budget checks.

### 2.5 CLS bridge (`src/cls_bridge.{h,cpp}`)

C ABI over the fork's `tools/clsv2` C++ bridge. The session owns a bridge over
its own model+context; `jerry_cls_bridge_backend()` returns a `clsv2_backend_t`
with `eval_salience` (Stage-1 salience from *real* logits), `ttt_step`,
`eval_and_ttt_chunk`, `materialize_kv`, `query_step`. The same TU carries the
per-layer TTT path (`jerry_cls_bridge_gputtt_adapters`) and the LoRA GGUF
writers (`jerry_cls_write_lora_gguf`, `jerry_cls_write_output_lora_gguf`),
all atomic (temp file + fsync + rename).

---

## 3. Agent harness — `src/agent.{c,h}`

One turn (`agent_run_turn`):

1. build the prompt view (`build_prompt_view`): system prompt plus a trimmed
   view of the recent window (see §4.1 — the memory is **not** text in the
   prompt; it is a KV prefix),
2. render through the chat template and apply the grammar,
3. stream the generation, capturing raw output,
4. parse tool calls (native parse, fallback `jerry_toolparse_split`),
5. execute tools, append results as tool messages, repeat until a final text
   answer or `max_steps`,
6. append everything to the JSONL session log.

Callbacks (`agent_callbacks_t`) are `on_token`, `on_tool_call`,
`on_tool_result`, `on_assistant_message`, `on_stats`, `on_emotion`,
`on_progress`, and `take_injected_user` — the last is the commit point where a
UI can inject a queued user message *mid-turn*, before the next step's prompt is
assembled.

Cancellation is cooperative: `agent_cancel()` sets an atomic that the turn loop,
the generation `should_stop` hook and a running `bash` tool all poll at
boundaries (`llama_decode` itself cannot be aborted). The turn returns
`AGENT_TURN_CANCELLED`; the loop keeps running and the next turn works.

`agent_run_turn_deferred_persist()` + `agent_persist_memory()` split the
potentially slow register write off the turn boundary so the UI can accept the
next prompt first.

Default system prompt: `agent_default_system_prompt()` → *"You are a helpful
assistant."* Overridable with `--system` / `--system-file` or
`$JERRY3_SYSTEM_PROMPT` / `$JERRY3_SYSTEM_FILE`.

### 3.1 Tools — `src/tools.c`

| Tool | Behaviour |
|---|---|
| `read` | read a text file, optionally a line range |
| `write` | create or overwrite a file |
| `edit` | exact text replacement over an `edits[]` array; fails without touching the file if any `oldText` is missing, ambiguous or overlapping |
| `bash` | run a shell command; 10 s default timeout, 120 s max, killed by process group on cancel |
| `todo_write` | replace the whole todo list; each item is `{content, status: pending\|in_progress\|completed}`, optional `activeForm` (present-continuous label) and optional `priority` (low\|medium\|high). At most one item may be `in_progress`. Completing an item is just writing it back as `completed` |
| `todo_read` | return the current list as the same JSON array `todo_write` takes |

The todo tools follow the standard `TodoWrite`/`TodoRead` shape (`content` /
`status` / `activeForm`), with `priority` as a local extension; the legacy
`completed` boolean is still accepted when `status` is absent. There is no
`ls` tool — `bash` covers directory listing, and a dedicated listing tool just
burned a turn.

All paths are resolved against a workspace root (`jerry_tools_set_workspace`)
and lexically normalised so `..` cannot escape it. Tool output is capped at
32 KiB. `edit` refuses files over 4 MiB.

### 3.2 Session log — `src/session.{c,h}`

Append-only JSONL in `$JERRY3_SESSION_DIR` or `~/.jerry3/sessions/`
(`session_append_message`, `session_append_tool_call`,
`session_append_tool_result`). `session_load_messages` reloads a log into a
message list, so a session can be resumed. `src/json_util.c` is the minimal
JSON reader/writer the harness needs (no external dependency).

### 3.3 Sleep consolidation — `agent_sleep_consolidate`

Replays session JSONL log(s) through gated 256-token TTT chunks, checkpointing
the register and a per-file byte watermark (`~/.jerry3/sleep_watermark.txt`)
after each chunk, so it is resumable and idempotent. `JERRY3_SLEEP_FLUSH_PARTIAL`
flushes a trailing partial chunk. This is the "neocortex" path: repeated
experience ends up in the register's fast weights instead of in the prompt.

### 3.4 TTT on documents / datasets — `agent_ttt_corpus_consolidate`

`jerry3 ttt -m <gguf> --corpus <path>` (or `sleep --corpus`, `--corpus` is
repeatable) runs the *same* gated 256-token TTT chunk pipeline, checkpointing,
watermark and register neocortex update as sleep, but its input is arbitrary
corpus files instead of the session log:

```sh
./jerry3 ttt -m model.gguf --corpus ~/docs/plan.md --corpus data.jsonl
JERRY3_CLS_TTT_GATE=0 ./jerry3 ttt -m model.gguf --corpus ~/datasets/sft/   # train every chunk
```

Collection (`sleep_collect_corpus`): a directory is walked recursively
(dotfiles and binaries skipped by a NUL-byte sniff, entries sorted), a file is
taken as-is. Formats:

| input | handling |
|---|---|
| `.jsonl` / `.ndjson` | one record per line, parsed into role text (`sleep_jsonl_record`): session-log `{type, content}`, plus `{prompt, completion}`, `{instruction, input, output}`, `{question, answer}`, `{text}` and `{messages: [{role, content}]}` |
| `.json` | one record or an array of records (≤ 48 MiB; skipped on resume when the file length matches the watermark) |
| anything else (`.txt`, `.md`, code, …) | plain text, fed verbatim |

Record shapes are flattened to `role: content\n` lines before chunking
(`user`/`assistant`/`tool`/`doc`), so a dataset and a document land in the same
TTT chunker. Resume is the sleep watermark (`$JERRY3_SLEEP_WATERMARK`, keyed by
absolute path) with per-chunk offsets for text/JSONL; a re-run with the same
watermark is idempotent. Running again from scratch (another epoch) means
pointing `JERRY3_SLEEP_WATERMARK` at a new file and/or deleting it. If the
session dir has no register yet, the first chunk bootstraps one with a plain
`memory_ingest` (no TTT) so the neocortex plan exists. The register lives in
the session dir (`--session-dir`), so the adapters trained here are the ones
the agent attaches on its next turn; the hippocampus is only touched by that
bootstrap ingest. Knobs: `JERRY3_CLS_TTT_GATE=0` disables the habituation gate
(trains even low-novelty chunks), `JERRY3_CLS_TTT_CHUNK_TOKENS`,
`JERRY3_CLS_TTT_LR`, `JERRY3_SLEEP_FLUSH_PARTIAL=1` for the trailing partial
chunk. Cost is the dual NPU-forward / GPU-backward pass per chunk — roughly
90 s per 256-token chunk for a 24-layer 1B model on Adreno in the smoke test.

---

## 4. Memory — working window + CLS-v2 register

Three mechanisms. Two are always on (the window and the register); the third
(fast weights) only updates during sleep.

### 4.1 Working memory: the trimmed conversation window

`ctx->messages` is the live transcript. What the model sees is a *view* of it
(`build_prompt_view`), trimmed to fit the context, in this order:

- the reserved hippocampus prefix slot is subtracted first (§4.3),
- then an output reserve (`JERRY3_OUTPUT_RESERVE`, default 2048),
- then trimming stages, oldest first: drop whole user exchanges (sliding
  window), drop the oldest assistant+tool groups inside a long tool loop,
  shrink/drop the exact excerpt, then middle-elide over-long message bodies
  (halving the cap). Trimming never modifies `ctx->messages` — only the view.

The most recent assistant+tool group is always kept whole until the final
stage, and even then only elided.

When the transcript reaches `JERRY3_COMPACT_TOKENS` (default 40000),
`agent_maybe_compact()` asks the model for a structured handoff — Current
state / Plan and current step / Established facts / Decisions / Open questions /
Next action — and reseeds the window with `system + handoff + last user
message`. `ctx->compactions` is the window-generation counter that freezes and
re-materialises the hippocampus prefix.

### 4.2 Durable tier: the CLS-v2 register

`src/memory.c` wraps libclsv2 and owns one **O(1)** register: budget
`CLSV2_DEFAULT_BUDGET_BYTES` (32 MiB, `$JERRY3_CLS_BUDGET_BYTES`), independent
of `n_ctx`, of how many tokens were ingested and of session length.

- **hippocampus** (≤ 10 % of the budget) — bounded episodic token store, default
  4096 tokens / 48 spans (`$JERRY3_HIPPO_TOKENS`, `$JERRY3_HIPPO_SPANS`),
- **neocortex** (≤ 90 %) — packed INT8 LoRA fast weights,
- **spill** — calibrated whole-symbol Bloom boundary (BLAKE2b) that decides when
  a query must escalate,
- **crypto** — BLAKE2b + HMAC isolation tag, so a register loaded from the wrong
  model/repo fails closed.

Every agent turn is ingested (`agent_mem_ingest` → `memory_ingest`, for user,
assistant and tool content alike; split at `ingest_chunk_bytes` = 4096 on
line/space/UTF-8 boundaries, first chunk `clsv2_prefill_ex`, later ones
`clsv2_update_diff_ex`), and persisted at the end of the turn to
`<session_dir>/cls_register.bin` (atomic, `CLSV2REG` v1). On start,
`memory_load` verifies the repo-id hash and the HMAC tag before adopting it.

`memory_status` reports the live numbers (register bytes, hippocampus tokens,
spans retained/evicted, evicted symbols, last spill decision).

### 4.3 How the register reaches the model — a KV prefix, not prompt text

This is the part that is easy to get wrong: **the hippocampus is never decoded
into the prompt.** `memory_query()` does decode it into `memory_context_t.text`,
but the agent uses that only for its size and the log line — no memory text is
injected.

What the model actually gets is the bounded hippocampus token store
materialised as a **native KV prefix** at the front of the session context
(`jerry_llm_session_cls_prefix`), cached per register version and adapter
generation. Its slot is reserved up front — hippocampus rounded up to 512,
pad-filled (`jerry_llm_session_cls_prefix_slot`) — and the prompt is budgeted
against the slot, not the token count. The prefix is frozen inside a window and
re-materialised only at a compaction boundary (`cls_prefix_window !=
compactions`) or when the attached adapters change.

### 4.4 Escalation: spill boundary → exact re-read

`memory_query()` runs the Stage-4 spill decision on the identifiers
(`clsv2_site_extract`) found in the last user message. If the queried symbol was
evicted or capacity was exceeded, `needs_exact` is set and the agent re-reads
the exact source — a bounded excerpt from a recent `read` file or tool result
(`src/escalate.c`, `ESCALATE_EXCERPT_MAX` 1024 B) — and puts it in the **system
message** behind a "memory capacity was exceeded" notice. That excerpt is the
only text ever injected by the memory system.

### 4.5 Fast weights (neocortex): sleep only

The register's INT8 LoRA adapters are attached to generation whenever they are
non-zero (`agent_cls_sync_register` → `jerry_llm_session_cls_attach_adapters`,
exported as a multi-target GGUF LoRA at `~/.jerry3/cls_neocortex_lora.gguf`).

They are only *updated* by TTT, and TTT does not run during the day.
`agent_cls_ttt_enabled()` is true in sleep mode (`jerry3 sleep` /
`agent_sleep_consolidate`) or when `JERRY3_CLS_TTT=1` explicitly restores the
old every-chunk daytime behaviour. Daytime is hippocampus ingest only.

Sleep replays the session logs through gated 256-token TTT chunks and
checkpoints the register plus a per-file byte watermark after each chunk, so it
is resumable and idempotent (`JERRY3_SLEEP_FLUSH_PARTIAL` flushes a trailing
partial chunk). Gating knobs: `JERRY3_CLS_GPUTTT` (dual NPU-forward /
GPU-backward LoRA TTT), `JERRY3_CLS_TTT_GATE`, `JERRY3_CLS_TTT_MIN_NOVELTY` /
`..._ASSISTANT_MIN_NOVELTY` (shingle-novelty habituation — a chunk that is not
novel enough does not train), `JERRY3_CLS_TTT_CHUNK_TOKENS`, `JERRY3_CLS_TTT_LR`,
`JERRY3_CLS_PREFIX_REFRESH_TOKENS`.

> Note: the comment above `agent_cls_ttt_enabled()` in `src/agent.c` still says
> TTT is "on by default, JERRY3_CLS_TTT=0 disables". That describes an earlier
> behaviour — the implementation right below it is sleep-only.

### 4.6 Turning it off

`jerry3 agent --no-cls` / `jerry3 ui --no-cls` disables the register, the
hippocampus prefix and escalation. The conversation window is still trimmed and
compacted — there is no full-transcript mode.

---

## 5. Affect — probe (`src/emotion.c`) and homeostat (`src/homeostat.c`)

### 5.1 Probe

24 emotion directions (`assets/emotions/index.json`, one `QMAPVEC1` per state,
24 states: amused, apologetic, bored, calm, confused, content, curious,
embarrassed, eureka, excited, focused, grateful, grumpy, hopeful, pleased,
proud, relieved, scheming, skeptical, surprised, thinking, tired, upset,
worried).

Per probe tick the capture hook reads the residual at each layer of the probe
band (`probe_band` in the index; `floor(0.25L)..floor(0.90L)` → 7..25 for a
28-layer model), computes `delta[l] = snap[l] − snap_base[l]` and scores

```
score[e] = mean over band layers of cos(delta[l], d_e[l])
```

with `d_e` the per-state unit-RMS direction. `j3_emotion_top_text` formats the
top-3 readout (`"thinking 0.42 · curious 0.31 · focused 0.22"`),
`j3_emotion_write_state` atomically writes the parseable state file
(`$JERRY3_EMOTION_STATE` or `~/.jerry3/emotion_state.json`).

Assets are built by `scripts/` — `build_emotions.py` (capture → unit-RMS
contrast vs `neutral.txt`), `center_emotions.py` (α=0.7 centering across the 24
states), `validate_emotions.py`, all sharing `vecfmt.py`. The shipped basis is
**centered07** (the pre-centering capture is kept in `assets/emotions/raw/`).

### 5.2 Homeostat

`j3_homeostat_step()` takes the 24 scores once per tick and decides whether a
correction is warranted. Nothing is injected while the model sits inside its
healthy band.

```
EMA (ema_beta) → z = (ê − μ)/σ, μ/σ from the calibration file
fast path : |z| ≥ band_k (3.5) → active; |z| ≤ restore_k (1.0) → inactive
            |z| ≥ spike_k (4.5) → immediate + hold spike_hold (8) ticks
slow path : EMA(slow_beta 0.01) vs baseline, |z_slow| ≥ drift_k (2.5) after
            drift_warm (64) ticks — catches slow accumulation
output    : weights w_e ∈ [−1,1], gain g = max|w_e| ∈ (0,1],
            effective amplitude = amp_max (0.05) · g
```

A correction is `c = Σ w_e·sign·d_e`, installed in place
(`j3_steer_set`) with a dynamic per-token gain (`j3_steer_set_gain`, no graph
rebuild). Defaults live in `j3_homeostat_cfg_defaults()`; the shipped
calibration (`assets/emotions/homeostat.json`, 6 neutral prompts, 313 ticks)
pins the control block above and the per-state μ/σ. Re-calibrate with
`scripts/calibrate_homeostat.py`.

---

## 6. Interface — `src/ui/` + `src/ui_cli.c`

`src/ui/` is model-independent (no `llama.h`, no `agent.h`) — it draws from a
plain `ui_state_t` through a `ui_hooks_t` seam, which is what makes it testable
with the model-free `ui_demo`.

Modules: `ui.c` (lifecycle, 10 fps loop, render orchestration, keys, slash
commands), `layout.c`, `room3d.c` (software 3D braille room: walls, desk, CRT
monitor, wall todo board, hands, choreography; auto-disables if frame time
exceeds 80 ms), `room_gpu.c` + `room_raster.comp` (optional Adreno Vulkan
compute rasterizer, compiled by `glslc` when available, CPU fallback
otherwise), `face_art.c` (loads `assets/faces/*.json` — an ink grid plus 6-hex
per-cell colours — and morphs particles between expressions, with blink and
talking mouth frames), `face_panel.c` (provider seam + placeholder),
`btext.c` (3×5 braille subpixel text), `text.c`, `theme.c` (31 colour slots,
dark/light, `COLORFGBG` detection), `feed.c` (full event feed), `todo.c`
(side column in the no-face layout), `input_bar.c` (3-row input), `status.c` (legacy status-bar
drawer, unused).

Screen composition: the room (or the full feed) fills everything above a
permanent 3-row input bar. `/log` swaps room ↔ feed.

Keys: `F3`/`Ctrl+R` log, `F4` tool expand, `Tab`/`Shift-Tab` queue focus,
`Space` page dialogue, `Esc` interrupt (cancels the turn in place), `Ctrl+C`
quit.
Slash commands: `/log [on|off]`, `/theme [dark|light|auto]`,
`/face [show|hide|toggle]`, `/chat_threshold <n>`, `/help`, `/quit`.

`ui_cli.c` feeds it: streaming tokens → feed, `todo_write` → the wall todo board in the room (a side column when the face/room is hidden),
`on_stats` → context tokens / tok/s, `on_emotion` → smoothed readout +
dominant-state expression (15 % hysteresis, 450 ms sustained), `on_progress` →
determinate progress bar during consolidation. Queued prompts persist to
`~/.jerry3/queued_messages.txt`. stdout/stderr are redirected to
`$JERRY3_UI_LOG` or `~/.jerry3/ui.log` so curses owns the terminal.

---

## 7. Build graph — `CMakeLists.txt`

| Target | Contents |
|---|---|
| `llama` (+ `ggml*`) | `vendor/llama.cpp-omni` as a static subproject |
| `clsv2` | `vendor/cls/src/*.c` (+ `-mavx2 -mfma` on x86_64, ZLIB when found) |
| `jerry_cls_bridge` | `vendor/llama.cpp-omni/tools/clsv2/{llama-clsv2.cpp,llama-clsv2-gputtt.cpp}` against `clsv2` + `llama` |
| `jerry_core` | `chat.c`, `chat_shim.cpp`, `toolparse.c`, `session.c`, `tools.c`, `util.c`, `json_util.c`, `emotion.c`, `homeostat.c`, `memory.c`, `escalate.c`, `src/jinja/*` |
| `jerry_chat_native` | the `common/chat*` subset of the fork + `src/chat_native*.cpp` |
| `jerry_ui` | `src/ui/*.c`, plus the `room_raster.comp` → SPIR-V custom command when `glslc` exists |
| `jerry3` | `main.c`, `llm_jerry.c`, `cls_bridge.cpp`, `agent.c`, `agent_cli.c`, `ui_cli.c` (or `ui_cli_stub.c` when `JERRY3_UI=OFF`) |
| tests | `test_toolparse`, `test_session`, `test_tools`, `test_chat`, `test_chat_native`, `test_memory`, `test_escalate`, `test_emotion`, `test_homeostat`, `render_chat`, `test_clsv2` |

Options (default = the phone configuration; turn the first two OFF for a
desktop/CI build):

```
JERRY3_HEXAGON  ON   Hexagon HTP backend
JERRY3_VULKAN   ON   Vulkan backend (Adreno GPU-TTT + room rasterizer)
JERRY3_OPENMP   ON
JERRY3_UI       ON   ncurses TUI (OFF swaps in the headless stub)
```

`jerry3` links with `-pthread -Wl,-z,now -Wl,-z,relro`.

Model-free tests need no model; `test_chat`, `test_chat_native` and
`render_chat` take a GGUF path at runtime.

---

## 8. Hexagon / NPU runtime

`npu-libs/` next to the binary holds two different classes of file, and the
distinction matters for anyone building this:

- **Android/Qualcomm vendor libraries** — `libcdsprpc.so`, `libadsprpc.so`,
  `libvmmem.so`, `vendor.qti.hardware.dsp-V1-ndk.so`, `libhidlbase.so`,
  `libhardware.so`, `libutils.so`, `libcutils.so`, `libbinder_ndk.so`,
  `libdmabufheap.so`. These are already on the device. They are **not**
  redistributed with this repository. `scripts/fetch-npu-libs.sh` copies them
  out of the ROM on the device you are building on, and `make` runs it
  automatically (`make npu-libs`).
- **Hexagon DSP skeletons** — `libggml-htp-v79.so` (plus `.matmul.so`,
  `.mmid.so`, `.mmid_mmnx.so`, `.topk.so` variants and other arch builds).
  These are the module FastRPC loads: the backend resolves
  `libggml-htp-v<arch>.so` for the *autodetected* Hexagon arch (v73…v85) from
  `GGML_HEXAGON_LIBHTP_DIR`, then `<exe_dir>/npu-libs`, then the module dir.
  They must be **built from `vendor/llama.cpp-omni/ggml/src/ggml-hexagon/htp`
  with the Qualcomm Hexagon SDK** (`HEXAGON_SDK_ROOT`, `hexagon_fun.cmake`,
  `build_idl`) — that SDK is not available on-device, so `fetch-npu-libs.sh`
  only reports whether they are present. See `vendor/VENDOR.md`.

CPU-only runs need neither (`-dev CPU`).

### 8.1 Custom HVX kernels — `scripts/htp-custom/`

`make` (`npu-libs` → `scripts/htp-custom/setup.sh`) builds the hand-written
Hexagon v79 HVX kernels into the skeleton. It needs
`npu-libs/libggml-htp-v79.so.orig` (the **pristine** skeleton, supplied by the
user — no Qualcomm binaries are redistributed) and only Termux toolchain:
`clang -target hexagon -mv79 -mhvx=v79`, `ld.lld`, `llvm-objcopy`.

`patch_htp.py` assembles `custom_moe_down.c`, injects it into a code cave in
the skeleton's `.text` (replacing the original top-k/MM dispatch region),
fixes the PC-relative function pointers, and recomputes the SWIV CRC32 — the
same field the vendored `htp-swiv.py` writes. There is no signature to bypass:
the backend enables unsigned modules on purpose
(`DSPRPC_CONTROL_UNSIGNED_MODULE`, `ggml-hexagon.cpp`).

Measured on a Snapdragon 8 Elite (Hexagon v79):

| op | before | after |
|---|---|---|
| MoE down `MUL_MAT_ID` (`Q3_K`, 512×2048, 16 experts) | 265 µs/layer | 135 µs/layer (~32 → ~53 GB/s) |
| MoE gate+up `MUL_MAT_ID_NX` | 301 µs/layer | 270 µs/layer |
| `MUL_MAT_NX` (attn QKVG, shared-expert gate+up) | 43 µs/op | 36 µs/op |

Pure decode compute: 34.7 → 30.6 ms/token, 28.8 → 32.7 tok/s (+13.9 %),
bit-exact (`--temp 0` 48-token output byte-identical). Full numbers, the
kernel source and the profiling notes are in `scripts/htp-custom/README.md`.

Patching the DSP library voids warranties and may violate device terms; not
affiliated with or endorsed by Qualcomm. The build is best-effort: if the
toolchain or the pristine skeleton is missing, `make` reports it and carries
on.

---

## 9. Environment variables

Runtime (`src/llm_jerry.c`, `src/agent*.c`, `src/ui_cli.c`):

| Variable | Effect |
|---|---|
| `JERRY3_N_CTX`, `JERRY3_DECODE_RESERVE`, `JERRY3_HIPPO_NATIVE_BUDGET` | main KV sizing: default is hippocampus budget + decode reserve |
| `JERRY3_HIPPO_TOKENS`, `JERRY3_HIPPO_SPANS` | hippocampus token-store cap / episodic spans (default 4096 / 48) |
| `JERRY3_CLS_BUDGET_BYTES` | register budget (default 32 MiB) |
| `JERRY3_CLS_TTT`, `JERRY3_CLS_GPUTTT` + `_RANK`/`_LR`/`_LAYERS`/`_LORA`/`_SLAB_DIR` | TTT and its geometry. `JERRY3_CLS_TTT=1` runs TTT outside sleep; otherwise TTT is sleep-only |
| `JERRY3_CLS_TTT_GATE`, `_MIN_NOVELTY`, `_ASSISTANT_MIN_NOVELTY`, `_CHUNK_TOKENS`, `_LR` | consolidation gate and chunking |
| `JERRY3_CLS_PREFIX_REFRESH_TOKENS` | hippocampus prefix refresh threshold |
| `JERRY3_KV_TYPE`, `JERRY3_KV_UNIFIED`, `JERRY3_N_SEQ_MAX`, `JERRY3_N_BATCH`, `JERRY3_N_UBATCH` | context construction |
| `JERRY3_TEMP`, `JERRY3_TOP_P`, `JERRY3_REPEAT_PENALTY`, `JERRY3_SEED`, `JERRY3_N_PREDICT`, `JERRY3_MAX_STEPS` | sampling / loop defaults |
| `JERRY3_SESSION_DIR`, `JERRY3_SLEEP_WATERMARK`, `JERRY3_SLEEP_FLUSH_PARTIAL` | session log and consolidation state |
| `JERRY3_SYSTEM_PROMPT`, `JERRY3_SYSTEM_FILE` | system prompt |
| `JERRY3_EMOTIONS_DIR`, `JERRY3_EMOTION_STATE` | emotion vectors, state JSON path |
| `JERRY3_FACES_DIR`, `JERRY3_ROOM`, `JERRY3_ROOM_GPU`, `JERRY3_ROOM_DEBUG`, `JERRY3_UI_LOG` | UI assets and rendering |
| `JERRY3_FACE_EXPR`, `JERRY3_FACE_BLINK`, `JERRY3_FACE_TALK`, `JERRY3_FACE_LOADER`, `JERRY3_FACE_LOD`, `JERRY3_FACE_MORPH*`, `JERRY3_FACE_ASSEMBLY`, `JERRY3_FACE_ORDER_SEED` | face animation overrides (debug) |
| `JERRY3_DECODE_PROBE`, `JERRY3_DECODE_PROBE_LOG` | per-decode probe logging |
| `JERRY3_OUTPUT_RESERVE`, `JERRY3_COMPACT_TOKENS`, `JERRY3_FA` | window budgeting / flash-attention switch |
| `JERRY3_TERMUX_BUDGET_MIB` | RAM budget used by the KV-type heuristic |

NPU (`vendor/llama.cpp-omni/ggml/src/ggml-hexagon`): `GGML_HEXAGON_LIBHTP_DIR`,
`GGML_HEXAGON_VERBOSE`, `GGML_HEXAGON_OPBATCH`, `_OPQUEUE`, `_OPPOLL`,
`_OPFUSION`, `_OPLOWER`, `_OPFILTER`, `_RT_REPACK`, `_PROFILE`, `_ETM`,
`_NHVX`, `_NHMX`.

`JERRY3_CROSSKV*` still appears in `src/llm_jerry.c` behind a hardcoded
`const int use_crosskv = 0;` — that feature was removed and the code path is
dead. It does nothing.

---

## 10. Repository map

```
src/                    C/C++ sources (see the table in §7)
src/ui/                 model-independent ncurses UI
src/jinja/              minimal Jinja engine (extracted from the fork)
vendor/llama.cpp-omni/  llama.cpp fork: HTP backend, MiniCPM5 MoE, J3 hooks
vendor/cls/             CLS-v2 C core (MITNC-1.0)
assets/emotions/        24 QMAPVEC1 state directions, probe sentences, index,
                        homeostat calibration; raw/ = pre-centering capture
assets/faces/           face art grids (JSON: ink grid + per-cell 6-hex colour)
scripts/                asset pipeline (build/center/validate_emotions,
                        calibrate_homeostat, vecfmt), fetch-npu-libs.sh,
                        htp-custom/ (HVX kernels + binary patcher)
docs/                   this document; docs/images/ = screenshots
npu-libs/               LOCAL ONLY (gitignored) — see §8
deprecated/             LOCAL ONLY (gitignored) — removed systems, old design
                        notes, gate evidence, scratch
```

---

## 11. What is deliberately not here

- **Cross-KV / reader-model translation** — an experimental path that mapped a
  small reader model's KV into the main model's KV space. Removed. Only dead
  env-var reads and a hardcoded-off branch remain in `llm_jerry.c`; the
  research harnesses, the salience graph header and the design notes are in
  `deprecated/`.
- **Roles / rooms / characters / `/role`** — persona switching. Removed; there
  is one agent with one system prompt.
- **The patch series** — the fork edits are applied in place in
  `vendor/llama.cpp-omni`; there is no `patches/` directory. See
  `vendor/VENDOR.md` for what was changed.
- **Internal design notes and gate evidence** — the per-workstream design
  documents, ledger, wave reviews and captured logs are in `deprecated/`.
