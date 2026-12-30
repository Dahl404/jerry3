# Custom Hexagon v79 HVX kernels (`scripts/htp-custom/`)

Surgical, binary-level DSP kernel injection for `libggml-htp-v79.so`
(Snapdragon 8 Elite / Hexagon v79, HTP0). No Hexagon SDK, no Qualcomm
toolchain: everything is built with Termux `clang 21.1.8 -target hexagon
-mv79 -mhvx=v79` + `ld.lld` and patched straight into the signed PD.

Status: **production, bit-exact** (`build_and_install.sh` default).
Compare: `npu-libs/libggml-htp-v79.so.orig` (pristine) vs
`npu-libs/libggml-htp-v79.so` (patched).

---

## 1. What is replaced

| Op (profile name) | Model tensor | Orig | Patched | Per-token |
|---|---|---|---|---|
| `MUL_MAT_ID` (MoE down, `Q3_K`, `512×2048`, 16 experts) | `ffn_down_exps` | 265 µs/layer (~32 GB/s) | **135 µs/layer (~53 GB/s)** | 7.16 → 3.65 ms |
| `MUL_MAT_ID_NX` (MoE gate+up, 2 weights × 16 experts) | `ffn_gate_exps`/`ffn_up_exps` | 301 µs/layer | **270 µs/layer** | 8.13 → 7.29 ms |
| `MUL_MAT_NX` (attn `QKVG`, `shexp_gate_up`, blk0 gate+up) | — | 43 µs/op | **36 µs/op** | 1.16 → 0.97 ms |
| `TOP_K` (160-way router) | `ffn_moe_probs_biased` | 25 µs/layer | 25 µs/layer (unpatched) | 0.68 ms |

Pure-HTP0 decode compute (`LLAMA_MOE_SKIP_READ=1`, `-t 1`, 32 tokens,
interleaved 2×2 runs, medians):

```
orig    34.73 / 34.89 ms/token   28.8 tok/s
patched 30.58 / 30.55 ms/token   32.7 tok/s      -12.2 % time  +13.9 % tok/s
```

End-to-end with the pre-tiled sidecar + `WINDOW=76` (`-n 160`):

```
orig    prompt 48.20/46.57 ms/tok   decode 74.67/78.36 ms/tok  (13.39/12.76 tok/s)
patched prompt 44.75/45.72 ms/tok   decode 71.36/73.59 ms/tok  (14.01/13.59 tok/s)
```

End-to-end is I/O bound: compute is ~31 ms of a ~73 ms token, the rest is
UFS read + install (not overlapped yet — see §6).

Bit-exactness: `--temp 0`, 48-token generation, real sidecar I/O →
`io_g_orig.out` and `io_final.out` are **byte-identical**. (Full
`diff` = "FINAL BUILD BIT-EXACT vs ORIG".)

---

## 2. Why the original was slow

`hvx_mm_matmul_id` (0x91dc0) dispatches on `act_nrows > 1`:

```c
return hvx_mm_matmul_id_impl(octx, mmctx, act_nrows > 1 ? hvx_mm_id_tiled : hvx_mv_id_tiled);
```

During single-token decode the MoE-down activation `ffn_moe_swiglu` is
`[512, 16, 1]` → `act_nrows = 16 > 1`, so decode goes through the *batched
prefill* kernel `hvx_mm_id_tiled`, which

* ignores `n_prefetch` (`(void) n_prefetch;`), pushing one 8 KB tile at a time,
* calls `dma_queue_flush()` (full synchronous DDR barrier) after **every**
  32-row tile → 16 ct-tiles × 16 experts × 27 layers = **6,912 pipeline
  drains per token**,
* re-drains and `dma_sync_write`s per expert.

`hvx_mv_id_nx_tiled` (gate+up) splits 16 col-tiles over 6 HVX threads as
`3,3,3,3,3,1` (18 % imbalance) and drains DMA + `dma_sync_write` 32×/layer.

---

## 3. What the custom kernels do

`custom_hvx_mm_id_tiled` (`ids->ne[1] == 1`) and
`custom_hvx_mv_id_nx_tiled` both drive one shared streaming engine,
`run_moe_tiled_stream()`:

* flattens all `(expert, ct)` pairs into **one continuous `n_prefetch`-deep
  DMA read stream** across all 16 experts (no drains between experts),
* recycles each VTCM read buffer the instant its tile has been consumed
  (single ring, depth = host-allocated `n_prefetch`, currently 8),
* accumulates into a **double-buffered `vtcm_dst`** ring and emits async
  1-D/2-D DMA writes out (`dma_ring_push_2d_fast`), 8 tiles per burst,
  **no `dma_sync_write`, no `dma_queue_flush`** on the hot path,
* keeps the per-expert activation row / scale pointer cached, so the inner
  loop is just `vec_dot` + DMA push/pop,
* `ids->ne[1] == 2..4` (DSpark verification batches) goes through
  `run_moe_id_batched_stream()`: `vec_dot_32x2` (two rows per tile),
  cross-expert pipelining, async scatter writes into `[ne0, ne1, ne2]`.

`custom_hvx_mm_nx_2d_tiled` does the same for the `n_weights` = 2..4 case
(`MUL_MAT_NX`), flattening all weights × col-tiles into one stream.

`custom_sort_top_k_fallback` is a small scalar descending top-k; it is
mounted at the sacrificed `sort128_top_k_hvx` entry (see §4) so that an
unexpected caller still gets correct indices.

---

## 4. How it is injected

Hexagon PD code is position-independent and the library is unsigned
(`htp-swiv.py` only rewrites the 16-byte `SWIV` CRC32).

* **Code cave**: `sort128_top_k_hvx` @ `0x156480` (8,296 B). MiniCPM5's
  160-way router top-k goes through `sort256_top_k_hvx` (ne00 > 128), so this
  body is unused by this model — and keeping `sort256_top_k_hvx` intact is
  what preserves bit-exactness of the router. Entry gets a 4-byte
  `jump 0x156500`; the blob starts at `0x156500` (**must stay 128-byte
  aligned** — HVX vector constants are loaded with aligned `vmem`).
* **Hooks** (8-byte `immext + Rd = add(pc,##delta)` rewrite, all inside the
  same packet):

| site | function | retarget |
|---|---|---|
| `0x92310` | `hvx_mm_matmul_id` → `hvx_mm_id_tiled` | `custom_hvx_mm_id_tiled` |
| `0x93654` | `hvx_mm_matmul_id_nx` → `hvx_mv_id_nx_tiled` | `custom_hvx_mv_id_nx_tiled` |
| `0x95084` | `hvx_mm_matmul_nx` → `hvx_mm_nx_2d_tiled` | `custom_hvx_mm_nx_2d_tiled` |

  Each custom entry falls back to the original kernel via a `--defsym`
  PC-relative address when its preconditions are not met (prefill batching,
  multi-device split, unsupported tiles).
* **CRC**: `patch_htp.py` recomputes the SWIV CRC32 over `PT_LOAD` segments
  (zero-filled `memsz - filesz` gap included, as the loader does).

Blob size 6,888 B of 8,168 B available.

---

## 5. Rebuild / install

Built by `make` on Android — the `npu-libs` target runs `setup.sh`, which
calls `build_and_install.sh` when `npu-libs/libggml-htp-v79.so.orig` is
present. To run it by hand:

```sh
cd scripts/htp-custom
./setup.sh                             # same thing make runs (idempotent)
./build_and_install.sh                 # verified, bit-exact build
./build_and_install.sh --fast-sort     # + fast HVX top-k (see §7), NOT bit-exact
```

---

## 0. NOTICE — what you must supply, and what this is not

- **This directory contains no Qualcomm binaries.** It is a kernel source, a
  assembler/linker driver and a patcher. To do anything it needs the pristine
  HTP skeleton `npu-libs/libggml-htp-v79.so.orig` **that you supply yourself**
  (your own build of `ggml/src/ggml-hexagon/htp` with the Hexagon SDK, or a
  copy you already have). Neither the pristine nor the patched skeleton is
  redistributed here.
- There is **no Hexagon SDK and no Qualcomm toolchain** in the build path:
  the kernel is assembled with Termux `clang -target hexagon -mv79
  -mhvx=v79` and `ld.lld`.
- **No signature is bypassed.** The skeleton is an *unsigned* module: the
  backend opens an unsigned PD on purpose (`DSPRPC_CONTROL_UNSIGNED_MODULE`,
  `ggml-hexagon.cpp`), and the only integrity field the patcher touches is the
  SWIV CRC32 — the same CRC the vendored `htp-swiv.py` writes.
- **Not affiliated with, or endorsed by, Qualcomm** or the device OEM.
  Patching a DSP library voids warranties and may violate your device's terms
  of service; that is on you. This is research modding on hardware you own.

`patch_htp.py` is always driven from `npu-libs/libggml-htp-v79.so.orig`, so
re-running is safe and reproducible (`cmp` against the shipped lib passes).

Toolchain: Termux `clang`/`ld.lld`/`llvm-objcopy`/`llvm-nm` only. The C file
defines the `htp_tensor` / `htp_mm_context` / `htp_ops_context` layouts with
`_Static_assert(offsetof(...))` against the disassembly of the shipped
kernels, so an ABI drift fails at compile time instead of corrupting output.

Useful env for profiling:
`GGML_HEXAGON_PROFILE=1` (+ `-v`), `LLAMA_MOE_SKIP_READ=1`,
`GGML_HEXAGON_NHVX=6`.

---

## 6. Where the remaining time goes

`SKIP_READ=1` per-token DSP cycles (profile, 2114 MHz), 22.5 ms of counted ops:

| op | ms/token |
|---|---|
| `MUL_MAT_ID_NX` (MoE gate+up) | 6.7 |
| `MUL_MAT_NX` (attn QKVG + shexp) | 5.5 |
| `MUL_MAT` (3.1 of it = LM head, ~42 GB/s) | 3.9 |
| `MUL_MAT_ID` (MoE down) | 3.4 |
| `FLASH_ATTN_EXT`, `TOP_K` | 0.66 each |
| 13 micro-ops (ROPE/SET_ROWS/ADD_NX/SWIGLU/…) | ~1.9 |

The three big GEMMs are all at ~53-58 GB/s, i.e. within ~10 % of the
LPDDR5X sustained limit; 1.34 GB of streamed weights/token ⇒ ~22-25 ms is the
hard compute floor for this quantisation. End-to-end the token is ~73 ms, so
the next win is **I/O/compute overlap** (`LLAMA_MOE_MATMUL_SPLIT=N` currently
cuts host install time 5.8 s → 2.5 s but not wall time), not more kernels.

---

## 7. Dead ends (kept for the record)

* **Fast HVX top-k** (`custom_sort256_top_k_hvx`, bitonic-free 32-way
  iterative selection, 6 µs vs 25 µs/layer): output drifts from the reference
  after ~60 tokens. The reference `sort256_top_k_hvx` is a full 256-lane
  bitonic network whose ordering of *exactly equal* keys is network-dependent;
  a selection-max cannot reproduce that, and flipping the tie-break does not
  fix it either. The reference kernel is therefore left untouched
  (`--fast-sort` only for experiments). ~0.5 ms/token left on the table.
* **`custom_hvx_mv_2d_tiled`** (`attn_O_proj`, `shexp_down+add`,
  `attn_V_proj`): consistently 8 ms/token *slower*; disabled
  (`-DOMIT_MV2D`).
* **Sort256 cave** (`0x1584f0`, 19.8 KB) was the first code cave; it forces
  the top-k replacement, hence the move to the sort128 cave.
* Injecting at a 16-byte-aligned address (`0x156490`) crashes the PD
  (`dspqueue_read 0x2e`) — HVX constant alignment.
