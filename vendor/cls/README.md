# vendor/cls — CLS-v2 C core (in-tree)

In-tree copy of the bare-metal CLS-v2 C core that backs Jerry-3's memory
(`src/memory.{c,h}`). CLS is the memory: it replaces unbounded KV/context growth
with an O(1) register.

## Contents

| Piece | What |
|---|---|
| `include/clsv2.h` | public API: engine, router (Stage 1), neocortex (Stage 2), hippocampus (Stage 3), spill (Stage 4), crypto, SIMD helpers |
| `src/clsv2_engine.c` | engine: register lifecycle, prefill/update_diff, session KV materialize/query, finalize |
| `src/clsv2_router.c` | Stage-1 ambient-surprisal router and salience signals |
| `src/clsv2_neocortex.c` | Stage-2 fast weights: LoRA adapters, AdamW, trust region, INT8 packing |
| `src/clsv2_hippocampus.c` | Stage-3 episodic token store |
| `src/clsv2_site.c` | symbol/site extraction used by the spill boundary |
| `src/clsv2_spill.c` | Stage-4 calibrated O(1) whole-symbol Bloom spill boundary |
| `src/clsv2_crypto.c` | BLAKE2b, HMAC isolation tag |
| `src/clsv2_simd.h` | NEON (aarch64) / AVX2+FMA (x86_64) / scalar selection |
| `tests/test_clsv2.c` | minimal C test suite (`make cls-test`) |

The upstream repository also carries a Python reference implementation, ctypes
bindings and a parity harness; those stay upstream and are not vendored here.

## Register layout (what the rest of the project depends on)

- default budget `CLSV2_DEFAULT_BUDGET_BYTES` = 32 MiB, O(1): independent of
  `n_ctx`, ingested token count and session length
- hippocampus: bounded token store, ≤ 10 % of the budget
- neocortex: packed INT8 LoRA fast weights, ≤ 90 % of the budget
- spill: whole-symbol Bloom boundary (BLAKE2b), used to decide when a query must
  escalate to an exact re-read

## In-tree edits

Four files are edited relative to the upstream snapshot to carry the per-token
`w_chunk` ABI: `include/clsv2.h`, `src/clsv2_engine.c`, `src/clsv2_neocortex.c`,
`tests/test_clsv2.c`. Everything else is the upstream snapshot unchanged.

## Build wiring

`CMakeLists.txt` defines the static library `clsv2` from `vendor/cls/src/*.c`
with `PUBLIC` include `vendor/cls/include`, links `m` and — when
`find_package(ZLIB)` succeeds — defines `CLSV2_HAVE_ZLIB` and links `ZLIB::ZLIB`.
`jerry_core` links `clsv2` PUBLIC, so `jerry3` and the unit tests get it
transitively. The target `test_clsv2` builds `tests/test_clsv2.c`.

```sh
make cls-test      # builds and runs build/test_clsv2
```

On x86_64 the build adds `-mavx2 -mfma` when the compiler accepts them;
otherwise `clsv2_simd.h` silently falls back to scalar.

## SHA-256 (files as vendored, after the in-tree edits)

```
e61c91ed99ba0b60304ef0706e42e63eb3d9781d757dc035ef35c3f8cb894a8c  include/clsv2.h
519303ebf2d1107b1f0e40e9fb2c0ec46a92e5a7accc567f45fcc592e8d7bc23  src/clsv2_crypto.c
7bb713e41edf97f8a0288ba2cb669feea78ad3d2b9b10fd676377d9daf83d6a6  src/clsv2_engine.c
48f6ec729d4d7decf6e7b674bd1d45464f79e4cabcd7e94f3bd757875c08e54f  src/clsv2_hippocampus.c
f14a7be44aaf20fa064307ba1345c507305d8bb6c8a4412c9663864bde1063f1  src/clsv2_neocortex.c
518987e3733dc4ceeb6473a1cbcd1c326cf31530784fc3d447965bccf50029f7  src/clsv2_router.c
2fedf669cffda82c9cd4480aea2f9d1361cb388e763b0bfdd60ce9029a2cc7a9  src/clsv2_site.c
ea14f1794c7c45fd4c1b23c550659b42ae9ede2ca287fd4dc5c5bda25d5bef78  src/clsv2_spill.c
0ddb5fd8796a4a97e3415066d8f248a86072461fa9340f48063fdbee229a6d04  src/clsv2_simd.h
2c306715ef8ece18b2ea3ceca00bec56716fe3f3704c5c4e5e33473c4388b3e3  tests/test_clsv2.c
```

## Provenance and attribution

**Design and Python reference — Symbolia.** The four-stage CLS-v2 design, the
paper, and the Python reference implementation (`hybrid_cls_v2/`, 6,134 lines)
are the upstream project:

    https://github.com/Symbolia-Assurance/hybrid-cls-v2   (HEAD a04ce55)

Upstream authorship: `Symbolia Engineering` wrote the initial release and
v0.2.0; `Veloc1tyE` wrote v0.3.0 through v0.5.0. Upstream license: MITNC-1.0.

**The C core here — this project.** Everything in `include/`, `src/` and
`tests/test_clsv2.c` is a bare-metal C11 / AArch64-NEON port of that reference
written for Jerry-3 to run on Android: 7,194 lines across seven modules. The
upstream repository has never committed it — `c_core/` has no commits there, so
it exists only as a working directory upstream. Its module layout mirrors the
reference (`router`, `neocortex`, `hippocampus`, `spill_boundary`, `engine` →
`clsv2_router.c`, `clsv2_neocortex.c`, `clsv2_hippocampus.c`, `clsv2_spill.c`,
`clsv2_engine.c`), plus two C-only modules with no Python counterpart:
`clsv2_crypto.c` (BLAKE2b + HMAC isolation tag) and `clsv2_site.c`
(symbol/site extraction).

On top of the port, this tree carries later Jerry-3 work: the per-token
`w_chunk` ABI (`clsv2_ttt_chunk_weights_ex`, in `clsv2.h`, `clsv2_engine.c`,
`clsv2_neocortex.c`, `tests/test_clsv2.c`) and a runtime-dispatched hardware
SHA-256 compression path for the isolation tag (`clsv2_crypto.c`), gated on
autodetection (`AT_HWCAP` `HWCAP_SHA2` on aarch64, CPUID `bit_SHA` on x86_64)
with the scalar FIPS 180-4 code as the always-correct fallback.

The aarch64 path uses the ARMv8 SHA-2 round instructions (`vsha256hq_u32` /
`vsha256h2q_u32`) over an explicit 64-word schedule rather than the windowed
`SHA256SU0`/`SHA256SU1` register chain: the windowed form was tried first and
gave a wrong digest (`clsv2_sha256("abc")` did not match the FIPS vector), and
the test suite only caught it once the vendored tree was rebuilt. The x86_64
SHA-NI path uses the standard `msg1`/`msg2` idiom and is **not** verified on
this project's hardware (no x86_64 machine was available); treat it as
unverified until someone runs `make cls-test` on x86.

**Why the license says MITNC anyway.** A port of an MITNC-1.0 work is a
derivative work, and MITNC Section 1 requires the notice and Section 2 (the
Anthropic exclusion) to be retained and to keep applying. So these files stay
under MITNC-1.0 and carry `SPDX-License-Identifier: LicenseRef-MITNC-1.0`.
That is a license flow-down, not a statement that Symbolia wrote this C code.

**Delta against the upstream `c_core/` snapshot.** 5 of the 10 files differ, by
about 467 lines in total: `include/clsv2.h` (46), `src/clsv2_crypto.c` (109),
`src/clsv2_engine.c` (42), `src/clsv2_neocortex.c` (73), `tests/test_clsv2.c`
(197). `clsv2_router.c`, `clsv2_site.c`, `clsv2_spill.c`,
`clsv2_hippocampus.c` and `clsv2_simd.h` are otherwise identical to that
snapshot.

All 10 files additionally carry a 4-line attribution comment directly under the
SPDX line (`C11/AArch64-NEON port and Android work for Jerry-3 (Dahl404, ...)`).
It is the only difference in those five unchanged files, and the line to
re-apply after re-copying upstream:

```c
/* SPDX-License-Identifier: LicenseRef-MITNC-1.0
 *
 * C11/AArch64-NEON port and Android work for Jerry-3 (Dahl404,
 * github.com/Dahl404), derived from the Hybrid CLS-v2 reference design
 * (github.com/Symbolia-Assurance/hybrid-cls-v2). MITNC-1.0 applies.
```

## License

The vendored files carry the upstream notice: `LICENSE` is
**MIT + NO CLAUDE (MITNC-1.0)**, `SPDX-License-Identifier: LicenseRef-MITNC-1.0`,
Copyright (c) 2026 Symbolia. Source files carry the same SPDX identifier. Note
this is *not* plain MIT — it adds an exclusion that reserves all rights against
Anthropic PBC and its affiliates. See "Provenance and attribution" above for
what that notice covers and what it does not.

## Upstream update procedure

Re-copy `include/`, `src/`, `tests/test_clsv2.c` from the upstream `c_core`
tree, re-apply the per-token `w_chunk` ABI edits, confirm `make cls-test`
passes, then update the checksums above.
