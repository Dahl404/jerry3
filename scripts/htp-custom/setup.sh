#!/usr/bin/env bash
# Jerry-3 — build the custom Hexagon v79 HVX kernel into npu-libs/.
#
# Called by `make` on Android (the npu-libs target). Best effort by design: it
# never fails the build, it only reports what it could not do.
#
# Inputs it needs:
#   npu-libs/libggml-htp-v79.so.orig   the pristine HTP skeleton (YOU supply it;
#                                      not redistributed — see README below)
#   clang with the hexagon target, ld.lld, llvm-objcopy, python3
#
# Output:
#   npu-libs/libggml-htp-v79.so        the patched skeleton (same filename the
#                                      backend loads)
#
# Idempotent: a stamp file records the hashes of the sources and the base .so,
# so an unchanged tree is a no-op.
set -u

DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$(dirname "$DIR")")"
LIBS="${JERRY3_NPU_LIBS_DIR:-$ROOT/npu-libs}"
ORIG="$LIBS/libggml-htp-v79.so.orig"
OUT="$LIBS/libggml-htp-v79.so"
STAMP="$LIBS/.htp-kernel-v79.stamp"
QUIET=0
[ "${1:-}" = "--quiet" ] && QUIET=1

say() { [ "$QUIET" = 1 ] || echo "$@"; }

if [ ! -d "$LIBS" ]; then
    say "htp-kernel: no npu-libs/ here (desktop/CI build) — skipped"
    exit 0
fi

if [ ! -f "$ORIG" ]; then
    if [ -f "$OUT" ]; then
        say "htp-kernel: npu-libs has a skeleton but no pristine .orig —"
        say "  the custom HVX kernel can only be built from libggml-htp-v79.so.orig."
        say "  Put the unpatched skeleton there to enable it."
    else
        say "htp-kernel: no HTP skeleton in npu-libs/ — skipped (CPU-only runs unaffected)"
    fi
    exit 0
fi

# Toolchain probe: hexagon target in clang is the one that matters.
if ! command -v clang >/dev/null 2>&1 || ! clang --print-targets 2>/dev/null | grep -q hexagon; then
    say "htp-kernel: clang with the hexagon target not available — skipped"
    exit 0
fi
for t in ld.lld llvm-objcopy python3; do
    if ! command -v "$t" >/dev/null 2>&1; then
        say "htp-kernel: missing $t — skipped"
        exit 0
    fi
done

stamp_now() {
    { sha256sum "$DIR/custom_moe_down.c" "$DIR/patch_htp.py" 2>/dev/null; \
      sha256sum "$ORIG" 2>/dev/null; } | sha256sum | cut -d' ' -f1
}

want="$(stamp_now)"
if [ -f "$OUT" ] && [ -f "$STAMP" ] && [ "$(cat "$STAMP" 2>/dev/null)" = "$want" ]; then
    say "htp-kernel: up to date"
    exit 0
fi

say "htp-kernel: building custom HVX kernel into $(basename "$OUT") ..."
LOG="${TMPDIR:-$LIBS}/htp-kernel.log"
if ( cd "$DIR" && ./build_and_install.sh ) >"$LOG" 2>&1; then
    printf '%s\n' "$want" > "$STAMP"
    say "htp-kernel: installed $(basename "$OUT")"
else
    say "htp-kernel: build failed — npu-libs/ left as it was (log: $LOG)"
    tail -20 "$LOG" >&2 2>/dev/null || true
fi
exit 0
