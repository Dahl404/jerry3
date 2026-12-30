#!/usr/bin/env bash
# Rebuild + install the patched Hexagon v79 DSP library.
#
#   ./build_and_install.sh              # default: verified bit-exact build
#   ./build_and_install.sh --fast-sort  # also swap the top-k (NOT bit-exact, see README)
#
# Always regenerates from npu-libs/libggml-htp-v79.so.orig, so it is idempotent.
# Run by `make htp-kernel` (and by scripts/htp-custom/setup.sh) on Android.
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$(dirname "$DIR")")"          # <repo>/scripts/htp-custom -> <repo>
LIBS="${JERRY3_NPU_LIBS_DIR:-$ROOT/npu-libs}"
ORIG="$LIBS/libggml-htp-v79.so.orig"

[ -f "$ORIG" ] || { echo "missing pristine $ORIG"; exit 1; }

ENV_CAVE=(env CAVE=sort128 EXTRA_DEFS="OMIT_TOPK OMIT_MV2D")
ONLY="mm_id,mv_id_nx,mm_nx"

if [ "${1:-}" = "--fast-sort" ]; then
    # Fast HVX top-k replaces sort256_top_k_hvx (19.8 KB cave).  Numerically it
    # diverges from the reference bitonic sort on exact ties, so the text stream
    # drifts after ~60 tokens.  ~0.5 ms/token faster; NOT bit-exact.
    ENV_CAVE=(env EXTRA_DEFS="OMIT_MV2D")
    ONLY="mm_id,mv_id_nx,mm_nx"
fi

cd "$DIR"
"${ENV_CAVE[@]}" python3 patch_htp.py --only="$ONLY"

chmod 755 "$LIBS/libggml-htp-v79.so"
echo
echo "installed: $LIBS/libggml-htp-v79.so"
llvm-nm -S --numeric-sort "$LIBS/libggml-htp-v79.so" 2>/dev/null | grep custom_ || true
