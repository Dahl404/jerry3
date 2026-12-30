#!/usr/bin/env bash
# Jerry-3 — populate npu-libs/ from the device this binary will run on.
#
# npu-libs/ is local-only runtime data (gitignored). It holds two very
# different kinds of file:
#
#  1. Android/Qualcomm vendor libraries (libcdsprpc.so, libhidlbase.so, ...).
#     These are already on every Android phone that has an ADSP. They are NOT
#     ours and are NOT redistributable, so this script reads them straight out
#     of the ROM on the device we are building/running on and copies them here.
#     Nothing is downloaded and nothing leaves the device.
#
#  2. The Hexagon HTP DSP skeletons (libggml-htp-v79.so, ...). These are built
#     from the vendored fork's ggml-hexagon/htp tree and require the Qualcomm
#     Hexagon SDK (HEXAGON_SDK_ROOT + hexagon_fun.cmake + build_idl), which is
#     not available on-device. They are also arch/firmware specific and, for
#     v79, carry hand-written HVX kernels binary-injected on top of the
#     skeleton. This script cannot create them: it only reports whether they
#     are present.
#
# Usage:
#   scripts/fetch-npu-libs.sh               fill gaps (default, --ensure)
#   scripts/fetch-npu-libs.sh --ensure      same: copy what is missing, never clobber
#   scripts/fetch-npu-libs.sh --check       report only, exit 1 if incomplete
#   scripts/fetch-npu-libs.sh --force       re-copy vendor libs even if present
#   scripts/fetch-npu-libs.sh --quiet       suppress the informational output
#
# Search path for vendor libs (first readable copy wins):
#   $JERRY3_ROM_LIB_DIRS (space-separated override) >
#   /vendor/lib64/hw /vendor/lib64 /system/lib64/hw /system/lib64 >
#   /odm/lib64 /odm/lib64/hw > $PREFIX/lib (Termux)
#
# Exit codes: 0 ok, 1 something is still missing (--check), 2 usage/setup error.
set -u

REPO=$(cd "$(dirname "$0")/.." && pwd)
NPU_DIR=${JERRY3_NPU_LIBS_DIR:-$REPO/npu-libs}

MODE=ensure
FORCE=0
QUIET=0
for arg in "$@"; do
    case "$arg" in
        --ensure) MODE=ensure ;;
        --check)  MODE=check ;;
        --force)  MODE=ensure; FORCE=1 ;;
        --quiet|-q) QUIET=1 ;;
        -h|--help) sed -n '2,36p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "fetch-npu-libs: unknown option '$arg' (try --help)" >&2; exit 2 ;;
    esac
done

say() { [ "$QUIET" = 1 ] || echo "$@"; }

# Vendor libraries the HTP/FastRPC path needs at runtime.
VENDOR_LIBS="
libcdsprpc.so
libadsprpc.so
libvmmem.so
vendor.qti.hardware.dsp-V1-ndk.so
libhidlbase.so
libhardware.so
libutils.so
libcutils.so
libbinder_ndk.so
libdmabufheap.so
"

if [ -n "${JERRY3_ROM_LIB_DIRS:-}" ]; then
    SEARCH="$JERRY3_ROM_LIB_DIRS"
else
    SEARCH="/vendor/lib64/hw /vendor/lib64 /system/lib64/hw /system/lib64 /odm/lib64/hw /odm/lib64"
    [ -n "${PREFIX:-}" ] && SEARCH="$SEARCH $PREFIX/lib"
fi

# Are we on a device that even has a vendor partition? (desktop/CI: skip)
have_rom=0
for d in $SEARCH; do
    [ -d "$d" ] && have_rom=1 && break
done

have_htp() {
    # arch variants: libggml-htp-v79.so, .matmul.so, .mmid.so, .topk.so, ...
    set -- "$NPU_DIR"/libggml-htp-*.so
    [ -e "$1" ]
}

say "npu-libs dir: $NPU_DIR"

if [ "$have_rom" = 0 ] && [ ! -d "$NPU_DIR" ]; then
    say "fetch-npu-libs: no Android vendor partition here (desktop/CI build)."
    say "fetch-npu-libs: npu-libs/ is not needed for a CPU-only build — skipping."
    exit 0
fi

mkdir -p "$NPU_DIR" 2>/dev/null
if [ ! -d "$NPU_DIR" ] || [ ! -w "$NPU_DIR" ]; then
    echo "fetch-npu-libs: cannot write to $NPU_DIR" >&2
    exit 2
fi

missing_vendor=0
copied=0
kept=0
reported_origin=""

# ---- vendor libraries ---------------------------------------------------
for lib in $VENDOR_LIBS; do
    dst="$NPU_DIR/$lib"
    if [ -s "$dst" ] && [ "$FORCE" = 0 ]; then
        kept=$((kept + 1))
        continue
    fi

    src=""
    for d in $SEARCH; do
        if [ -r "$d/$lib" ]; then src="$d/$lib"; break; fi
    done

    if [ -z "$src" ]; then
        missing_vendor=$((missing_vendor + 1))
        echo "fetch-npu-libs: MISSING vendor lib: $lib (not readable in any of: $SEARCH)" >&2
        continue
    fi

    # cp -L: follow the vendor symlink to the real file so npu-libs/ is
    # self-contained (we cannot rely on /vendor being reachable from the
    # dynamic linker's view once LD_LIBRARY_PATH points at npu-libs/).
    if [ "$MODE" = check ]; then
        say "  would copy $lib  <- $src"
        continue
    fi

    if ! cp -L "$src" "$dst.tmp" 2>/dev/null; then
        echo "fetch-npu-libs: FAILED to copy $src" >&2
        rm -f "$dst.tmp"
        missing_vendor=$((missing_vendor + 1))
        continue
    fi

    # Integrity: must be a non-empty aarch64 ELF shared object.
    size=$(wc -c < "$dst.tmp" | tr -d ' ')
    magic=$(dd if="$dst.tmp" bs=1 count=4 2>/dev/null | tr -d '\0')
    if [ "$size" -lt 4096 ] || [ "$magic" != "$(printf '\177ELF')" ]; then
        echo "fetch-npu-libs: $src is not a usable ELF shared object — skipped" >&2
        rm -f "$dst.tmp"
        missing_vendor=$((missing_vendor + 1))
        continue
    fi
    mv -f "$dst.tmp" "$dst"
    chmod 644 "$dst" 2>/dev/null || true

    hash_src=$(sha256sum "$src" 2>/dev/null | cut -c1-16)
    hash_dst=$(sha256sum "$dst" 2>/dev/null | cut -c1-16)
    if [ "$hash_src" != "$hash_dst" ]; then
        echo "fetch-npu-libs: sha256 mismatch after copying $lib — removed" >&2
        rm -f "$dst"
        missing_vendor=$((missing_vendor + 1))
        continue
    fi

    copied=$((copied + 1))
    reported_origin="${reported_origin}$(printf '  %-38s %s  %s\n' "$lib" "$hash_src" "$src")"$'\n'
done

if [ -n "$reported_origin" ]; then
    say "copied from device (name, sha256[0:16], source):"
    printf '%s' "$reported_origin"
fi
[ "$kept" != 0 ] && say "vendor libs already present: $kept"

# ---- HTP DSP skeletons --------------------------------------------------
if have_htp; then
    say "HTP skeletons: present ($(set -- "$NPU_DIR"/libggml-htp-*.so; echo "$#" ) files)"
else
    say "HTP skeletons: MISSING (libggml-htp-*.so)"
    say "  These cannot be fetched from the device and cannot be built without the"
    say "  Qualcomm Hexagon SDK (vendor/llama.cpp-omni/ggml/src/ggml-hexagon/htp needs"
    say "  HEXAGON_SDK_ROOT + hexagon_fun.cmake + build_idl). Supply your own build of"
    say "  that tree (or the prebuilt skeleton for your HTP arch v73/v75/v79/v81/v85)"
    say "  in $NPU_DIR. See vendor/VENDOR.md."
fi

if [ "$MODE" = check ]; then
    if [ "$missing_vendor" != 0 ]; then
        echo "fetch-npu-libs: $missing_vendor vendor lib(s) missing" >&2
        exit 1
    fi
    if ! have_htp; then
        echo "fetch-npu-libs: HTP skeletons missing" >&2
        exit 1
    fi
    say "npu-libs: complete"
    exit 0
fi

if [ "$copied" != 0 ]; then
    say "npu-libs: $copied vendor lib(s) copied into $NPU_DIR"
fi
if [ "$missing_vendor" != 0 ]; then
    say "fetch-npu-libs: $missing_vendor vendor lib(s) still missing — HTP runs will fail,"
    say "  CPU-only runs (-dev CPU) are unaffected."
fi
# --ensure is a build convenience: never fail the build over runtime data.
exit 0
