# Jerry-3 top-level Makefile.
# Drives the CMake/Ninja build of the vendored llama.cpp-omni static
# libraries and links the single `jerry3` executable at the repo root.

BUILD_DIR ?= build
JOBS      ?= $(shell nproc 2>/dev/null || echo 4)

.PHONY: all configure npu-libs htp-kernel clean tests cls-test ui-demo

all: npu-libs jerry3

# npu-libs/ is local-only runtime data (gitignored, never published).
# On an Android device this does two things, both best-effort and both no-ops
# elsewhere:
#   1. copies the vendor libraries the HTP/FastRPC path needs out of the ROM
#      (scripts/fetch-npu-libs.sh — nothing is redistributed or downloaded);
#   2. builds the custom Hexagon v79 HVX kernel into libggml-htp-v79.so from
#      npu-libs/libggml-htp-v79.so.orig (scripts/htp-custom/setup.sh), which
#      needs clang with the hexagon target — no Hexagon SDK.
# The Hexagon DSP skeletons themselves cannot be fetched from the device; the
# pristine base is something you supply. See vendor/VENDOR.md.
npu-libs:
	@./scripts/fetch-npu-libs.sh --ensure
	@./scripts/htp-custom/setup.sh --quiet

# Rebuild just the HVX kernel (no fetch, verbose).
htp-kernel:
	@./scripts/htp-custom/setup.sh

configure:
	@test -f $(BUILD_DIR)/build.ninja || \
		cmake -S . -B $(BUILD_DIR) -G Ninja -DCMAKE_BUILD_TYPE=Release

jerry3: configure
	cmake --build $(BUILD_DIR) --target jerry3 -j$(JOBS)

# Standalone model-independent ncurses UI demo (no llama deps).
ui-demo:
	$(MAKE) -C src/ui ui-demo

tests: configure
	cmake --build $(BUILD_DIR) --target test_toolparse test_chat test_chat_native test_session test_tools test_memory test_escalate test_emotion test_homeostat -j$(JOBS)

# In-tree CLS-v2 C core test suite (vendor/cls).
cls-test: configure
	cmake --build $(BUILD_DIR) --target test_clsv2 -j$(JOBS)
	$(BUILD_DIR)/test_clsv2

clean:
	rm -rf $(BUILD_DIR) jerry3
