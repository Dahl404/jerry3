cmake_minimum_required(VERSION 3.22)
project(jerry3 C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ---- build options ---------------------------------------------------------
# Defaults are the phone (Termux/Android) configuration. Turn these OFF for a
# desktop dev/CI build (model-free tests, UI, agent logic) where there is no
# Hexagon NPU or Adreno Vulkan device:
#   cmake -S . -B build-dev -DJERRY3_HEXAGON=OFF -DJERRY3_VULKAN=OFF
option(JERRY3_HEXAGON "Build the Hexagon HTP backend (phone)" ON)
option(JERRY3_VULKAN  "Build the Vulkan backend (Adreno GPU-TTT on phone)" ON)
option(JERRY3_OPENMP  "Build with OpenMP" ON)
option(JERRY3_UI      "Build the ncurses phone-first UI" ON)

# ---- llama.cpp-omni as a static subproject (D1/D2) -------------------------
set(BUILD_SHARED_LIBS        OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL          OFF CACHE BOOL "" FORCE)   # required when not shared
set(GGML_HEXAGON            ${JERRY3_HEXAGON} CACHE BOOL "" FORCE)
set(GGML_HEXAGON_HOST       ${JERRY3_HEXAGON} CACHE BOOL "" FORCE)
# Adreno (Vulkan0) GPU backward pass for the CLS-v2 dual NPU-forward /
# GPU-backward TTT path (vendor/llama.cpp-omni/tools/clsv2 llama-clsv2-gputtt.cpp).
# Termux ships vulkan headers + libvulkan.so + glslc + SPIRV-Headers; the Adreno
# ICD is selected at runtime via VK_ICD_FILENAMES (point it at a JSON ICD
# manifest for your device, e.g. $HOME/vulkan-icd/adreno_icd.aarch64.json).
set(GGML_VULKAN            ${JERRY3_VULKAN} CACHE BOOL "" FORCE)
set(GGML_OPENMP             ${JERRY3_OPENMP} CACHE BOOL "" FORCE)  # static libomp.a on Termux
# Native CPU tuning only makes sense when building on the target itself;
# cross/desktop builds use the ggml default arch selection.
if(JERRY3_HEXAGON)
    set(GGML_NATIVE         ON  CACHE BOOL "" FORCE)
endif()
set(LLAMA_BUILD_COMMON      OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS       OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS       OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER      OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP         OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_UI          OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL              OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL           OFF CACHE BOOL "" FORCE)
set(LLAMA_LLGUIDANCE        OFF CACHE BOOL "" FORCE)

add_subdirectory(vendor/llama.cpp-omni llama-build EXCLUDE_FROM_ALL)

# ---- libclsv2: vendored CLS-v2 C core (hybrid-cls-v2) ---------------------
# In-tree copy of the CLS-v2 C core; see vendor/cls/README.md.
# Built as a static library and linked into jerry_core / jerry3.
find_package(ZLIB QUIET)
add_library(clsv2 STATIC
    vendor/cls/src/clsv2_crypto.c
    vendor/cls/src/clsv2_spill.c
    vendor/cls/src/clsv2_router.c
    vendor/cls/src/clsv2_neocortex.c
    vendor/cls/src/clsv2_hippocampus.c
    vendor/cls/src/clsv2_engine.c
    vendor/cls/src/clsv2_site.c
)
target_include_directories(clsv2 PUBLIC vendor/cls/include)
target_compile_options(clsv2 PRIVATE -O3 -Wall -Wextra)
# clsv2_simd.h selects NEON on aarch64 unconditionally, but AVX2 only when
# __AVX2__ is defined: without arch flags an x86 build silently falls back
# to scalar. Enable AVX2+FMA where the compiler accepts it (desktop dev/CI;
# the phone build is aarch64 and unaffected).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    include(CheckCCompilerFlag)
    check_c_compiler_flag("-mavx2" CLSV2_HAS_MAVX2)
    check_c_compiler_flag("-mfma" CLSV2_HAS_MFMA)
    if(CLSV2_HAS_MAVX2)
        target_compile_options(clsv2 PRIVATE -mavx2)
    endif()
    if(CLSV2_HAS_MFMA)
        target_compile_options(clsv2 PRIVATE -mfma)
    endif()
endif()
target_link_libraries(clsv2 PUBLIC m)
if(ZLIB_FOUND)
    target_compile_definitions(clsv2 PRIVATE CLSV2_HAVE_ZLIB)
    target_link_libraries(clsv2 PUBLIC ZLIB::ZLIB)
endif()

# ---- jerry_cls_bridge: fork tools/clsv2 LLM bridge (W26) --------------------
# The fork's clsv2_backend_t implementation (Stage-1 salience from real logits,
# Stage-2 TTT, KV materialize/query) + the dual NPU-forward / GPU-backward
# GGUF-LoRA TTT path. The fork builds this under tools/clsv2 when
# LLAMA_BUILD_COMMON/TOOLS are on; Jerry-3 keeps those OFF, so the two bridge
# TUs are compiled here against the in-tree libclsv2 (`clsv2`) and `llama`.
# `jerry_cls_bridge` needs no common/ library.
add_library(jerry_cls_bridge STATIC
    vendor/llama.cpp-omni/tools/clsv2/llama-clsv2.cpp
    vendor/llama.cpp-omni/tools/clsv2/llama-clsv2-gputtt.cpp
)
target_include_directories(jerry_cls_bridge PUBLIC
    vendor/llama.cpp-omni/tools/clsv2
    vendor/cls/include
    vendor/llama.cpp-omni/include
    vendor/llama.cpp-omni/ggml/include)
target_link_libraries(jerry_cls_bridge PUBLIC clsv2 llama)
target_compile_features(jerry_cls_bridge PUBLIC cxx_std_17)
target_compile_options(jerry_cls_bridge PRIVATE -O3 -Wall -Wextra -Wno-unused-function)
if (JERRY3_OPENMP)
    # GPU-TTT host dequantize/softmax/router parallelism (row/token-parallel,
    # bit-identical; JERRY3_GPUTTT_HOST_THREADS caps it, =1 is serial).
    # libomp itself already comes in via ggml-cpu (GGML_OPENMP above).
    target_compile_options(jerry_cls_bridge PRIVATE -fopenmp)
endif()
if (GGML_VULKAN)
    target_compile_definitions(jerry_cls_bridge PUBLIC LLAMA_CLSV2_HAS_VULKAN=1)
    target_link_libraries(jerry_cls_bridge PUBLIC ggml-vulkan)
endif()

# ---- jerry_core: chat/harness/engine/memory modules (no llama.h dependency) --
# The Jinja engine is extracted from vendor/llama.cpp-omni/common/jinja (+ unicode)
# into src/jinja/; nlohmann/json is included from the vendored copy.
add_library(jerry_core STATIC
    src/chat.c
    src/chat_shim.cpp
    src/toolparse.c
    src/session.c
    src/tools.c
    src/util.c
    src/json_util.c
    src/emotion.c
    src/homeostat.c
    src/memory.c
    src/escalate.c
    src/jinja/lexer.cpp
    src/jinja/parser.cpp
    src/jinja/runtime.cpp
    src/jinja/value.cpp
    src/jinja/string.cpp
    src/jinja/caps.cpp
    src/jinja/unicode.cpp
)

target_include_directories(jerry_core PUBLIC
    src
    vendor/llama.cpp-omni/vendor)

target_compile_options(jerry_core PRIVATE -O3 -Wall -Wextra)
target_link_libraries(jerry_core PUBLIC clsv2)

# ---- jerry_chat_native: fork common/ chat templates + grammar + PEG parser (W15) --
# Compiles only the chat/tool-call subset of vendor/llama.cpp-omni/common; the fork
# root build keeps LLAMA_BUILD_COMMON=OFF. The Jinja engine and unicode helpers come
# from src/jinja/ in jerry_core; the handful of common.cpp helpers still referenced
# by the chat TUs are provided by src/chat_native_compat.cpp. The 0004 patch fixes
# XML-attribute tool-call marker detection for MiniCPM5-style templates.
add_library(jerry_chat_native STATIC
    vendor/llama.cpp-omni/common/chat.cpp
    vendor/llama.cpp-omni/common/chat-peg-parser.cpp
    vendor/llama.cpp-omni/common/peg-parser.cpp
    vendor/llama.cpp-omni/common/chat-auto-parser-generator.cpp
    vendor/llama.cpp-omni/common/chat-auto-parser-helpers.cpp
    vendor/llama.cpp-omni/common/json-schema-to-grammar.cpp
    vendor/llama.cpp-omni/common/regex-partial.cpp
    vendor/llama.cpp-omni/common/chat-diff-analyzer.cpp
    vendor/llama.cpp-omni/common/log.cpp
    src/chat_native.cpp
    src/chat_native_compat.cpp
)
target_include_directories(jerry_chat_native PUBLIC
    src
    vendor/llama.cpp-omni/include
    vendor/llama.cpp-omni/ggml/include
    vendor/llama.cpp-omni/common
    vendor/llama.cpp-omni/vendor)
target_compile_options(jerry_chat_native PRIVATE -O3 -Wall -Wextra -Wno-unused-function)
target_link_libraries(jerry_chat_native PUBLIC jerry_core llama)

# ---- jerry_ui: standalone ncurses phone-first UI (model-independent) ------
# Same sources as src/ui/Makefile; no llama.h / agent.h dependency.
# JERRY3_UI=OFF (no ncurses headers) swaps in src/ui_cli_stub.c so the agent
# binary still builds and runs headless.
if(JERRY3_UI)
add_library(jerry_ui STATIC
    src/ui/ui.c
    src/ui/layout.c
    src/ui/btext.c
    src/ui/text.c
    src/ui/theme.c
    src/ui/face_panel.c
    src/ui/face_art.c
    src/ui/room3d.c
    src/ui/room_gpu.c
    src/ui/feed.c
    src/ui/todo.c
    src/ui/status.c
    src/ui/input_bar.c
)

# Room GPU rasterizer: compile room_raster.comp to SPIR-V with glslc
# (already required by ggml-vulkan on the phone). No glslc -> the
# GPU path stubs out and the CPU rasterizer is used.
find_program(JERRY3_GLSLC glslc)
if(JERRY3_VULKAN AND JERRY3_GLSLC)
    add_custom_command(
        OUTPUT ${CMAKE_BINARY_DIR}/room_raster_spv.inc
        COMMAND ${JERRY3_GLSLC} --target-env=vulkan1.0 -O -mfmt=c
                -o ${CMAKE_BINARY_DIR}/room_raster_spv.inc
                ${CMAKE_SOURCE_DIR}/src/ui/room_raster.comp
        DEPENDS ${CMAKE_SOURCE_DIR}/src/ui/room_raster.comp
        COMMENT "glslc room_raster.comp (Adreno room rasterizer)")
    add_custom_target(room_raster_spv DEPENDS ${CMAKE_BINARY_DIR}/room_raster_spv.inc)
    add_dependencies(jerry_ui room_raster_spv)
    target_compile_definitions(jerry_ui PRIVATE JERRY3_ROOM_GPU_SPV=1)
    target_include_directories(jerry_ui PRIVATE ${CMAKE_BINARY_DIR})
endif()
target_link_libraries(jerry_ui PUBLIC ${CMAKE_DL_LIBS} pthread)
target_include_directories(jerry_ui PUBLIC src/ui)
target_compile_definitions(jerry_ui PRIVATE _GNU_SOURCE)
target_compile_options(jerry_ui PRIVATE -O2 -Wall -Wextra)
set_target_properties(jerry_ui PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
# ncursesw: Termux puts headers/libs on the default search path; desktop
# distros need the package lookup (libncurses-dev) for curses.h.
if(ANDROID OR CMAKE_SYSTEM_NAME STREQUAL "Android")
    # Phone: wide-char ncursesw explicitly (face panel / UTF-8 clipping).
    target_link_libraries(jerry_ui PUBLIC ncursesw m)
else()
    set(CURSES_NEED_WIDE TRUE)
    find_package(Curses QUIET)
    if(CURSES_FOUND)
        target_include_directories(jerry_ui PUBLIC ${CURSES_INCLUDE_DIRS})
        target_link_libraries(jerry_ui PUBLIC ${CURSES_LIBRARIES} m)
    else()
        target_link_libraries(jerry_ui PUBLIC ncursesw m)
    endif()
endif()
endif() # JERRY3_UI

# ---- jerry3: one executable, llama.cpp linked in-process ------------------
add_executable(jerry3
    src/main.c
    src/llm_jerry.c
    src/cls_bridge.cpp
    src/agent.c
    src/agent_cli.c
    $<IF:$<BOOL:${JERRY3_UI}>,src/ui_cli.c,src/ui_cli_stub.c>
)

target_include_directories(jerry3 PRIVATE
    vendor/llama.cpp-omni/include
    vendor/llama.cpp-omni/ggml/include
    src)

# llama PUBLIC already carries ggml -> ggml-cpu + ggml-hexagon + ggml-base
target_link_libraries(jerry3 PRIVATE jerry_chat_native jerry_core $<$<BOOL:${JERRY3_UI}>:jerry_ui> jerry_cls_bridge llama ${CMAKE_DL_LIBS} m)

target_compile_options(jerry3 PRIVATE -O3 -Wall -Wextra)

# ---- tests (model-independent; test_chat needs a GGUF at runtime) ----------
foreach(t test_toolparse test_session test_tools test_chat render_chat test_memory test_escalate test_emotion test_homeostat)
    add_executable(${t} src/${t}.c)
    target_link_libraries(${t} PRIVATE jerry_core m)
    target_compile_options(${t} PRIVATE -O2 -Wall -Wextra)
endforeach()

# W15 native chat/tool path tests (needs a GGUF at runtime for template metadata).
add_executable(test_chat_native src/test_chat_native.c)
target_link_libraries(test_chat_native PRIVATE jerry_chat_native)
target_compile_options(test_chat_native PRIVATE -O2 -Wall -Wextra)

# In-tree CLS-v2 C core test suite (`make cls-test`).
add_executable(test_clsv2 vendor/cls/tests/test_clsv2.c)
target_link_libraries(test_clsv2 PRIVATE clsv2)
target_compile_options(test_clsv2 PRIVATE -O3 -Wall -Wextra)

# -fopenmp=libomp (Clang/Termux) resolves the OpenMP symbols from the static
# Core library. GCC desktop builds get OpenMP via ggml's own link interface.
if(JERRY3_OPENMP AND CMAKE_C_COMPILER_ID MATCHES "Clang")
    target_link_options(jerry3 PRIVATE -fopenmp=libomp)
endif()
target_link_options(jerry3 PRIVATE -pthread -Wl,-z,now -Wl,-z,relro)

set_target_properties(jerry3 PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}"
    ENABLE_EXPORTS OFF)
