# dependencies

find_package(Threads REQUIRED)

# third-party

# ...

# flags

llama_add_compile_flags()

# Optional bare-metal libclsv2 integration (must precede add_subdirectory(server))
set(LLAMA_CLSV2_DIR "/data/data/com.termux/files/home/cls/hybrid-cls-v2/c_core" CACHE PATH "Path to libclsv2 c_core")
if (EXISTS "${LLAMA_CLSV2_DIR}/CMakeLists.txt")
    set(CLSV2_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    add_subdirectory("${LLAMA_CLSV2_DIR}" "${CMAKE_BINARY_DIR}/clsv2")
endif()

# tools

if (EMSCRIPTEN)
else()
    add_subdirectory(batched-bench)
    add_subdirectory(gguf-split)
    add_subdirectory(imatrix)
    add_subdirectory(llama-bench)
    add_subdirectory(completion)
    add_subdirectory(perplexity)
    add_subdirectory(quantize)
    if (LLAMA_BUILD_SERVER)
        add_subdirectory(ui)
        add_subdirectory(cli)
        add_subdirectory(server)
    endif()
    add_subdirectory(tokenize)
    add_subdirectory(parser)
    add_subdirectory(tts)
    add_subdirectory(mtmd)
    add_subdirectory(omni)
    if (GGML_RPC)
        add_subdirectory(rpc)
    endif()
    if (NOT GGML_BACKEND_DL)
        # these examples use the backends directly and cannot be built with dynamic loading
        add_subdirectory(cvector-generator)
        add_subdirectory(export-lora)
    endif()
    add_subdirectory(fit-params)
    add_subdirectory(results)

    if (TARGET clsv2)
        add_subdirectory(clsv2)
    endif()
endif()
