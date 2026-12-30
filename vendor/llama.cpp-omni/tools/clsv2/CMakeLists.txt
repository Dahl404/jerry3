add_library(llama-clsv2-bridge STATIC
    llama-clsv2.cpp
    llama-clsv2.h
    llama-clsv2-gputtt.cpp
    llama-clsv2-gputtt.h
)
target_include_directories(llama-clsv2-bridge PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(llama-clsv2-bridge PUBLIC clsv2 llama-common llama)
if (GGML_CUDA)
    target_compile_definitions(llama-clsv2-bridge PUBLIC LLAMA_CLSV2_HAS_CUDA=1)
    target_link_libraries(llama-clsv2-bridge PUBLIC ggml-cuda)
endif()
if (GGML_VULKAN)
    target_compile_definitions(llama-clsv2-bridge PUBLIC LLAMA_CLSV2_HAS_VULKAN=1)
    target_link_libraries(llama-clsv2-bridge PUBLIC ggml-vulkan)
endif()
target_compile_features(llama-clsv2-bridge PUBLIC cxx_std_17)

add_executable(llama-clsv2
    llama-clsv2-cli.cpp
)
target_link_libraries(llama-clsv2 PRIVATE llama-clsv2-bridge llama-common llama clsv2 ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(llama-clsv2 PRIVATE cxx_std_17)
install(TARGETS llama-clsv2 RUNTIME)
