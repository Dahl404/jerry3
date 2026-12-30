# Hexagon (HTP/NPU) backend.
#
# Supports GGML_HEXAGON_HOST=ON to build the host-side backend directly on Android/Termux
# against this tree's ggml ABI, forwarding FastRPC IDL stubs to the prebuilt b12952 runtime.

set(TARGET_NAME ggml-hexagon)

set(HEXAGON_HOST_SOURCES
    ggml-hexagon.cpp
    htp-common.h
    htp-kparams.cpp
    htp-kparams.h
    htp-opnode.cpp
    htp-opnode.h
    htp-fusion.cpp
    htp-fusion.h
    htp-lower.cpp
    htp-lower.h
    htp-repack.cpp
    htp-repack.h
    htp-drv.cpp
    htp-drv.h
    libdl.h
)

if (GGML_HEXAGON_HOST)
    ggml_add_backend_library(${TARGET_NAME}
        ${HEXAGON_HOST_SOURCES}
        idl_shim.c
        ../../include/ggml-hexagon.h
    )

    target_include_directories(${TARGET_NAME} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/htp
        ${CMAKE_CURRENT_SOURCE_DIR}/fastrpc/inc
    )
    target_link_libraries(${TARGET_NAME} PRIVATE ${CMAKE_DL_LIBS})
    target_compile_definitions(${TARGET_NAME} PRIVATE GGML_HEXAGON_HOST_ONLY)
    target_compile_options(${TARGET_NAME} PRIVATE -include ${CMAKE_CURRENT_SOURCE_DIR}/hex-compat.h)
    if (CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
        target_compile_options(${TARGET_NAME} PRIVATE -march=armv8.2-a+fp16)
    endif()
    target_link_options(${TARGET_NAME} PRIVATE -Wl,-Bsymbolic)

    message(STATUS "Including Hexagon backend (host-only, HTP runtime loaded at run time)")
    return()
endif()

if (NOT IS_DIRECTORY "${HEXAGON_SDK_ROOT}")
    message(FATAL_ERROR "GGML_HEXAGON needs HEXAGON_SDK_ROOT, or configure with -DGGML_HEXAGON_HOST=ON")
endif()

include(${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake)
include(ExternalProject)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

option(GGML_HEXAGON_HTP_DEBUG  "ggml-hexagon: enable HTP debug output" OFF)
set(GGML_HEXAGON_HTP_BUILD_TYPE "Release" CACHE STRING "ggml-hexagon: HTP skel build type (Release, RelWithDebInfo, Debug)")

add_library(htp_iface OBJECT ${CMAKE_CURRENT_BINARY_DIR}/htp_iface_stub.c)
set_target_properties(htp_iface PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(htp_iface PUBLIC
    ${HEXAGON_SDK_ROOT}/incs
    ${HEXAGON_SDK_ROOT}/utils/examples
    ${CMAKE_CURRENT_SOURCE_DIR}/htp
    ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(htp_iface PRIVATE ${HEXAGON_SDK_ROOT}/incs/stddef)
build_idl(htp/htp_iface.idl htp_iface)

if (CMAKE_SYSTEM_NAME MATCHES Android)
    target_link_options(htp_iface PUBLIC -llog -ldl)
else()
    target_link_options(htp_iface PUBLIC -ldl)
endif()

ggml_add_backend_library(${TARGET_NAME}
    ${HEXAGON_HOST_SOURCES}
    ../../include/ggml-hexagon.h
)
target_link_libraries(${TARGET_NAME} PRIVATE htp_iface)
target_include_directories(${TARGET_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/htp ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(${TARGET_NAME} SYSTEM PRIVATE ${HEXAGON_SDK_ROOT}/incs/stddef)
