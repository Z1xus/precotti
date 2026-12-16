cmake_minimum_required(VERSION 3.24)
project(interpolini_rife LANGUAGES C CXX)

set(CMAKE_BUILD_TYPE Release)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_compile_options(-flto=thin)
    if(MSVC)
        # github windows-2025 pairs newer vs stl headers with llvm 20 clang-cl
        add_compile_definitions(_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH)
    else()
        add_link_options(-flto=thin)
    endif()
else()
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON CACHE BOOL "")
endif()

include(FetchContent)

# pin version so platform.h and user pipeline caches stay stable across rebuilds
set(NCNN_VERSION "20261216" CACHE STRING "")
set(NCNN_VULKAN ON CACHE BOOL "")
set(NCNN_SHARED_LIB OFF CACHE BOOL "")
set(NCNN_OPENMP OFF CACHE BOOL "")
set(NCNN_INSTALL_SDK OFF CACHE BOOL "")
set(NCNN_BUILD_BENCHMARK OFF CACHE BOOL "")
set(NCNN_BUILD_TESTS OFF CACHE BOOL "")
set(NCNN_BUILD_TOOLS OFF CACHE BOOL "")
set(NCNN_BUILD_EXAMPLES OFF CACHE BOOL "")
set(NCNN_DISABLE_RTTI ON CACHE BOOL "")
set(NCNN_DISABLE_EXCEPTION OFF CACHE BOOL "")
set(NCNN_INT8 OFF CACHE BOOL "")
set(NCNN_BF16 OFF CACHE BOOL "")
set(NCNN_WEIGHT_QUANT OFF CACHE BOOL "")
set(NCNN_C_API OFF CACHE BOOL "")
set(NCNN_BATCH OFF CACHE BOOL "")
set(NCNN_VALIDATION OFF CACHE BOOL "")
set(NCNN_PIXEL OFF CACHE BOOL "")
set(NCNN_PIXEL_ROTATE OFF CACHE BOOL "")
set(NCNN_PIXEL_AFFINE OFF CACHE BOOL "")
set(NCNN_PIXEL_DRAWING OFF CACHE BOOL "")
# rife runs on vulkan only, skip unused cpu simd dispatch variants
set(NCNN_RUNTIME_CPU OFF CACHE BOOL "")
foreach(_isa SSE2 AVX AVX2 AVX512 FMA FMA4 XOP F16C AVXVNNI AVXVNNIINT8 AVXVNNIINT16 AVXNECONVERT
    AVX512VNNI AVX512BF16 AVX512FP16 VFPV4 ARM82 ARM82DOT ARM82FP16FML ARM84BF16 ARM84I8MM
    ARM86SVE ARM86SVE2 ARM86SVEBF16 ARM86SVEI8MM ARM86SVEF32MM)
    set(NCNN_${_isa} OFF CACHE BOOL "")
endforeach()

FetchContent_Declare(ncnn
    URL https://github.com/Tencent/ncnn/archive/7e36d25cb153092ba87a60530455c7376fedf452.tar.gz
    URL_HASH SHA256=5197a2ea772c97e8bc74547fe37f833d494476603a30bd5216371ea0c1751ba1
    SOURCE_SUBDIR none
    PATCH_COMMAND ${CMAKE_COMMAND} -Dfile=src/platform.h.in -P ${CMAKE_CURRENT_SOURCE_DIR}/log.cmake)
FetchContent_MakeAvailable(ncnn)
FetchContent_Declare(glslang
    URL https://github.com/nihui/glslang/archive/780b6a209132dc74e99458f62ebe5fa7e57c41cf.tar.gz
    URL_HASH SHA256=9c80e985ae0ea5c7b6a0d59b99de3058ba170fcc0589a913023d12c3473a3617
    SOURCE_DIR ${ncnn_SOURCE_DIR}/glslang
    SOURCE_SUBDIR none)
FetchContent_MakeAvailable(glslang)

# keep only the layers rife and ncnn vulkan internals instantiate
file(STRINGS "${ncnn_SOURCE_DIR}/src/CMakeLists.txt" _ncnn_layers REGEX "^ncnn_add_layer\\(")
set(_keep_layers convolution padding reshape packing cast)
foreach(_line IN LISTS _ncnn_layers)
    string(REGEX REPLACE "^ncnn_add_layer\\(([A-Za-z0-9_]+).*" "\\1" _layer "${_line}")
    string(TOLOWER "${_layer}" _layer)
    if(NOT _layer IN_LIST _keep_layers)
        set(WITH_LAYER_${_layer} OFF CACHE BOOL "" FORCE)
    endif()
endforeach()

add_subdirectory(${ncnn_SOURCE_DIR} ${ncnn_BINARY_DIR} EXCLUDE_FROM_ALL)

# the models come from this fork of rife-ncnn-vulkan
set(fork https://raw.githubusercontent.com/TNTwise/rife-ncnn-vulkan/13338e38debe2e400b3eeecf6792312d01a692f9)
set(source ${CMAKE_CURRENT_BINARY_DIR}/source)
if(NOT EXISTS ${source}/LICENSE)
    file(DOWNLOAD ${fork}/LICENSE ${source}/LICENSE)
endif()
foreach(file flownet.param flownet.bin)
    if(NOT EXISTS ${CMAKE_CURRENT_BINARY_DIR}/models/rife-v4.6/${file})
        file(DOWNLOAD ${fork}/models/rife-v4.6/${file} ${CMAKE_CURRENT_BINARY_DIR}/models/rife-v4.6/${file})
    endif()
endforeach()

foreach(name yuv_in yuv_out compose conv join)
    set(header ${CMAKE_CURRENT_BINARY_DIR}/${name}.comp.hex.h)
    add_custom_command(
        OUTPUT ${header}
        COMMAND ${CMAKE_COMMAND} -Dinput=${CMAKE_CURRENT_SOURCE_DIR}/${name}.comp -Doutput=${header} -P ${CMAKE_CURRENT_SOURCE_DIR}/shader.cmake
        DEPENDS ${name}.comp shader.cmake
        VERBATIM)
    list(APPEND headers ${header})
endforeach()

add_library(interpolini_rife SHARED rife.cpp ${headers})
target_include_directories(interpolini_rife PRIVATE ${CMAKE_CURRENT_BINARY_DIR} ${ncnn_SOURCE_DIR}/src/layer)
target_link_libraries(interpolini_rife PRIVATE ncnn)

# rife on tensorrt: only the headers are needed to build it, the app downloads the libraries
if(NOT APPLE)
    FetchContent_Declare(tensorrt
        URL https://github.com/NVIDIA/TensorRT/archive/refs/tags/v11.5.tar.gz
        URL_HASH SHA256=820dade15a2b8ca4a8085b5cb37f4960ec1655a60a98cd20ee711e77701d49de
        SOURCE_SUBDIR none)
    FetchContent_MakeAvailable(tensorrt)

    find_program(CLANG NAMES clang clang-22 clang-21 clang-20 clang-19 clang-18 clang-17 clang-16 clang-15 clang-14
        HINTS "C:/Program Files/LLVM/bin" REQUIRED)
    set(ptx ${CMAKE_CURRENT_BINARY_DIR}/kernels.ptx)
    add_custom_command(
        OUTPUT ${ptx}
        COMMAND ${CLANG} -x cuda --cuda-device-only --cuda-gpu-arch=sm_75 -nocudainc -nocudalib -Xclang -target-feature -Xclang +ptx70 -O3 -S
            -o ${ptx} ${CMAKE_CURRENT_SOURCE_DIR}/kernels.cu
        DEPENDS kernels.cu kernels.h
        VERBATIM)
    add_custom_command(
        OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/kernels.ptx.h
        COMMAND ${CMAKE_COMMAND} -Dinput=${ptx} -Doutput=${CMAKE_CURRENT_BINARY_DIR}/kernels.ptx.h -P ${CMAKE_CURRENT_SOURCE_DIR}/ptx.cmake
        DEPENDS ${ptx} ptx.cmake
        VERBATIM)
    add_library(interpolini_rife_trt SHARED trt.cpp ${CMAKE_CURRENT_BINARY_DIR}/kernels.ptx.h)
    target_include_directories(interpolini_rife_trt PRIVATE cuda ${tensorrt_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR})
    target_link_libraries(interpolini_rife_trt PRIVATE ${CMAKE_DL_LIBS})
endif()
