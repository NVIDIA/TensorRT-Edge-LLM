# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION &
# AFFILIATES. All rights reserved. SPDX-License-Identifier:
# LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related documentation
# and any modifications thereto. Any use, reproduction, disclosure or
# distribution of this material and related documentation without an express
# license agreement from NVIDIA CORPORATION or its affiliates is strictly
# prohibited.

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(MSVC)
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")
  set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE}")
  set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} -G")
else()
  set(CMAKE_CXX_FLAGS
      "${CMAKE_CXX_FLAGS} -Wfatal-errors -Wall -Wextra -Wno-unknown-pragmas -Wno-deprecated"
  )
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr -t 0")
  set(CUDA_PTXAS_FLAGS "-warn-lmem-usage -warn-double-usage -warn-spills")
  set(CMAKE_CUDA_FLAGS_RELEASE
      "${CMAKE_CUDA_FLAGS_RELEASE} -res-usage -Xptxas='${CUDA_PTXAS_FLAGS}'")
  set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} -g")
endif()

# Device line tables expose build paths that host prefix maps cannot rewrite.
if(NOT DEFINED EDGELLM_WHEEL_PAYLOAD_DIR)
  set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -lineinfo")
endif()

# ------------------------------------------------------------------------------
# FMHA Cubin Conditional Compilation Exclude SM architectures that are not in
# CMAKE_CUDA_ARCHITECTURES to reduce binary size. Only cubins for the target
# architectures will be compiled.
# ------------------------------------------------------------------------------
set(FMHA_ALL_SM_VERSIONS
    80
    86
    87
    89
    100
    101
    120
    121)
set(FMHA_EXCLUDE_DEFINITIONS "")

# Build a list of required FMHA SM versions based on target architectures. Some
# SM versions reuse cubins from other SM versions at runtime. Strip the
# accelerated/virtual/real suffixes (e.g. 100a, 101a, 110a, 90-real) so the
# IN_LIST checks below compare against plain numeric SM versions.
set(REQUIRED_FMHA_SM_VERSIONS "")
foreach(arch ${CMAKE_CUDA_ARCHITECTURES})
  string(REGEX REPLACE "[^0-9].*$" "" arch_num "${arch}")
  list(APPEND REQUIRED_FMHA_SM_VERSIONS ${arch_num})
endforeach()
list(REMOVE_DUPLICATES REQUIRED_FMHA_SM_VERSIONS)

# SM 110 uses SM 101 FMHA cubins at runtime
if(110 IN_LIST REQUIRED_FMHA_SM_VERSIONS AND NOT 101 IN_LIST
                                             REQUIRED_FMHA_SM_VERSIONS)
  list(APPEND REQUIRED_FMHA_SM_VERSIONS 101)
endif()

# Exclude SM versions that are not required
foreach(SM_VER ${FMHA_ALL_SM_VERSIONS})
  if(NOT SM_VER IN_LIST REQUIRED_FMHA_SM_VERSIONS)
    list(APPEND FMHA_EXCLUDE_DEFINITIONS "EXCLUDE_SM_${SM_VER}")
  endif()
endforeach()

if(FMHA_EXCLUDE_DEFINITIONS)
  message(
    STATUS
      "FMHA Kernels: Excluding SM architectures: ${FMHA_EXCLUDE_DEFINITIONS}")
else()
  message(STATUS "FMHA Kernels: Compiling cubins for all SM architectures")
endif()

# Generate plugin JIT sources (kernel sources + CUDA headers baked into a .cpp).
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(PLUGIN_JIT_EMBEDDED_SOURCES_OUTPUT
    "${CMAKE_BINARY_DIR}/generated/pluginJitEmbeddedSources.cpp")
set(PLUGIN_JIT_EMBED_SCRIPT
    "${CMAKE_SOURCE_DIR}/kernelSrcs/jit_utils/gen_cpp_header.py")
file(GLOB XQA_SOURCE_FILES "${CMAKE_SOURCE_DIR}/kernelSrcs/xqa/*.cu"
     "${CMAKE_SOURCE_DIR}/kernelSrcs/xqa/*.cuh"
     "${CMAKE_SOURCE_DIR}/kernelSrcs/xqa/*.h")
set(NVFP4_A16_BLACKWELL_GEMV_JIT_SOURCE_FILES
    "${CMAKE_SOURCE_DIR}/kernelSrcs/nvfp4A16BlackwellGemv/nvfp4A16BlackwellGemv.cu"
)
file(GLOB QSA_INDEXER_JIT_SOURCE_FILES
     "${CMAKE_SOURCE_DIR}/kernelSrcs/qsaIndexer/*.cu"
     "${CMAKE_SOURCE_DIR}/kernelSrcs/qsaIndexer/*.cuh")
set(NVFP4_A16_BLACKWELL_MOE_JIT_SOURCE_FILES
    "${CMAKE_SOURCE_DIR}/kernelSrcs/nvfp4A16BlackwellMoe/nvfp4A16BlackwellMoeKernels.cu"
)

# The generated TU embeds CUDA toolkit headers verbatim, so it is stale after a
# toolkit change even when no repo file moved. Depend on the headers themselves
# and stamp the toolkit version into the rule.
set(PLUGIN_JIT_EMBEDDED_CUDA_HEADER_DEPS "")
foreach(
  _plugin_jit_cuda_header
  cuda_bf16.h
  cuda_bf16.hpp
  cuda_fp16.h
  cuda_fp16.hpp
  cuda_fp8.h
  cuda_fp8.hpp
  cuda_fp4.h
  cuda_fp4.hpp
  cuda_fp6.h
  cuda_fp6.hpp)
  if(EXISTS "${CUDA_RUNTIME_API_INCLUDE_DIR}/${_plugin_jit_cuda_header}")
    list(APPEND PLUGIN_JIT_EMBEDDED_CUDA_HEADER_DEPS
         "${CUDA_RUNTIME_API_INCLUDE_DIR}/${_plugin_jit_cuda_header}")
  endif()
endforeach()

add_custom_command(
  OUTPUT ${PLUGIN_JIT_EMBEDDED_SOURCES_OUTPUT}
  COMMAND ${CMAKE_COMMAND} -E echo
          "Plugin JIT embedded sources for CUDA ${CMAKE_CUDA_COMPILER_VERSION}"
  COMMAND
    ${Python3_EXECUTABLE} ${PLUGIN_JIT_EMBED_SCRIPT} -o
    ${PLUGIN_JIT_EMBEDDED_SOURCES_OUTPUT} --xqa_dir
    ${CMAKE_SOURCE_DIR}/kernelSrcs/xqa --gemv_dir
    ${CMAKE_SOURCE_DIR}/kernelSrcs/nvfp4A16BlackwellGemv --qsa_indexer_dir
    ${CMAKE_SOURCE_DIR}/kernelSrcs/qsaIndexer --moe_dir
    ${CMAKE_SOURCE_DIR}/kernelSrcs/nvfp4A16BlackwellMoe --cpp_dir
    ${CMAKE_SOURCE_DIR}/cpp --cuda_include_dir ${CUDA_RUNTIME_API_INCLUDE_DIR}
  DEPENDS
    ${XQA_SOURCE_FILES}
    ${NVFP4_A16_BLACKWELL_GEMV_JIT_SOURCE_FILES}
    ${QSA_INDEXER_JIT_SOURCE_FILES}
    ${NVFP4_A16_BLACKWELL_MOE_JIT_SOURCE_FILES}
    ${PLUGIN_JIT_EMBED_SCRIPT}
    ${PLUGIN_JIT_EMBEDDED_CUDA_HEADER_DEPS}
    "${CMAKE_SOURCE_DIR}/cpp/common/cudaMacros.h"
    "${CMAKE_SOURCE_DIR}/cpp/kernels/decodeAttentionKernels/xqaKernelTypes.h"
  COMMENT "Generating embedded plugin JIT sources for NVRTC"
  VERBATIM)

# Keep the generator single-owner even when multiple final targets consume the
# static JIT archive.
add_custom_target(generatePluginJitEmbeddedSources
                  DEPENDS ${PLUGIN_JIT_EMBEDDED_SOURCES_OUTPUT})
set_source_files_properties(${PLUGIN_JIT_EMBEDDED_SOURCES_OUTPUT}
                            PROPERTIES GENERATED TRUE)

# Generate Core C++ static library for LLM-SDK
file(GLOB_RECURSE COMMON_CPP_SRCS "common/*.cpp")
file(GLOB_RECURSE KERNELS_CPP_SRCS "kernels/*.cpp")
file(GLOB_RECURSE KERNELS_CU_SRCS "kernels/*.cu")
# CuTe DSL artifacts may contain a generated host dispatcher. It has its own
# target in CuteDsl.cmake and must not be swept into every kernel archive by the
# recursive source glob above.
list(FILTER KERNELS_CPP_SRCS EXCLUDE REGEX "/cuteDSLArtifact/")

# Exclude MoE Marlin ops/instantiations - compiled only via include from
# moeMarlin.cu.
list(
  FILTER
  KERNELS_CU_SRCS
  EXCLUDE
  REGEX
  "marlin_moe_wna16/(ops|sm80_kernel_(float16_u4_float16|float16_fe2m1_float16|bfloat16_fe2m1_bfloat16))\\.cu$"
)
# JIT compilation and module loading belong to the plugin, not the core kernel
# archives. Unit tests link this target explicitly for direct compiler coverage.
# The whole QSA indexer lives here: its launchers JIT-compile on first use, and
# its cub-based runner is their only caller. The Thor W4A16 MoE runner also
# lives here: its CUDA-core kernels are NVRTC bundles launched through the
# driver API (its grouped GEMMs stay CuTe DSL AOT, hence the cute_dsl_setup
# entry for this target below).
set(PLUGIN_JIT_CPP_SRCS
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/PluginJitKernels/pluginJitCompiler.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/decodeAttentionKernels/decoderXQAJitCompiler.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/nvfp4A16BlackwellGemv/nvfp4A16BlackwellGemvJitCompiler.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/nvfp4A16BlackwellGemv/nvfp4A16BlackwellGemvJitRunner.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/moe/nvfp4A16BlackwellMoe/nvfp4A16BlackwellMoeJitCompiler.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/moe/nvfp4A16BlackwellMoe/nvfp4A16BlackwellMoeJitRunner.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/moe/nvfp4A16BlackwellMoe/nvfp4A16BlackwellMoeRunner.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/qsaIndexer/qsaIndexerJitCompiler.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/qsaIndexer/qsaIndexerKernels.cpp")
set(PLUGIN_JIT_CU_SRCS
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/qsaIndexer/qsaIndexerRunner.cu")
list(REMOVE_ITEM KERNELS_CPP_SRCS ${PLUGIN_JIT_CPP_SRCS})
list(REMOVE_ITEM KERNELS_CU_SRCS ${PLUGIN_JIT_CU_SRCS})

file(GLOB_RECURSE SAMPLER_CPP_SRCS "sampler/*.cpp")
file(GLOB_RECURSE SAMPLER_CU_SRCS "sampler/*.cu")
# RoPE cache initialization needs accurate pow/sin/cos and division. Keep fast
# math on the other CUDA sources, including the per-token RoPE/KV write kernel.
set(FAST_MATH_CU_SRCS ${COMMON_CU_SRCS} ${KERNELS_CU_SRCS}
                      ${PLUGIN_JIT_CU_SRCS} ${SAMPLER_CU_SRCS})
list(REMOVE_ITEM FAST_MATH_CU_SRCS
     "${CMAKE_CURRENT_SOURCE_DIR}/kernels/posEncoding/initializeCosSinCache.cu")
set_property(
  SOURCE ${FAST_MATH_CU_SRCS}
  APPEND
  PROPERTY COMPILE_OPTIONS "$<$<CONFIG:Release>:--use_fast_math>")
file(GLOB_RECURSE MULTIMODAL_CPP_SRCS "multimodal/*.cpp")
file(GLOB_RECURSE ACTION_CPP_SRCS "action/*.cpp")
file(GLOB_RECURSE RUNTIME_CPP_SRCS "runtime/*.cpp")
file(GLOB_RECURSE SCHEDULER_CPP_SRCS "scheduler/*.cpp")
# The TRT-RTX runtime cache uses APIs that only exist in the TRT-RTX runtime;
# compile it there only.
if(NOT IS_TRT_RTX)
  list(FILTER RUNTIME_CPP_SRCS EXCLUDE REGEX
       "runtime/exec/rtxRuntimeCache\\.cpp$")
endif()
file(GLOB_RECURSE PROFILER_CPP_SRCS "profiling/*.cpp")

# Enable relocatable device code for MoE Marlin kernels
file(GLOB_RECURSE MOE_MARLIN_CU_SRCS "kernels/moe/moe_marlin/*.cu")
set_source_files_properties(${MOE_MARLIN_CU_SRCS} PROPERTIES COMPILE_FLAGS
                                                             "-rdc=true")

# Build-time NVRTC compilers and runtime CUDA Driver module loaders.
add_library(
  edgellmPluginJit STATIC ${PLUGIN_JIT_CPP_SRCS} ${PLUGIN_JIT_CU_SRCS}
                          ${PLUGIN_JIT_EMBEDDED_SOURCES_OUTPUT})
target_include_directories(edgellmPluginJit PRIVATE ${COMMON_INCLUDE_DIRS}
                                                    ${NVRTC_INCLUDE_DIR})
# No link dependency on edgellmKernels here: the unit tests link edgellmCore
# whole-archive, and a second copy of the (separable-compilation) kernel objects
# would enter through the device-link step. The plugin library instead lists
# this archive before edgellmKernels so the MoE runner's references to the
# shared routing / tile-layout kernels resolve.
target_link_libraries(
  edgellmPluginJit PRIVATE ${NVRTC_LIB} ${CUDA_DRIVER_LINK_LIB} ${CUDART_LIB})
# The XQA JIT compiles its kernel through NVRTC at load time and needs the CUDA
# runtime headers on the include path (cuda_fp16.h -> vector_types.h). Those are
# not necessarily where nvrtc.h is: in a full toolkit they sit together, but a
# standalone NVRTC package ships nvrtc.h alone. Search for the header that is
# actually included, across the roots FindNVRTC already honours and in the same
# precedence, so a non-default NVRTC_ROOT_DIR or CUDA_TARGET_DIR cannot leave
# the JIT reading a different toolkit's headers than the one it links against.
find_path(
  EDGELLM_JIT_CUDA_INCLUDE_DIR vector_types.h
  HINTS ${NVRTC_INCLUDE_DIR} ${NVRTC_ROOT_DIR}/include
        ${CUDA_TARGET_DIR}/include ${CUDA_DIR}/include
  NO_DEFAULT_PATH)
if(NOT EDGELLM_JIT_CUDA_INCLUDE_DIR)
  message(
    WARNING
      "No vector_types.h under the NVRTC/CUDA roots; the XQA JIT will fall back "
      "to ${CUDA_DIR}/include. Set NVRTC_ROOT_DIR or CUDA_DIR to a CUDA Toolkit "
      "with the runtime headers, or set EDGELLM_NVRTC_INCLUDE at run time.")
  set(EDGELLM_JIT_CUDA_INCLUDE_DIR "${CUDA_DIR}/include")
endif()
# Cross builds bake a path that is correct on the BUILD host; where the toolkit
# sits elsewhere on the target, EDGELLM_NVRTC_INCLUDE overrides it at run time.
target_compile_definitions(
  edgellmPluginJit
  PRIVATE EDGELLM_CUDA_INCLUDE_DIR="${EDGELLM_JIT_CUDA_INCLUDE_DIR}")
add_dependencies(edgellmPluginJit generatePluginJitEmbeddedSources)
edgellm_apply_qnx_warning_suppressions(edgellmPluginJit)
edgellm_set_hidden_visibility(edgellmPluginJit)

add_library(edgellmKernels STATIC ${KERNELS_CPP_SRCS} ${KERNELS_CU_SRCS}
                                  ${COMMON_CPP_SRCS})
target_include_directories(edgellmKernels PRIVATE ${COMMON_INCLUDE_DIRS})
if(ENABLE_CUTEDSL_MODULE_TEST_HOOK)
  target_compile_definitions(edgellmKernels
                             PRIVATE ENABLE_CUTEDSL_MODULE_TEST_HOOK)
endif()
# Apply FMHA SM exclusion definitions
target_compile_definitions(edgellmKernels PRIVATE ${FMHA_EXCLUDE_DEFINITIONS})
edgellm_apply_qnx_warning_suppressions(edgellmKernels)
# Enable separable compilation for MoE Marlin kernel templates
set_target_properties(edgellmKernels PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
edgellm_set_hidden_visibility(edgellmKernels)

file(GLOB_RECURSE TOKENIZER_CPP_SRCS "tokenizer/*.cpp")
file(GLOB_RECURSE CHAT_TEMPLATE_CPP_SRCS "chatTemplate/*.cpp")

add_library(edgellmChatTemplate STATIC ${CHAT_TEMPLATE_CPP_SRCS})
set_target_properties(edgellmChatTemplate PROPERTIES EXPORT_NAME ChatTemplate)
target_include_directories(
  edgellmChatTemplate PRIVATE ${COMMON_INCLUDE_DIRS}
                              ${CMAKE_SOURCE_DIR}/3rdParty/inja/include)
set_target_properties(edgellmChatTemplate PROPERTIES POSITION_INDEPENDENT_CODE
                                                     ON)
edgellm_set_hidden_visibility(edgellmChatTemplate)

# Built-in backends link their libraries into edgellmCore with $<LINK_ONLY>,
# which must keep those libraries' include directories out of edgellmCore's own
# compilation (CMake 3.24 behavior).
if(POLICY CMP0131)
  cmake_policy(SET CMP0131 NEW)
endif()
add_library(
  edgellmCore STATIC
  ${COMMON_CPP_SRCS}
  ${COMMON_CU_SRCS}
  ${KERNELS_CPP_SRCS}
  ${KERNELS_CU_SRCS}
  ${SAMPLER_CPP_SRCS}
  ${SAMPLER_CU_SRCS}
  ${MULTIMODAL_CPP_SRCS}
  ${ACTION_CPP_SRCS}
  ${RUNTIME_CPP_SRCS}
  ${SCHEDULER_CPP_SRCS}
  ${PROFILER_CPP_SRCS}
  ${TOKENIZER_CPP_SRCS})
set_target_properties(edgellmCore PROPERTIES EXPORT_NAME Core)
target_include_directories(
  edgellmCore
  PUBLIC $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/cpp>
         $<BUILD_INTERFACE:${EDGELLM_PUBLIC_BUILD_INCLUDE_DIR}>
         $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
         $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/tensorrt_edgellm>
  PRIVATE ${COMMON_INCLUDE_DIRS} ${XGRAMMAR_INCLUDE_DIRS})
if(ENABLE_EXPERIMENTAL_WEIGHTLESS)
  target_compile_definitions(edgellmCore PUBLIC ENABLE_EXPERIMENTAL_WEIGHTLESS)
endif()
if(WIN32)
  # Public headers include <windows.h>; keep its min/max macros out of
  # consumers' std::numeric_limits calls.
  target_compile_definitions(edgellmCore INTERFACE NOMINMAX)
endif()
if(ENABLE_CUTEDSL_MODULE_TEST_HOOK)
  target_compile_definitions(edgellmCore
                             PRIVATE ENABLE_CUTEDSL_MODULE_TEST_HOOK)
endif()
target_link_libraries(edgellmCore PRIVATE ${CMAKE_DL_LIBS} edgellmChatTemplate)
target_link_libraries(edgellmCore PUBLIC commonLibraryExt)

# The EngineExecutor interface, which a backend implements, must compile without
# TensorRT. This target recompiles it with an include path that has no TensorRT
# directory, behind a directory of stubs that turn any TensorRT header into an
# #error, so the check also holds when TensorRT is installed in a system include
# directory.
set(TRT_HEADER_STUB_DIR ${CMAKE_CURRENT_BINARY_DIR}/trtHeaderStubs)
file(
  GLOB _trt_headers
  RELATIVE ${TensorRT_INCLUDE_DIR}
  "${TensorRT_INCLUDE_DIR}/*.h")
foreach(_header IN LISTS _trt_headers)
  file(
    WRITE ${TRT_HEADER_STUB_DIR}/${_header}
    "#error \"${_header} reached from the TensorRT-free backend interface\"\n")
endforeach()
set(_backend_include_dirs ${CUDA_INCLUDE_DIR})
list(REMOVE_ITEM _backend_include_dirs ${TensorRT_INCLUDE_DIR})
# NVTX_INCLUDE_DIR is empty unless ENABLE_NVTX_PROFILING, which makes
# profiling/nvtx_wrapper.h include nvtx3.hpp.
set(EDGELLM_BACKEND_SYSTEM_INCLUDE_DIRS
    ${_backend_include_dirs} ${CMAKE_SOURCE_DIR}/3rdParty/nlohmannJson/include
    ${NVTX_INCLUDE_DIR})
add_library(
  edgellmBackendInterfaceCheck OBJECT
  runtime/config/llmEngineConfig.cpp runtime/exec/engineExecutor.cpp
  runtime/exec/tensorRegistry.cpp runtime/state/externalWeightManager.cpp)
set_target_properties(
  edgellmBackendInterfaceCheck
  PROPERTIES INCLUDE_DIRECTORIES
             "${TRT_HEADER_STUB_DIR};${CMAKE_SOURCE_DIR}/cpp")
target_include_directories(edgellmBackendInterfaceCheck SYSTEM
                           PRIVATE ${EDGELLM_BACKEND_SYSTEM_INCLUDE_DIRS})
add_subdirectory(backends)
# Guided decoding: XGrammar is referenced only from
# runtime/decoding/guidedDecoder.cpp; PUBLIC so downstream executables that link
# edgellmCore statically also pull in the archive.
target_link_libraries(edgellmCore PRIVATE xgrammarCore)
# Apply FMHA SM exclusion definitions
target_compile_definitions(edgellmCore PRIVATE ${FMHA_EXCLUDE_DEFINITIONS})
edgellm_apply_qnx_warning_suppressions(edgellmCore)
# Enable separable compilation for MoE Marlin kernel templates
set_target_properties(edgellmCore PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
edgellm_set_hidden_visibility(edgellmCore)
add_library(TensorRTEdgeLLM::Core ALIAS edgellmCore)

# Generate builder C++ static library
file(GLOB_RECURSE BUILDER_CPP_SRCS "builder/*.cpp")
list(FILTER BUILDER_CPP_SRCS EXCLUDE REGEX "/builder/safety/")
if(ENABLE_SAFETY_RUNTIME)
  file(GLOB BUILDER_SAFETY_CPP_SRCS "builder/safety/*.cpp")
  list(APPEND BUILDER_CPP_SRCS ${BUILDER_SAFETY_CPP_SRCS})
endif()
add_library(edgellmBuilder STATIC ${BUILDER_CPP_SRCS} ${COMMON_CPP_SRCS})
set_target_properties(edgellmBuilder PROPERTIES EXPORT_NAME Builder)
target_include_directories(
  edgellmBuilder
  PUBLIC $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/cpp>
         $<BUILD_INTERFACE:${EDGELLM_PUBLIC_BUILD_INCLUDE_DIR}>
         $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
         $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/tensorrt_edgellm>
  PRIVATE ${ONNX_PARSER_INCLUDE_DIR} ${COMMON_INCLUDE_DIRS})
target_link_libraries(edgellmBuilder PUBLIC commonLibraryExt)
target_link_libraries(edgellmBuilder PRIVATE TensorRT::OnnxParser
                                             ${CMAKE_DL_LIBS})
if(ENABLE_SAFETY_RUNTIME)
  # Safety engine construction remains a host/development capability backed by
  # the combined Automotive package. Keep it out of the safety-only D7QS flow,
  # which returns before Standard targets are configured.
  target_compile_definitions(edgellmBuilder PRIVATE ENABLE_SAFETY_RUNTIME=1)
  target_link_libraries(
    edgellmBuilder PRIVATE TensorRT::TensorRTSafe ${CUDA_DRIVER_LINK_LIB}
                           ${CUDART_LIB})
endif()
edgellm_apply_qnx_warning_suppressions(edgellmBuilder)
edgellm_set_hidden_visibility(edgellmBuilder)
add_library(TensorRTEdgeLLM::Builder ALIAS edgellmBuilder)

# Generate the TensorRT plugin shared libraries
file(GLOB_RECURSE PLUGIN_CPP_SRCS "plugins/*.cpp")
add_library(NvInfer_edgellm_plugin SHARED ${PLUGIN_CPP_SRCS})
set_target_properties(
  NvInfer_edgellm_plugin
  PROPERTIES VERSION 1.0
             SOVERSION 1
             CUDA_RUNTIME_LIBRARY Shared
             EXPORT_NAME Plugin)
target_include_directories(NvInfer_edgellm_plugin
                           PRIVATE ${COMMON_INCLUDE_DIRS})
# edgellmPluginJit precedes edgellmKernels: the Thor W4A16 MoE runner in the JIT
# archive calls the shared grouped-routing / tile-layout kernels.
target_link_libraries(
  NvInfer_edgellm_plugin PRIVATE commonLibraryExt edgellmPluginJit
                                 edgellmKernels ${CMAKE_DL_LIBS})
add_cross_build_link_options(NvInfer_edgellm_plugin)
edgellm_apply_qnx_warning_suppressions(NvInfer_edgellm_plugin)
edgellm_set_hidden_visibility(NvInfer_edgellm_plugin)
# Also drop symbols pulled in from static archives (edgellmKernels, CuTe DSL).
if(NOT MSVC)
  target_link_options(NvInfer_edgellm_plugin PRIVATE "-Wl,--exclude-libs,ALL")
endif()

# cmake-format: off
# CuTe DSL unified kernels: link locally generated static library. Artifacts are
# generated by: python kernelSrcs/build_cutedsl.py --gpu_arch <sm_NN>. Set
# ENABLE_CUTE_DSL to enable one of:
#   fmha             -- Context/ViT FMHA, plus the optimized Blackwell
#                       variants when the artifact has them
#   gdn              -- gated delta net (Mamba2-style hybrid SSM)
#   f16_moe          -- target-specific FP16 grouped MoE for Ampere,
#                       Blackwell DC, and Blackwell GeForce
#   lora             -- Blackwell FP16 grouped LoRA A/B projections
#   nvfp4_moe        -- SM110 (Thor) split FC1/FC2 NVFP4 MoE; consumed by the
#                       SM110-only ``Nvfp4MoePlugin``
#   nvfp4_fused_moe  -- SM12x (consumer Blackwell / Spark GB10) fused NVFP4
#                       MoE; consumed by ``NvFP4MoEPluginGeforce``
#   rmsnorm          -- FP16/BF16 RMSNorm for supported production hidden sizes
#   layernorm        -- FP16/BF16 LayerNorm for benchmarked hidden sizes plus
#                       odd-H correctness coverage
# or a semicolon-separated list (e.g. fmha;gdn), or ALL. fmha is always linked.
# See the top-level CMakeLists.txt for the canonical option list.
# cmake-format: on
include(${CMAKE_SOURCE_DIR}/cmake/CuteDsl.cmake)
cute_dsl_setup(LINK_TARGETS edgellmKernels edgellmCore edgellmPluginJit
               NvInfer_edgellm_plugin)

if(ENABLE_SAFETY_RUNTIME)
  add_subdirectory(safety_inference)
endif()
