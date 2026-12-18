# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

# Test sources mirror the tree they exercise: unittests/cpp/... covers cpp/...,
# unittests/kernelSrcs/... covers kernelSrcs/..., and so on.
#
# They are grouped into several executables rather than one. A change to a
# single test then relinks only its own group, and ctest can run the groups
# concurrently. The grouping is deliberately coarser than the directory layout:
# every executable links the whole static edgellmCore, so each one costs about
# 70 MB and a full link regardless of how few tests it holds.

# ---------------------------------------------------------------------------
# Host optimization for the test targets. With no CMAKE_BUILD_TYPE (what CI
# uses) CMake adds no -O flag, so every CPU reference, including the ones nvcc
# hands to the host compiler, runs at -O0. This raises the host code to -O2
# without -DNDEBUG so assertions stay enabled. An explicit build type or a
# coverage build keeps its own flags.
# ---------------------------------------------------------------------------
function(edgellm_optimize_unit_test_host TARGET)
  if(CMAKE_BUILD_TYPE
     OR CMAKE_CONFIGURATION_TYPES
     OR ENABLE_COVERAGE
     OR MSVC)
    return()
  endif()
  target_compile_options(
    ${TARGET} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O2>
                      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-O2>)
endfunction()

# ---------------------------------------------------------------------------
# Shared helpers (CPU reference implementations, tensor assertions). Consumers
# include them unqualified, e.g. #include "references.h".
# ---------------------------------------------------------------------------
file(GLOB UNIT_TEST_SUPPORT_SRCS CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/support/*.cpp"
     "${CMAKE_CURRENT_SOURCE_DIR}/support/*.cu")
add_library(unitTestSupport STATIC ${UNIT_TEST_SUPPORT_SRCS})
target_include_directories(
  unitTestSupport PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/support"
                         ${COMMON_INCLUDE_DIRS} ${CMAKE_SOURCE_DIR})
# edgellmCore is deliberately not propagated from here. Each executable links it
# itself, wrapped in --whole-archive, and a transitive copy arriving ahead of
# that marker would be pulled normally and make the marker a no-op.
target_link_libraries(unitTestSupport PUBLIC commonLibraryExt)
edgellm_optimize_unit_test_host(unitTestSupport)
add_cross_build_link_options(unitTestSupport)

# ---------------------------------------------------------------------------
# edgellm_add_unit_test(NAME <target> DIRS <dir> [<dir>...])
#
# Each DIR is globbed non-recursively, so a directory that has its own group
# (for example cpp/runtime/state under cpp/runtime) is not swept up by its
# parent. Every target gets the same wiring the single unitTest binary used to
# get, so adding a group is one call.
# ---------------------------------------------------------------------------
function(edgellm_add_unit_test)
  cmake_parse_arguments(ARG "" "NAME" "DIRS" ${ARGN})

  set(_srcs)
  foreach(_dir IN LISTS ARG_DIRS)
    file(GLOB _dir_srcs CONFIGURE_DEPENDS
         "${CMAKE_CURRENT_SOURCE_DIR}/${_dir}/*.cpp"
         "${CMAKE_CURRENT_SOURCE_DIR}/${_dir}/*.cu")
    list(APPEND _srcs ${_dir_srcs})
  endforeach()

  # Tests that exercise TRT-RTX-only code compile only on TRT-RTX builds.
  if(NOT IS_TRT_RTX)
    list(FILTER _srcs EXCLUDE REGEX "rtxRuntimeCacheTest\\.cpp$")
  else()
    # These build engines with INetworkDefinition::addPluginV3, which TRT-RTX
    # does not have.
    list(FILTER _srcs EXCLUDE REGEX
         "(w2a16GemmEngineTests|w2a16MoePluginTests)\\.cpp$")
  endif()

  if(NOT _srcs)
    message(FATAL_ERROR "edgellm_add_unit_test(${ARG_NAME}): no sources found "
                        "under ${ARG_DIRS}")
  endif()

  # Recorded so the sweep below can tell a directory nobody registered from one
  # that is deliberately empty.
  set_property(GLOBAL APPEND PROPERTY EDGELLM_REGISTERED_TEST_DIRS ${ARG_DIRS})

  # deviceLinkStub.cu gives the executable a device-link step, and
  # CUDA_RESOLVE_DEVICE_SYMBOLS makes CMake run it. edgellmCore is built with
  # separable compilation, so a test that calls into one of its .cu members
  # through a host-side wrapper also inherits that member's
  # `__cudaRegisterLinkedBinary_*` reference, which nothing else resolves.
  #
  # Fixing this on the consumer rather than on edgellmCore is deliberate: making
  # the archive device-link itself would change how every other consumer links
  # it, including the Python bindings, which whole-archive it and device-link it
  # again. python/nanobind/CMakeLists.txt solves the same problem the same way.
  add_executable(
    ${ARG_NAME} ${_srcs}
                "${CMAKE_CURRENT_SOURCE_DIR}/support/deviceLinkStub.cu")
  set_target_properties(
    ${ARG_NAME}
    PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS ON
               RUNTIME_OUTPUT_DIRECTORY
               "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_BINDIR}/unitTests")
  target_include_directories(${ARG_NAME} PRIVATE ${COMMON_INCLUDE_DIRS}
                                                 ${CMAKE_SOURCE_DIR})
  edgellm_optimize_unit_test_host(${ARG_NAME})
  # Tests that read fixtures resolve them against the source tree.
  target_compile_definitions(${ARG_NAME}
                             PRIVATE PROJECT_ROOT_DIR="${CMAKE_SOURCE_DIR}")
  if(ENABLE_CUTEDSL_MODULE_TEST_HOOK)
    target_compile_definitions(${ARG_NAME}
                               PRIVATE ENABLE_CUTEDSL_MODULE_TEST_HOOK)
  endif()
  # Resource-registration tests resolve the plugin's exported lifecycle ABI. The
  # plugin is built under lib while tests are grouped under bin/unitTests, so a
  # test that dlopen()s it cannot derive the path from its own location.
  add_dependencies(${ARG_NAME} NvInfer_edgellm_plugin)
  target_compile_definitions(
    ${ARG_NAME}
    PRIVATE EDGELLM_PLUGIN_PATH="$<TARGET_FILE:NvInfer_edgellm_plugin>")
  # Plugin JIT support is not part of edgellmCore. Tests link it explicitly for
  # direct XQA and NVFP4-A16 GEMV compiler coverage. edgellmCore whole-archive:
  # the device link only pulls an archive member that something references from
  # device code, while the host link pulls any member whose host wrapper a test
  # calls. Those two sets differ per group, and the members only the host link
  # pulled are exactly the ones left with an unresolved
  # `__cudaRegisterLinkedBinary_*`. Forcing every member in makes the two sets
  # the same.
  if(MSVC)
    set_target_properties(${ARG_NAME} PROPERTIES CXX_STANDARD 20)
    target_compile_definitions(${ARG_NAME} PRIVATE _USE_MATH_DEFINES NOMINMAX)
    target_link_options(${ARG_NAME} PRIVATE
                        "$<HOST_LINK:/WHOLEARCHIVE:$<TARGET_FILE:edgellmCore>>")
    set(_edgellm_core_link edgellmCore)
  else()
    set(_edgellm_core_link -Wl,--whole-archive edgellmCore
                           -Wl,--no-whole-archive)
  endif()
  target_link_libraries(
    ${ARG_NAME}
    PRIVATE gtest
            gtest_main
            gmock
            unitTestSupport
            ${_edgellm_core_link}
            edgellmPluginJit
            commonLibraryExt
            edgellmApplicationSupport
            ${CUDA_DRIVER_LINK_LIB})
  cute_dsl_setup(LINK_TARGETS ${ARG_NAME})
  add_cross_build_link_options(${ARG_NAME})

  # No RESOURCE_LOCK: the groups are safe to run concurrently. Each writes its
  # scratch files under a name unique to its own suite, and the device memory
  # they hold at once is small (unitTestKernelsMisc, which is not, runs alone).
  # Running them serialized costs more wall clock than the single binary did,
  # because each pays its own CUDA context setup.
  add_test(NAME ${ARG_NAME} COMMAND ${ARG_NAME})
  add_dependencies(unitTests ${ARG_NAME})
endfunction()

# Convenience target: `ninja unitTests` builds every group.
add_custom_target(unitTests)

# The installed-package test configures and builds a consumer with this
# toolchain. MSVC needs its developer environment for that, so record the one
# this build was configured in; ctest then works from any shell.
set(_toolchain_env_arg)
if(MSVC)
  set(_toolchain_env
      "${CMAKE_CURRENT_BINARY_DIR}/installedApplicationsEnv.cmake")
  set(_toolchain_env_content)
  foreach(_var PATH INCLUDE LIB LIBPATH)
    string(APPEND _toolchain_env_content
           "set(ENV{${_var}} [==[$ENV{${_var}}]==])\n")
  endforeach()
  file(WRITE "${_toolchain_env}" "${_toolchain_env_content}")
  set(_toolchain_env_arg "-DEDGELLM_TOOLCHAIN_ENV=${_toolchain_env}")
endif()

add_test(
  NAME unitTestInstalledApplications
  COMMAND
    ${CMAKE_COMMAND} -DEDGELLM_BINARY_DIR=${CMAKE_BINARY_DIR}
    ${_toolchain_env_arg} -DEDGELLM_SOURCE_DIR=${CMAKE_SOURCE_DIR}
    -DEDGELLM_GENERATOR=${CMAKE_GENERATOR} -DEDGELLM_CONFIG=$<CONFIG>
    -DTRT_PACKAGE_DIR=${TRT_PACKAGE_DIR} -DCUDAToolkit_ROOT=${CUDAToolkit_ROOT}
    -DEDGELLM_CUDA_COMPILER=${CMAKE_CUDA_COMPILER}
    "-DEDGELLM_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}" -P
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/runInstalledApplications.cmake)
set_tests_properties(unitTestInstalledApplications PROPERTIES LABELS "package")

edgellm_add_unit_test(
  NAME
  unitTestCommon
  DIRS
  cpp/common
  cpp/tokenizer
  cpp/chatTemplate
  cpp/profiling
  cpp/builder
  cpp/sampler
  cpp/multimodal)

if(ENABLE_SAFETY_RUNTIME)
  file(GLOB SAFETY_TEST_SRCS CONFIGURE_DEPENDS "cpp/safety/*.cpp")
  target_sources(unitTestCommon PRIVATE ${SAFETY_TEST_SRCS})
  target_compile_definitions(unitTestCommon PRIVATE ENABLE_SAFETY_RUNTIME=1)
  target_link_libraries(unitTestCommon PRIVATE edgellmBuilder
                                               edgellmSafetyRuntime)
endif()
set_property(GLOBAL APPEND PROPERTY EDGELLM_REGISTERED_TEST_DIRS cpp/safety)

edgellm_add_unit_test(
  NAME
  unitTestRuntime
  DIRS
  cpp/runtime
  cpp/runtime/config
  cpp/runtime/exec
  cpp/runtime/embedding
  cpp/runtime/decoding
  cpp/runtime/multiDevice
  cpp/runtime/weight)
target_include_directories(unitTestRuntime PRIVATE ${ONNX_PARSER_INCLUDE_DIR})
target_link_libraries(unitTestRuntime PRIVATE edgellmBuilder)
if(EDGELLM_BACKEND_TEMPLATE)
  target_compile_definitions(unitTestRuntime PRIVATE EDGELLM_BACKEND_TEMPLATE=1)
endif()

edgellm_add_unit_test(NAME unitTestScheduler DIRS cpp/scheduler)
edgellm_add_unit_test(NAME unitTestRuntimeMultiStage DIRS
                      cpp/runtime/multiStage)

edgellm_add_unit_test(NAME unitTestVisionDataParallel DIRS
                      cpp/runtime/visionDataParallel)

edgellm_add_unit_test(NAME unitTestRuntimeState DIRS cpp/runtime/state)

edgellm_add_unit_test(NAME unitTestContextCache DIRS
                      cpp/runtime/state/contextCache)

edgellm_add_unit_test(
  NAME
  unitTestKernelsAttention
  DIRS
  cpp/kernels/contextAttentionKernels
  cpp/kernels/decodeAttentionKernels
  cpp/kernels/audioAttentionKernels
  cpp/kernels/sparseAttention)

edgellm_add_unit_test(NAME unitTestKernelsMoe DIRS cpp/kernels/moe)

edgellm_add_unit_test(NAME unitTestKernelsW2A16Gemm DIRS cpp/kernels/gemm)

edgellm_add_unit_test(NAME unitTestW2A16GemmPlugin DIRS
                      cpp/plugins/w2a16GemmPlugin)

# CuTe DSL AOT wrappers lower extended launches through the runtime's
# _cudaLaunchKernelEx entry point. Intercept it only when MoE grouped-GEMM
# artifacts (the NVFP4 MoE group, the Thor NVFP4-A16 MoE group or the SM12x
# fused NVFP4 MoE group) are linked so ordinary and QNX unit-test builds do not
# acquire a dependency on that private runtime symbol. CUDA 12.0--12.6 already
# use this linker seam for the CuTe DSL compatibility shim; the MoE groups
# target CUDA 12.8+ and therefore have no competing wrapper.
get_target_property(_moe_unit_test_definitions unitTestKernelsMoe
                    COMPILE_DEFINITIONS)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux"
   AND CUDA_CTK_VERSION VERSION_GREATER_EQUAL 12.8
   AND ("CUTE_DSL_NVFP4_MOE_ENABLED" IN_LIST _moe_unit_test_definitions
        OR "CUTE_DSL_NVFP4_A16_BLACKWELL_MOE_ENABLED" IN_LIST
           _moe_unit_test_definitions
        OR "CUTE_DSL_NVFP4_FUSED_MOE_ENABLED" IN_LIST _moe_unit_test_definitions
       ))
  target_compile_definitions(unitTestKernelsMoe
                             PRIVATE EDGELLM_TEST_WRAP_CUTEDSL_LAUNCH)
  target_link_options(unitTestKernelsMoe PRIVATE
                      "-Wl,--wrap=_cudaLaunchKernelEx")
endif()
unset(_moe_unit_test_definitions)

edgellm_add_unit_test(NAME unitTestKernelsSpeculative DIRS
                      cpp/kernels/speculative)

edgellm_add_unit_test(
  NAME
  unitTestKernelsMisc
  DIRS
  cpp/kernels
  cpp/kernels/mamba
  cpp/kernels/posEncoding
  cpp/kernels/embeddingKernels
  cpp/kernels/preprocessKernels
  cpp/kernels/talkerMLPKernels
  cpp/kernels/gdnKernels
  cpp/kernels/int4GroupwiseGemmKernels
  cpp/kernels/lora
  cpp/kernels/kvCacheUtilKernels
  cpp/kernels/multiDeviceKernels
  cpp/kernels/nvfp4A16BlackwellGemm
  cpp/kernels/nvfp4A16BlackwellGemv
  cpp/kernels/dart
  cpp/kernels/qsaIndexer
  cpp/kernels/q8_0
  cpp/kernels/PluginJitKernels)
# The embedding-kernel tests of 64-bit element offsets each hold an 8 GiB tensor
# (more than 2^32 FP16 elements), checking free device memory just before
# allocating it. The group runs alone so that no concurrent group takes that
# memory in between, or fails for lack of it.
set_tests_properties(unitTestKernelsMisc PROPERTIES RUN_SERIAL TRUE)

edgellm_add_unit_test(
  NAME
  unitTestPlugins
  DIRS
  cpp/plugins/int4GroupwiseGemmPlugin
  cpp/plugins/nvfp4A16GemmPlugin
  cpp/plugins/nvfp4A16BlackwellMoePlugin
  cpp/plugins/allReducePlugin
  cpp/plugins/compactExecution
  cpp/plugins/lowRankCandidateHeadPlugin
  cpp/plugins/mamba
  cpp/plugins/q8_0LinearPlugin
  cpp/plugins/w2a16MoePlugin)

edgellm_add_unit_test(NAME unitTestCuteDslKernels DIRS
                      kernelSrcs/int4_fp16_gemm_cutedsl)

# The pi0.5 runtime lives outside edgellmCore and is only configured when
# BUILD_EXPERIMENTAL_MODELS is on. Register the directory either way, so the
# orphan sweep below does not flag tests this configuration deliberately skips.
if(TARGET pi05Experimental)
  edgellm_add_unit_test(NAME unitTestPi05 DIRS experimental_models/pi05)
  # edgellmBuilder is not part of edgellmCore, and the export-identity tests
  # reach the pi0.5 component builder.
  target_link_libraries(unitTestPi05 PRIVATE pi05Experimental edgellmBuilder)
  target_include_directories(
    unitTestPi05 PRIVATE ${CMAKE_SOURCE_DIR}/experimental_models/pi05/cpp)
else()
  set_property(GLOBAL APPEND PROPERTY EDGELLM_REGISTERED_TEST_DIRS
                                      experimental_models/pi05)
endif()

edgellm_add_unit_test(NAME unitTestExamples DIRS examples/utils)
target_include_directories(unitTestExamples
                           PRIVATE ${CMAKE_SOURCE_DIR}/examples/cpp/common)

if(TARGET gr00tExperimental)
  edgellm_add_unit_test(NAME unitTestGr00t DIRS experimental_models/gr00t_n1d7)
  # The bundle-identity test reaches the GR00T component builder, which is not
  # part of edgellmCore.
  target_link_libraries(unitTestGr00t PRIVATE gr00tExperimental edgellmBuilder)
  target_include_directories(
    unitTestGr00t
    PRIVATE ${CMAKE_SOURCE_DIR}/experimental_models/gr00t_n1d7/cpp)
else()
  set_property(GLOBAL APPEND PROPERTY EDGELLM_REGISTERED_TEST_DIRS
                                      experimental_models/gr00t_n1d7)
endif()

if(EDGELLM_BUILD_CUDA_CHECK_TESTS)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_subdirectory(cudaStub)
  add_dependencies(unitTests safetyCudaUnitTest)
endif()
set_property(
  GLOBAL APPEND
  PROPERTY EDGELLM_REGISTERED_TEST_DIRS cudaStub
           cudaStub/edgellm_cuda_check/src cudaStub/edgellm_cuda_check/probes)

# ---------------------------------------------------------------------------
# Every test source must belong to a group.
#
# DIRS is an allowlist, so adding a test in a directory nobody registered builds
# nothing and reports nothing: the suite still passes, with the new tests simply
# absent. That failure is invisible in a green run, which is why it is checked
# here rather than left to be noticed.
#
# CONFIGURE_DEPENDS re-runs this at build time when the directory contents
# change, so the check fires on the commit that adds the file.
# ---------------------------------------------------------------------------
get_property(_registered_dirs GLOBAL PROPERTY EDGELLM_REGISTERED_TEST_DIRS)
list(APPEND _registered_dirs support)

file(GLOB_RECURSE _all_test_srcs CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/*.cu")

set(_orphans)
foreach(_src IN LISTS _all_test_srcs)
  file(RELATIVE_PATH _rel "${CMAKE_CURRENT_SOURCE_DIR}" "${_src}")
  get_filename_component(_dir "${_rel}" DIRECTORY)
  if(NOT _dir IN_LIST _registered_dirs)
    list(APPEND _orphans "${_rel}")
  endif()
endforeach()

if(_orphans)
  string(REPLACE ";" "\n  " _orphan_lines "${_orphans}")
  message(
    FATAL_ERROR
      "Unit test sources are not in any group, so they would not be built:\n"
      "  ${_orphan_lines}\n"
      "Add the containing directory to an edgellm_add_unit_test(DIRS ...) call "
      "in unittests/CMakeLists.txt.")
endif()
