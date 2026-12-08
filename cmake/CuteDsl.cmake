# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION &
# AFFILIATES. All rights reserved. SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License. You may obtain a copy of
# the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.

# cmake-format: off
# ---------------------------------------------------------------------------
# CuTe DSL unified kernel library
#
# Artifacts are looked up from:
#   cpp/kernels/cuteDSLArtifact/{arch}/{artifact_tag}/
#
# If the directory does not exist, CMake auto-extracts a matching prebuilt
# tarball from kernelSrcs/cuteDSLPrebuilt/ (e.g. cutedsl_aarch64_sm_110_cuda13.tar.gz).
# Users can also generate artifacts locally:
#   python kernelSrcs/build_cutedsl.py --gpu_arch <sm_NN>
#
# ENABLE_CUTE_DSL cache variable controls which kernel groups are linked:
#   OFF      — QNX or Safety build without CuTe DSL
#   ALL      — enable all groups found in metadata.json
#   fmha     — enable the FP16 Context/ViT FMHA baseline, plus the optimized
#              Blackwell overlay when the artifact has it
#   gdn      — enable only the GDN group
#   f16_moe  — enable the target-specific homogeneous-FP16 MoE group
#   lora     — enable the Blackwell FP16 grouped LoRA projection group
#   layernorm — enable the homogeneous FP16/BF16 LayerNorm group
#   causal_conv1d — enable the packed variable-length causal Conv1D group
#   fmha;gdn — semicolon-separated list of groups (CMake list syntax)
#
# Usage:
#   include(cmake/CuteDsl.cmake)
#   cute_dsl_setup(
#     TARGETS      target1 target2 ...   # compile definitions + include path only
#     LINK_TARGETS target3 target4 ...   # compile definitions + include path + link
#   )
#
# Per-group compile definitions set on each target:
#   CUTE_DSL_FMHA_ENABLED  — set when the fmha group is active
#   CUTE_DSL_FMHA_BLACKWELL_ENABLED — set when the artifact carries the
#                            optimized Blackwell FMHA variants
#   CUTE_DSL_GDN_ENABLED   — set when the gdn group is active
#   CUTE_DSL_F16_MOE_ENABLED — set when the f16_moe group is active
#   CUTE_DSL_LORA_ENABLED — set when the lora group is active
#   CUTE_DSL_SSD_ENABLED   — set when the ssd group is active
#   CUTE_DSL_LAYERNORM_ENABLED — set when the layernorm group is active
#   CUTE_DSL_CAUSAL_CONV1D_ENABLED — set when the causal_conv1d group is active
#   CUTE_DSL_RMSNORM_ENABLED — set when the rmsnorm group is active
#   CUTE_DSL_VIDEO_SPARSE_ATTENTION_ENABLED — set for dynamic-sequence Blackwell
#                                              video sparse attention
#   CUTE_DSL_NVFP4_A16_BLACKWELL_GEMM_ENABLED — set when the SM110 dense W4A16
#                                                GEMM group is active
#   CUTE_DSL_NVFP4_A16_BLACKWELL_MOE_ENABLED — set when the SM110 grouped W4A16
#                                               MoE GEMM group is active
#   CUTE_DSL_GEMM_ENABLED  — set when any gemm variant is active
# ---------------------------------------------------------------------------
# cmake-format: on

set(ENABLE_CUTE_DSL
    "ALL"
    CACHE
      STRING
      "CuTe DSL kernels: OFF, ALL, or semicolon-separated group list (fmha;gdn;layernorm;rmsnorm;causal_conv1d;video_sparse_attention)"
)

set(CUTE_DSL_ARTIFACT_TAG
    ""
    CACHE
      STRING
      "CuTe DSL artifact tag under cuteDSLArtifact/<arch>/ (e.g. sm_80, sm_110, sm_121). Leave empty to auto-select when unambiguous."
)

# Include guard — safe to include from multiple CMakeLists.txt directories.
if(DEFINED _CUTE_DSL_CMAKE_INCLUDED)
  return()
endif()
set(_CUTE_DSL_CMAKE_INCLUDED TRUE)

function(_cute_dsl_normalize_artifact_tag OUT_VAR INPUT_TAG)
  string(STRIP "${INPUT_TAG}" _tag)
  if(_tag STREQUAL "")
    set(${OUT_VAR}
        ""
        PARENT_SCOPE)
    return()
  endif()

  string(TOLOWER "${_tag}" _tag)
  string(REPLACE "-" "_" _tag "${_tag}")

  if(_tag MATCHES "^([0-9]+)$")
    set(_tag "sm_${CMAKE_MATCH_1}")
  elseif(_tag MATCHES "^sm([0-9]+)$")
    set(_tag "sm_${CMAKE_MATCH_1}")
  endif()

  if(NOT _tag MATCHES "^[a-z0-9_]+$")
    message(
      FATAL_ERROR "Invalid CUTE_DSL_ARTIFACT_TAG='${INPUT_TAG}'. "
                  "Use a simple directory tag such as sm_80, sm_110, or sm_121."
    )
  endif()

  set(${OUT_VAR}
      "${_tag}"
      PARENT_SCOPE)
endfunction()

function(_cute_dsl_artifact_root OUT_VAR ARCH)
  # COFF and ELF artifacts with the same architecture/tag are incompatible. Keep
  # them separate so Windows and Linux builds can share one checkout.
  if(WIN32)
    if(IS_TRT_RTX AND "${ARCH}" STREQUAL "aarch64")
      set(_root
          "${CMAKE_SOURCE_DIR}/cpp/kernels/cuteDSLArtifact/rtx/windows/${ARCH}")
    else()
      set(_root
          "${CMAKE_SOURCE_DIR}/cpp/kernels/cuteDSLArtifact/windows/${ARCH}")
    endif()
  else()
    set(_root "${CMAKE_SOURCE_DIR}/cpp/kernels/cuteDSLArtifact/${ARCH}")
  endif()
  set(${OUT_VAR}
      "${_root}"
      PARENT_SCOPE)
endfunction()

function(_cute_dsl_infer_artifact_tag OUT_VAR ARCH)
  _cute_dsl_normalize_artifact_tag(_explicit_tag "${CUTE_DSL_ARTIFACT_TAG}")
  if(NOT _explicit_tag STREQUAL "")
    set(${OUT_VAR}
        "${_explicit_tag}"
        PARENT_SCOPE)
    return()
  endif()

  set(_default_tag "")
  if("${ARCH}" STREQUAL "aarch64"
     AND DEFINED EMBEDDED_TARGET
     AND NOT EMBEDDED_TARGET STREQUAL "")
    string(TOLOWER "${EMBEDDED_TARGET}" _embedded_target)
    string(REPLACE "-" "_" _embedded_target "${_embedded_target}")
    if(_embedded_target STREQUAL "gb10")
      set(_default_tag "sm_121")
    elseif(_embedded_target STREQUAL "gb300")
      set(_default_tag "sm_103")
    elseif(_embedded_target STREQUAL "gb200")
      set(_default_tag "sm_100")
    elseif(_embedded_target STREQUAL "auto_thor" AND CUDA_CTK_VERSION
                                                     VERSION_LESS 13.0)
      set(_default_tag "sm_101")
    elseif(_embedded_target STREQUAL "auto_thor" OR _embedded_target STREQUAL
                                                    "jetson_thor")
      set(_default_tag "sm_110")
    elseif(_embedded_target STREQUAL "igx_thor")
      # IGX Thor can expose its SM110 iGPU and an SM120 dGPU to one installed
      # runtime, so its artifact carries kernels for both architectures.
      set(_default_tag "sm_110_sm_120")
    elseif(_embedded_target STREQUAL "jetson_orin")
      set(_default_tag "sm_87")
    endif()
  endif()

  if(NOT _default_tag STREQUAL "")
    set(${OUT_VAR}
        "${_default_tag}"
        PARENT_SCOPE)
    return()
  endif()

  if(CMAKE_CUDA_ARCHITECTURES)
    set(_detected_tags)
    foreach(_cuda_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
      string(REGEX REPLACE "[^0-9].*$" "" _cuda_arch "${_cuda_arch}")
      if(_cuda_arch MATCHES "^[0-9]+$")
        list(APPEND _detected_tags "sm_${_cuda_arch}")
      endif()
    endforeach()
    list(REMOVE_DUPLICATES _detected_tags)
    if(_detected_tags)
      list(JOIN _detected_tags "_" _default_tag)
      set(${OUT_VAR}
          "${_default_tag}"
          PARENT_SCOPE)
      return()
    endif()
  endif()

  _cute_dsl_artifact_root(_artifact_root "${ARCH}")
  set(_candidate_tags)
  if(EXISTS "${_artifact_root}")
    file(
      GLOB _artifact_children
      RELATIVE "${_artifact_root}"
      LIST_DIRECTORIES true
      "${_artifact_root}/*")
    foreach(_child ${_artifact_children})
      if(IS_DIRECTORY "${_artifact_root}/${_child}"
         AND EXISTS "${_artifact_root}/${_child}/metadata.json")
        list(APPEND _candidate_tags "${_child}")
      endif()
    endforeach()
  endif()

  list(LENGTH _candidate_tags _num_candidates)
  if(_num_candidates EQUAL 1)
    list(GET _candidate_tags 0 _only_tag)
    message(
      STATUS
        "CuTe DSL: inferred artifact tag '${_only_tag}' from ${_artifact_root}")
    set(${OUT_VAR}
        "${_only_tag}"
        PARENT_SCOPE)
    return()
  endif()

  if(_num_candidates GREATER 1)
    message(
      FATAL_ERROR
        "CuTe DSL artifact selection is ambiguous for arch=${ARCH}.\n"
        "Found multiple artifact tags under ${_artifact_root}: ${_candidate_tags}\n"
        "Set -DCUTE_DSL_ARTIFACT_TAG=<tag> explicitly.")
  endif()

  set(${OUT_VAR}
      ""
      PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# cute_dsl_setup()
#
# TARGETS      — targets that need compile definitions + include path
# LINK_TARGETS — targets that additionally link libcutedsl_<arch>.a
# ---------------------------------------------------------------------------
function(cute_dsl_setup)
  cmake_parse_arguments(ARG "" "" "TARGETS;LINK_TARGETS" ${ARGN})

  string(TOUPPER "${ENABLE_CUTE_DSL}" _cute_dsl_norm)

  if(_cute_dsl_norm STREQUAL "OFF")
    return()
  endif()

  # Guard against accidental empty-string assignment (e.g. -DENABLE_CUTE_DSL=).
  if(_cute_dsl_norm STREQUAL "")
    message(
      FATAL_ERROR
        "ENABLE_CUTE_DSL is set to an empty string.\n"
        "Set it to OFF, ALL, or a semicolon-separated group list (e.g. fmha;gdn)."
    )
  endif()

  # Detect host/target CPU architecture.
  string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _system_processor)
  if(_system_processor MATCHES "aarch64|arm64")
    set(_arch "aarch64")
  else()
    set(_arch "x86_64")
  endif()

  _cute_dsl_infer_artifact_tag(_artifact_tag "${_arch}")

  # Tagged artifact directory (preferred) with compatibility fallback to the
  # previous flat layout at cuteDSLArtifact/<arch>/.
  _cute_dsl_artifact_root(_artifact_root "${_arch}")
  set(_artifact_dir "${_artifact_root}")
  if(NOT _artifact_tag STREQUAL "")
    set(_tagged_artifact_dir "${_artifact_root}/${_artifact_tag}")
    if(EXISTS "${_tagged_artifact_dir}/metadata.json")
      set(_artifact_dir "${_tagged_artifact_dir}")
    elseif(EXISTS "${_artifact_root}/metadata.json")
      message(
        WARNING
          "CuTe DSL: using legacy flat artifact layout at ${_artifact_root}. "
          "Regenerate artifacts into ${_tagged_artifact_dir} to avoid cross-target overwrites."
      )
    else()
      set(_artifact_dir "${_tagged_artifact_dir}")
    endif()
  endif()

  if(WIN32)
    set(_static_lib "${_artifact_dir}/cutedsl_${_arch}.lib")
  else()
    set(_static_lib "${_artifact_dir}/libcutedsl_${_arch}.a")
  endif()
  set(_inc_dir "${_artifact_dir}/include")
  set(_metadata "${_artifact_dir}/metadata.json")
  set(_prebuilt_dir "${CMAKE_SOURCE_DIR}/kernelSrcs/cuteDSLPrebuilt")
  set(_generator_prefix "")
  set(_generator_output_arg "")
  if(WIN32)
    if(IS_TRT_RTX AND _arch STREQUAL "aarch64")
      set(_prebuilt_platform "windows_rtx_")
      set(_generator_prefix "cmake -E env CUTE_DSL_VERSION=4.9.0.dev1 ")
      set(_generator_output_arg
          " --output_dir \"${CMAKE_SOURCE_DIR}/cpp/kernels/cuteDSLArtifact/rtx\""
      )
    else()
      set(_prebuilt_platform "windows_")
    endif()
  else()
    set(_prebuilt_platform "")
  endif()
  string(REGEX MATCH "^[0-9]+" _cute_dsl_cuda_major "${CUDA_CTK_VERSION}")

  # Auto-extract a CUDA-major-matched prebuilt tarball if artifacts are not
  # present. Tarballs live in kernelSrcs/cuteDSLPrebuilt/ and are named:
  # cutedsl_{arch}_{artifact_tag}_cuda{MAJOR}.tar.gz
  if(NOT EXISTS "${_metadata}" AND NOT _artifact_tag STREQUAL "")
    set(_tarball
        "${_prebuilt_dir}/cutedsl_${_prebuilt_platform}${_arch}_${_artifact_tag}_cuda${_cute_dsl_cuda_major}.tar.gz"
    )
    if(EXISTS "${_tarball}")
      message(STATUS "CuTe DSL: extracting prebuilt from ${_tarball}")
      file(MAKE_DIRECTORY "${_artifact_root}")
      execute_process(
        COMMAND ${CMAKE_COMMAND} -E tar xzf "${_tarball}"
        WORKING_DIRECTORY "${_artifact_root}"
        RESULT_VARIABLE _tar_rc)
      if(NOT _tar_rc EQUAL 0)
        message(FATAL_ERROR "CuTe DSL: failed to extract ${_tarball}")
      endif()
    else()
      message(
        STATUS
          "CuTe DSL: no prebuilt artifact found for ${_arch}/${_artifact_tag}/cuda${_cute_dsl_cuda_major} at ${_tarball}"
      )
    endif()
  endif()

  # Validate artifacts exist.
  if(NOT EXISTS "${_static_lib}")
    string(REPLACE "_sm_" ",sm_" _artifact_gpu_arch_arg "${_artifact_tag}")
    message(
      FATAL_ERROR
        "Prebuilt CuTe DSL library not found:\n"
        "  ${_static_lib}\n"
        "Expected prebuilt tarball:\n"
        "  ${_prebuilt_dir}/cutedsl_${_prebuilt_platform}${_arch}_${_artifact_tag}_cuda${_cute_dsl_cuda_major}.tar.gz\n"
        "Provide the matching tarball above, or generate every kernel with:\n"
        "  ${_generator_prefix}python kernelSrcs/build_cutedsl.py --kernels ALL --gpu_arch ${_artifact_gpu_arch_arg} --arch ${_arch}${_generator_output_arg}\n"
        "Artifacts are generated locally under:\n"
        "  ${_artifact_dir}/")
  endif()
  set_property(GLOBAL PROPERTY EDGELLM_CUTE_DSL_STATIC_LIBRARY "${_static_lib}")
  if(NOT TARGET edgellmCuteDsl)
    add_library(edgellmCuteDsl INTERFACE)
    set_target_properties(edgellmCuteDsl PROPERTIES EXPORT_NAME CuTeDSL)
    get_filename_component(_static_lib_name "${_static_lib}" NAME)
    target_link_libraries(
      edgellmCuteDsl
      INTERFACE
        "$<BUILD_INTERFACE:${_static_lib}>"
        "$<INSTALL_INTERFACE:$<INSTALL_PREFIX>/${CMAKE_INSTALL_LIBDIR}/tensorrt_edgellm/${_static_lib_name}>"
    )
  endif()

  if(NOT EXISTS "${_metadata}")
    message(FATAL_ERROR "metadata.json not found in ${_artifact_dir}/\n"
                        "Re-run build_cutedsl.py to regenerate artifacts.")
  endif()

  if(NOT EXISTS "${_inc_dir}/cutedsl_all.h")
    message(
      FATAL_ERROR "Umbrella header cutedsl_all.h not found in ${_inc_dir}/\n"
                  "Re-run build_cutedsl.py to regenerate artifacts.")
  endif()

  # Parse the "groups" array from metadata.json. metadata.json example: {
  # "groups": ["gdn", "fmha"], "variants": [...] } Requires CMake >= 3.19 for
  # string(JSON ...).
  file(READ "${_metadata}" _meta_json)
  string(
    JSON
    _meta_gpu_arch
    ERROR_VARIABLE
    _meta_gpu_arch_err
    GET
    "${_meta_json}"
    "gpu_arch")
  if(NOT _meta_gpu_arch_err
     AND NOT _artifact_tag STREQUAL ""
     AND NOT _meta_gpu_arch STREQUAL "${_artifact_tag}")
    message(
      FATAL_ERROR
        "CuTe DSL artifact tag mismatch: selected '${_artifact_tag}' but "
        "metadata.json in ${_artifact_dir} reports gpu_arch='${_meta_gpu_arch}'."
    )
  endif()

  set(_meta_gpu_archs)
  string(JSON _n_meta_gpu_archs ERROR_VARIABLE _meta_gpu_archs_err
         LENGTH "${_meta_json}" "gpu_archs")
  if(NOT _meta_gpu_archs_err AND _n_meta_gpu_archs GREATER 0)
    math(EXPR _last_meta_gpu_arch_idx "${_n_meta_gpu_archs} - 1")
    foreach(_meta_gpu_arch_idx RANGE ${_last_meta_gpu_arch_idx})
      string(JSON _one_meta_gpu_arch GET "${_meta_json}" "gpu_archs"
             ${_meta_gpu_arch_idx})
      list(APPEND _meta_gpu_archs "${_one_meta_gpu_arch}")
    endforeach()
  elseif(NOT _meta_gpu_arch_err)
    list(APPEND _meta_gpu_archs "${_meta_gpu_arch}")
  endif()
  string(JSON _n_groups LENGTH "${_meta_json}" "groups")

  if(_n_groups EQUAL 0)
    message(
      FATAL_ERROR
        "CuTe DSL: metadata.json has empty 'groups' array in ${_artifact_dir}/. "
        "Re-run build_cutedsl.py to regenerate artifacts.")
  endif()

  math(EXPR _last_idx "${_n_groups} - 1")

  # Determine which groups to activate based on ENABLE_CUTE_DSL.
  set(_active_groups)
  foreach(_i RANGE ${_last_idx})
    string(JSON _g GET "${_meta_json}" "groups" ${_i})
    if(_cute_dsl_norm STREQUAL "ALL")
      list(APPEND _active_groups "${_g}")
    else()
      # _cute_dsl_norm is a semicolon-separated list (CMake list), e.g.
      # "FMHA;GDN".
      string(TOUPPER "${_g}" _g_upper)
      if("${_g_upper}" IN_LIST _cute_dsl_norm)
        list(APPEND _active_groups "${_g}")
      endif()
    endif()
  endforeach()

  if(NOT _active_groups)
    message(
      FATAL_ERROR
        "CuTe DSL: ENABLE_CUTE_DSL='${ENABLE_CUTE_DSL}' matched no groups in "
        "${_metadata} (available: ${_meta_json}).")
  endif()

  # Shim / --wrap branches follow the toolkit version the project uses:
  # CUDA_CTK_VERSION (see root CMakeLists.txt). Fall back to
  # CMAKE_CUDA_COMPILER_VERSION only if CTK is unset.
  if(DEFINED CUDA_CTK_VERSION AND NOT CUDA_CTK_VERSION STREQUAL "")
    set(_cute_dsl_cuda_ver "${CUDA_CTK_VERSION}")
  elseif(DEFINED CMAKE_CUDA_COMPILER_VERSION
         AND NOT CMAKE_CUDA_COMPILER_VERSION STREQUAL "")
    set(_cute_dsl_cuda_ver "${CMAKE_CUDA_COMPILER_VERSION}")
  else()
    set(_cute_dsl_cuda_ver "")
  endif()

  if(_cute_dsl_cuda_ver STREQUAL "")
    message(
      FATAL_ERROR "CuTe DSL could not determine the CUDA Toolkit version. "
                  "Set -DCUDA_CTK_VERSION to the toolkit used for this build.")
  endif()

  # 11.4 is buildable from a prebuilt artifact only: upstream nvidia-cutlass-dsl
  # ships cu12/cu13 wheels, so kernels cannot be generated there.
  if(_cute_dsl_cuda_ver VERSION_LESS 11.4)
    message(
      FATAL_ERROR
        "CuTe DSL requires CUDA Toolkit 11.4+ (detected ${_cute_dsl_cuda_ver}). "
        "Use -DENABLE_CUTE_DSL=OFF or set -DCUDA_CTK_VERSION to a supported toolkit."
    )
  endif()
  if(MSVC AND _cute_dsl_cuda_ver VERSION_LESS 12.8)
    message(
      FATAL_ERROR
        "Windows CuTe DSL artifacts require CUDA Toolkit 12.8 or newer (detected ${_cute_dsl_cuda_ver})."
    )
  endif()

  # Shim: cudaLibrary* → cu* when libcudart omits exports (e.g. some 12.0–12.6
  # embedded). From CUDA 12.8 onward, cuda_runtime_api.h declares these APIs
  # with runtime types; compiling the weak shim conflicts with those
  # declarations. Below 12.0 the cuLibrary*/cuKernel* entry points it forwards
  # to do not exist, and the 11.4 artifact resolves modules through cuModule*
  # instead, so it is not needed there either. Use INTERFACE only (no .c)
  # outside 12.0–12.6.
  set(_cutedsl_cudart_shim_src
      "${CMAKE_SOURCE_DIR}/cpp/kernels/gdnKernels/cutedsl_cuda_runtime_library_shim.c"
  )
  if(NOT TARGET trt_edgellm_cutedsl_cudart_shim)
    if(MSVC
       OR _cute_dsl_cuda_ver VERSION_LESS 12.0
       OR _cute_dsl_cuda_ver VERSION_GREATER_EQUAL 12.8)
      add_library(trt_edgellm_cutedsl_cudart_shim INTERFACE)
    else()
      if(NOT EXISTS "${_cutedsl_cudart_shim_src}")
        message(
          FATAL_ERROR
            "CuTe DSL libcudart shim source missing:\n  ${_cutedsl_cudart_shim_src}\n"
            "It must be committed with the repository (not generated).")
      endif()
      add_library(trt_edgellm_cutedsl_cudart_shim STATIC
                  "${_cutedsl_cudart_shim_src}")
      target_include_directories(trt_edgellm_cutedsl_cudart_shim
                                 PRIVATE ${CUDA_INCLUDE_DIR})
      # 12.0–12.6: AOT uses cudaKernel_t; shim needs
      # CUTEDSL_WRAP_LAUNCH_KERNEL_EX.
      if(_cute_dsl_cuda_ver VERSION_GREATER_EQUAL 12.0 AND _cute_dsl_cuda_ver
                                                           VERSION_LESS 12.8)
        target_compile_definitions(trt_edgellm_cutedsl_cudart_shim
                                   PRIVATE CUTEDSL_WRAP_LAUNCH_KERNEL_EX)
      endif()
    endif()
  endif()

  # Parse the "variants" array from metadata.json to determine which kernel
  # variants are present (used for fine-grained per-variant compile defines).
  set(_variants)
  string(JSON _n_variants ERROR_VARIABLE _json_err LENGTH "${_meta_json}"
                                                          "variants")
  if(NOT _json_err AND NOT _n_variants EQUAL 0)
    math(EXPR _last_var_idx "${_n_variants} - 1")
    foreach(_vi RANGE ${_last_var_idx})
      string(
        JSON
        _vname
        ERROR_VARIABLE
        _verr
        GET
        "${_meta_json}"
        "variants"
        ${_vi})
      if(NOT _verr AND _vname)
        list(APPEND _variants "${_vname}")
      endif()
    endforeach()
  endif()

  if("nvfp4_moe" IN_LIST _active_groups
     AND NOT "nvfp4_moe_sm110_fc2_n128_partials_fp16" IN_LIST _variants)
    message(
      FATAL_ERROR
        "NVFP4 MoE requires routed-partial FC2 artifacts. Regenerate nvfp4_moe with kernelSrcs/build_cutedsl.py."
    )
  endif()

  # The MoE, LayerNorm, and RMSNorm runners need the artifact SM metadata for
  # their availability guards. A combined artifact dispatches among all listed
  # SMs.
  if("f16_moe" IN_LIST _active_groups
     OR "w2a16_moe" IN_LIST _active_groups
     OR "lora" IN_LIST _active_groups
     OR "layernorm" IN_LIST _active_groups
     OR "rmsnorm" IN_LIST _active_groups
     OR "ssd" IN_LIST _active_groups)
    list(LENGTH _meta_gpu_archs _meta_gpu_arch_count)
    if(_meta_gpu_arch_count GREATER 1)
      set(_cute_dsl_multi_arch TRUE)
    elseif(NOT _meta_gpu_arch_err AND _meta_gpu_arch MATCHES "^sm_([0-9]+)$")
      set(_meta_sm "${CMAKE_MATCH_1}")
    else()
      message(
        FATAL_ERROR
          "CuTe DSL exact-SM metadata gpu_arch must have form sm_<NN>, got '${_meta_gpu_arch}' in ${_metadata}."
      )
    endif()
  endif()

  # build_cutedsl.py packs the generated kernel objects and the target-arch CuTe
  # DSL static runtime shim objects into libcutedsl_${_arch}.a. CMake does not
  # link libcute_dsl_runtime.so; native and cross artifacts are self-contained
  # apart from the normal CUDA driver/runtime libraries.

  # Apply compile definitions and include path to all targets.
  foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
    target_include_directories(${_tgt} SYSTEM PRIVATE "${_inc_dir}")
    foreach(_g ${_active_groups})
      string(TOUPPER "${_g}" _gu)
      target_compile_definitions(${_tgt} PRIVATE "CUTE_DSL_${_gu}_ENABLED")
    endforeach()
  endforeach()

  # The optimized Blackwell FMHA overlay is identified by its variants so a
  # combined artifact can carry it alongside the portable FMHA-v2 family.
  list(FIND _variants "fmha_d64" _fmha_blackwell_idx)
  if(NOT ${_fmha_blackwell_idx} EQUAL -1 AND "fmha" IN_LIST _active_groups)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(${_tgt}
                                 PRIVATE "CUTE_DSL_FMHA_BLACKWELL_ENABLED")
    endforeach()
  endif()

  # Group-32 W4A16 variants (`_g32` suffix) are optional in an artifact: older
  # prebuilt packs only carry group 128, so the plugin's group-32 set is gated.
  # One probe per kernel family: the GEMM and GEMV loaders reference every
  # module of their set, so a missing variant breaks the build, not the gate.
  list(FIND _variants "int4_fp16_gemm_16x128x64_s3_sk1_g32" _int4_g32_idx)
  list(FIND _variants "int4_fp16_gemv_m1_g32" _int4_gemv_g32_idx)
  if(NOT ${_int4_g32_idx} EQUAL -1
     AND NOT ${_int4_gemv_g32_idx} EQUAL -1
     AND "int4_fp16_gemm" IN_LIST _active_groups)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(${_tgt}
                                 PRIVATE "CUTE_DSL_INT4_FP16_GEMM_G32_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: group-32 INT4 W4A16 variants found - CUTE_DSL_INT4_FP16_GEMM_G32_ENABLED set"
    )
  endif()

  # Variant-specific GDN paths require the runner enabled by the gdn group;
  # artifact availability alone must not activate them.
  list(FIND _variants "gdn_prefill_blackwell" _bw_idx)
  if(NOT ${_bw_idx} EQUAL -1 AND "gdn" IN_LIST _active_groups)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(${_tgt}
                                 PRIVATE "CUTE_DSL_GDN_BLACKWELL_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: Blackwell GDN prefill variant found — CUTE_DSL_GDN_BLACKWELL_ENABLED set"
    )
  endif()

  # Check for the Blackwell GeForce GDN prefill variant.
  list(FIND _variants "gdn_prefill_blackwell_geforce"
       _gdn_blackwell_geforce_idx)
  if(NOT ${_gdn_blackwell_geforce_idx} EQUAL -1 AND "gdn" IN_LIST
                                                    _active_groups)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GDN_BLACKWELL_GEFORCE_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: Blackwell GeForce GDN prefill variant found — CUTE_DSL_GDN_BLACKWELL_GEFORCE_ENABLED set"
    )
  endif()

  set(_ssd_packed_found TRUE)
  set(_ssd_packed_no_softplus_found TRUE)
  foreach(_ssd_dim 64 80 128)
    foreach(_ssd_state 64 128)
      if(NOT "ssd_prefill_packed_d${_ssd_dim}_n${_ssd_state}" IN_LIST _variants)
        set(_ssd_packed_found FALSE)
      endif()
      if(NOT "ssd_prefill_packed_d${_ssd_dim}_n${_ssd_state}_no_softplus"
         IN_LIST _variants)
        set(_ssd_packed_no_softplus_found FALSE)
      endif()
    endforeach()
  endforeach()
  if(_ssd_packed_found AND "ssd" IN_LIST _active_groups)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(${_tgt} PRIVATE "CUTE_DSL_SSD_PACKED_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: packed five-kernel SSD — CUTE_DSL_SSD_PACKED_ENABLED set")
  endif()

  if(_ssd_packed_found
     AND _ssd_packed_no_softplus_found
     AND "ssd" IN_LIST _active_groups)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_SSD_PACKED_NO_SOFTPLUS_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: packed raw-dt SSD — CUTE_DSL_SSD_PACKED_NO_SOFTPLUS_ENABLED set"
    )
  endif()

  set(_ssd_sm12x_found TRUE)
  foreach(_ssd_sm12x_dim 64 80 128)
    foreach(_ssd_sm12x_state 64 128)
      if(NOT "ssd_prefill_sm12x_d${_ssd_sm12x_dim}_n${_ssd_sm12x_state}"
         IN_LIST _variants)
        set(_ssd_sm12x_found FALSE)
      endif()
    endforeach()
  endforeach()
  if(_ssd_sm12x_found AND "ssd" IN_LIST _active_groups)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(${_tgt} PRIVATE "CUTE_DSL_SSD_SM12X_ENABLED")
    endforeach()
  endif()

  set(_ssd_sm12x_no_softplus_found TRUE)
  foreach(_ssd_sm12x_dim 64 80 128)
    foreach(_ssd_sm12x_state 64 128)
      if(NOT
         "ssd_prefill_sm12x_d${_ssd_sm12x_dim}_n${_ssd_sm12x_state}_no_softplus"
         IN_LIST _variants)
        set(_ssd_sm12x_no_softplus_found FALSE)
      endif()
    endforeach()
  endforeach()
  if(_ssd_sm12x_found
     AND _ssd_sm12x_no_softplus_found
     AND "ssd" IN_LIST _active_groups)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_SSD_SM12X_NO_SOFTPLUS_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: SM12x raw-dt SSD — CUTE_DSL_SSD_SM12X_NO_SOFTPLUS_ENABLED set"
    )
  endif()

  # The Blackwell SSD runner references the full variant set under one define.
  # Keep the path disabled when an older or incomplete artifact pack is used.
  set(_ssd_bw_found TRUE)
  foreach(
    _ssd_bw_name
    "ssd_prefill_blackwell_d64_n128"
    "ssd_prefill_blackwell_d64_n128_init_states"
    "ssd_prefill_blackwell_d80_n128"
    "ssd_prefill_blackwell_d80_n128_init_states"
    "ssd_prefill_blackwell_d64_n64"
    "ssd_prefill_blackwell_d64_n64_init_states")
    list(FIND _variants "${_ssd_bw_name}" _ssd_bw_idx)
    if(${_ssd_bw_idx} EQUAL -1)
      set(_ssd_bw_found FALSE)
      break()
    endif()
  endforeach()
  if(_ssd_bw_found)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(${_tgt}
                                 PRIVATE "CUTE_DSL_SSD_BLACKWELL_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: Blackwell SSD prefill variant(s) found — CUTE_DSL_SSD_BLACKWELL_ENABLED set"
    )
  endif()

  if("w2a16_gemm" IN_LIST _active_groups)
    # The runner is compiled for the kernel families of the artifact: Blackwell
    # (sm_100/103/110, CUDA 13) and Blackwell GeForce (sm_120/121). A multi-SM
    # artifact dispatches by the running device.
    set(_w2a16_gemm_families)
    foreach(_gpu_arch IN LISTS _meta_gpu_archs)
      if(_gpu_arch MATCHES "^sm_(100|103|110)$")
        list(APPEND _w2a16_gemm_families "CUTE_DSL_W2A16_GEMM_BLACKWELL=1")
      elseif(_gpu_arch MATCHES "^sm_(120|121)$")
        list(APPEND _w2a16_gemm_families
             "CUTE_DSL_W2A16_GEMM_BLACKWELL_GEFORCE=1")
      else()
        message(
          FATAL_ERROR
            "W2A16 GEMM supports sm_100/103/110 (CUDA 13) and sm_120/121 artifacts; got '${_gpu_arch}'."
        )
      endif()
    endforeach()
    if(NOT _w2a16_gemm_families)
      message(
        FATAL_ERROR
          "W2A16 GEMM requires at least one target SM in the artifact.")
    endif()
    list(REMOVE_DUPLICATES _w2a16_gemm_families)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(${_tgt} PRIVATE ${_w2a16_gemm_families})
    endforeach()
  endif()

  if("w2a16_moe" IN_LIST _active_groups)
    set(_w2a16_sms)
    set(_w2a16_thor FALSE)
    set(_w2a16_fused FALSE)
    foreach(_gpu_arch IN LISTS _meta_gpu_archs)
      if(_gpu_arch MATCHES "^sm_(101|110)$")
        list(APPEND _w2a16_sms "${CMAKE_MATCH_1}")
        set(_w2a16_thor TRUE)
      elseif(_gpu_arch MATCHES "^sm_(120|121)$")
        list(APPEND _w2a16_sms "${CMAKE_MATCH_1}")
        set(_w2a16_fused TRUE)
      endif()
    endforeach()
    if(NOT _w2a16_sms)
      message(
        FATAL_ERROR
          "W2A16 MoE requires at least one supported target SM (101, 110, 120 or 121) in the artifact."
      )
    endif()
    # A combined Thor + SM120/SM121 artifact carries both the UMMA and the fused
    # AOT variants; the runner picks one from the device SM at run time. CXX
    # only, because nvcc would split the comma-separated value.
    list(JOIN _w2a16_sms "$<COMMA>" _w2a16_sm_list)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt}
        PRIVATE
          "$<$<COMPILE_LANGUAGE:CXX>:CUTE_DSL_W2A16_MOE_ARTIFACT_SMS=${_w2a16_sm_list}>"
      )
      if(_w2a16_thor)
        target_compile_definitions(${_tgt}
                                   PRIVATE "CUTE_DSL_W2A16_MOE_THOR_ENABLED")
      endif()
      if(_w2a16_fused)
        target_compile_definitions(${_tgt}
                                   PRIVATE "CUTE_DSL_W2A16_MOE_FUSED_ENABLED")
      endif()
    endforeach()
  endif()

  # The compact-execution predicates of gated_delta_net and causal_conv1d accept
  # an SM only when the artifact carries its kernels (cuteDslArtifactCarriesSm):
  # the group macros alone do not say which SMs an artifact was built for. CXX
  # only, because nvcc would split the comma-separated value.
  if("gdn" IN_LIST _active_groups OR "causal_conv1d" IN_LIST _active_groups)
    set(_artifact_sms)
    foreach(_artifact_gpu_arch ${_meta_gpu_archs})
      if(_artifact_gpu_arch MATCHES "^sm_([0-9]+)$")
        list(APPEND _artifact_sms "${CMAKE_MATCH_1}")
      endif()
    endforeach()
    if(_artifact_sms)
      list(JOIN _artifact_sms "$<COMMA>" _artifact_sm_list)
      foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
        target_compile_definitions(
          ${_tgt}
          PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:CUTE_DSL_ARTIFACT_SMS=${_artifact_sm_list}>"
        )
      endforeach()
    endif()
  endif()

  if("video_sparse_attention" IN_LIST _active_groups)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      foreach(_video_gpu_arch ${_meta_gpu_archs})
        if(NOT _video_gpu_arch MATCHES "^sm_([0-9]+)$")
          message(
            FATAL_ERROR
              "Invalid video sparse-attention SM '${_video_gpu_arch}' in ${_metadata}."
          )
        endif()
        target_compile_definitions(
          ${_tgt}
          PRIVATE
            "CUTE_DSL_VIDEO_SPARSE_ATTENTION_ARTIFACT_SM_${CMAKE_MATCH_1}=1")
      endforeach()
    endforeach()
  endif()

  foreach(_group f16_moe rmsnorm layernorm ssd)
    if(NOT "${_group}" IN_LIST _active_groups)
      continue()
    endif()
    string(TOUPPER "${_group}" _group_upper)
    set(_artifact_sms)
    foreach(_gpu_arch IN LISTS _meta_gpu_archs)
      if(NOT _gpu_arch MATCHES "^sm_([0-9]+)$")
        message(
          FATAL_ERROR "Invalid ${_group} SM '${_gpu_arch}' in ${_metadata}.")
      endif()
      list(APPEND _artifact_sms "${CMAKE_MATCH_1}")
    endforeach()
    if(_cute_dsl_multi_arch)
      if(_group STREQUAL "f16_moe")
        list(FILTER _artifact_sms INCLUDE REGEX
             "^(80|86|87|89|100|101|103|110|120|121)$")
      elseif(_group STREQUAL "ssd")
        list(FILTER _artifact_sms INCLUDE REGEX
             "^(80|86|87|89|90|100|101|103|110|120|121)$")
      else()
        list(FILTER _artifact_sms INCLUDE REGEX
             "^(80|86|87|90|100|101|103|110|120|121)$")
      endif()
    endif()
    list(JOIN _artifact_sms "$<COMMA>" _artifact_sm_list)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      # nvcc splits comma-separated definitions; only the C++ runners use this
      # list.
      target_compile_definitions(
        ${_tgt}
        PRIVATE
          "$<$<COMPILE_LANGUAGE:CXX>:CUTE_DSL_${_group_upper}_ARTIFACT_SMS=${_artifact_sm_list}>"
      )
      if(_cute_dsl_multi_arch)
        target_compile_definitions(
          ${_tgt} PRIVATE "CUTE_DSL_${_group_upper}_MULTI_ARCH_ENABLED")
        foreach(_gpu_arch IN LISTS _meta_gpu_archs)
          string(REGEX REPLACE "^sm_" "" _sm "${_gpu_arch}")
          target_compile_definitions(
            ${_tgt} PRIVATE "CUTE_DSL_${_group_upper}_ARTIFACT_SM_${_sm}=1")
        endforeach()
      else()
        target_compile_definitions(
          ${_tgt} PRIVATE "CUTE_DSL_${_group_upper}_ARTIFACT_SM=${_meta_sm}")
      endif()
    endforeach()
  endforeach()
  if("lora" IN_LIST _active_groups)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      if(_cute_dsl_multi_arch)
        target_compile_definitions(${_tgt}
                                   PRIVATE "CUTE_DSL_LORA_MULTI_ARCH_ENABLED")
      else()
        target_compile_definitions(
          ${_tgt} PRIVATE "CUTE_DSL_LORA_ARTIFACT_SM=${_meta_sm}")
      endif()
    endforeach()
  endif()
  list(FIND _variants "f16_moe_ampere_grouped_fp16" _f16_moe_ampere_idx)
  if(NOT ${_f16_moe_ampere_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(${_tgt}
                                 PRIVATE "CUTE_DSL_F16_MOE_AMPERE_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: f16_moe Ampere grouped GEMM found — CUTE_DSL_F16_MOE_AMPERE_ENABLED set"
    )
  endif()

  list(FIND _variants "f16_moe_blackwell_grouped_fp16" _f16_moe_blackwell_idx)
  if(NOT ${_f16_moe_blackwell_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(${_tgt}
                                 PRIVATE "CUTE_DSL_F16_MOE_BLACKWELL_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: f16_moe Blackwell grouped GEMM found — CUTE_DSL_F16_MOE_BLACKWELL_ENABLED set"
    )
  endif()

  list(FIND _variants "f16_moe_blackwell_geforce_grouped_fp16"
       _f16_moe_blackwell_geforce_idx)
  if(NOT ${_f16_moe_blackwell_geforce_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_F16_MOE_BLACKWELL_GEFORCE_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: f16_moe Blackwell GeForce grouped GEMM found — CUTE_DSL_F16_MOE_BLACKWELL_GEFORCE_ENABLED set"
    )
  endif()

  list(FIND _variants "lora_blackwell_grouped_fp16" _lora_blackwell_idx)
  list(FIND _variants "lora_blackwell_grouped_fp16_fused" _lora_fused_idx)
  list(FIND _variants "lora_blackwell_metadata" _lora_metadata_idx)
  if(NOT ${_lora_blackwell_idx} EQUAL -1
     AND NOT ${_lora_fused_idx} EQUAL -1
     AND NOT ${_lora_metadata_idx} EQUAL -1
     AND "lora" IN_LIST _active_groups)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(${_tgt}
                                 PRIVATE "CUTE_DSL_LORA_BLACKWELL_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: LoRA Blackwell grouped GEMM found — CUTE_DSL_LORA_BLACKWELL_ENABLED set"
    )
  endif()

  # Per-variant defines for GEMM kernels (Talker MLP cuBLAS replacement). The
  # runner expects clean architecture-level names rather than raw variant IDs.
  list(FIND _variants "gemm_ampere_decode_fp16" _gemm_ampere_decode_idx)
  if(NOT ${_gemm_ampere_decode_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_AMPERE_ENABLED"
                        "CUTE_DSL_GEMM_AMPERE_DECODE_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_ampere_decode_fp16 variant found — CUTE_DSL_GEMM_AMPERE_DECODE_ENABLED set"
    )
  endif()

  list(FIND _variants "gemm_ampere_small_prefill_fp16"
       _gemm_ampere_small_prefill_idx)
  if(NOT ${_gemm_ampere_small_prefill_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_AMPERE_ENABLED"
                        "CUTE_DSL_GEMM_AMPERE_SMALL_PREFILL_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_ampere_small_prefill_fp16 variant found — CUTE_DSL_GEMM_AMPERE_SMALL_PREFILL_ENABLED set"
    )
  endif()

  list(FIND _variants "gemm_ampere_medium_prefill_fp16"
       _gemm_ampere_medium_prefill_idx)
  if(NOT ${_gemm_ampere_medium_prefill_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_AMPERE_ENABLED"
                        "CUTE_DSL_GEMM_AMPERE_MEDIUM_PREFILL_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_ampere_medium_prefill_fp16 variant found — CUTE_DSL_GEMM_AMPERE_MEDIUM_PREFILL_ENABLED set"
    )
  endif()

  list(FIND _variants "gemm_ampere_large_prefill_fp16"
       _gemm_ampere_large_prefill_idx)
  if(NOT ${_gemm_ampere_large_prefill_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_AMPERE_ENABLED"
                        "CUTE_DSL_GEMM_AMPERE_LARGE_PREFILL_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_ampere_large_prefill_fp16 variant found — CUTE_DSL_GEMM_AMPERE_LARGE_PREFILL_ENABLED set"
    )
  endif()

  list(FIND _variants "gemm_ampere_splitk4_fp16" _gemm_ampere_splitk4_idx)
  if(NOT ${_gemm_ampere_splitk4_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_AMPERE_ENABLED"
                        "CUTE_DSL_GEMM_AMPERE_SPLITK4_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_ampere_splitk4_fp16 — CUTE_DSL_GEMM_AMPERE_SPLITK4_ENABLED set"
    )
  endif()

  list(FIND _variants "gemm_ampere_splitk2_fp16" _gemm_ampere_splitk2_idx)
  if(NOT ${_gemm_ampere_splitk2_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_AMPERE_ENABLED"
                        "CUTE_DSL_GEMM_AMPERE_SPLITK2_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_ampere_splitk2_fp16 — CUTE_DSL_GEMM_AMPERE_SPLITK2_ENABLED set"
    )
  endif()

  # Fused epilogue variants (Plan C: bias+SiLU for FC1, bias-only for FC2)
  list(FIND _variants "gemm_ampere_medium_bias_silu_fp16"
       _gemm_ampere_medium_bias_silu_idx)
  if(NOT ${_gemm_ampere_medium_bias_silu_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_AMPERE_ENABLED"
                        "CUTE_DSL_GEMM_AMPERE_MEDIUM_BIAS_SILU_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_ampere_medium_bias_silu_fp16 — CUTE_DSL_GEMM_AMPERE_MEDIUM_BIAS_SILU_ENABLED set"
    )
  endif()

  list(FIND _variants "gemm_ampere_medium_bias_fp16"
       _gemm_ampere_medium_bias_idx)
  if(NOT ${_gemm_ampere_medium_bias_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_AMPERE_ENABLED"
                        "CUTE_DSL_GEMM_AMPERE_MEDIUM_BIAS_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_ampere_medium_bias_fp16 — CUTE_DSL_GEMM_AMPERE_MEDIUM_BIAS_ENABLED set"
    )
  endif()

  list(FIND _variants "gemm_bw_geforce_small_fp16" _gemm_bw_geforce_small_idx)
  if(NOT ${_gemm_bw_geforce_small_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_BLACKWELL_GEFORCE_SMALL_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_bw_geforce_small_fp16 variant found — CUTE_DSL_GEMM_BLACKWELL_GEFORCE_SMALL_ENABLED set"
    )
  endif()

  list(FIND _variants "gemm_blackwell_fp16" _gemm_blackwell_idx)
  if(NOT ${_gemm_blackwell_idx} EQUAL -1)
    foreach(
      _dual_gemm_variant IN
      ITEMS dual_gemm_blackwell_decode_fp16 dual_gemm_blackwell_prefill_fp16
            dual_gemm_blackwell_large_fp16)
      list(FIND _variants "${_dual_gemm_variant}" _dual_gemm_idx)
      if(${_dual_gemm_idx} EQUAL -1)
        message(
          FATAL_ERROR
            "CuTe DSL Blackwell GEMM artifact in ${_artifact_dir} is missing "
            "required variant '${_dual_gemm_variant}'. Regenerate this target's "
            "artifact using kernelSrcs/build_cutedsl.py --kernels gemm from the "
            "current source revision.")
      endif()
    endforeach()
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(${_tgt}
                                 PRIVATE "CUTE_DSL_GEMM_BLACKWELL_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_blackwell_fp16 variant found — CUTE_DSL_GEMM_BLACKWELL_ENABLED set"
    )
  endif()

  list(FIND _variants "gemm_bw_geforce_fp16" _gemm_bw_geforce_idx)
  if(NOT ${_gemm_bw_geforce_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_BLACKWELL_GEFORCE_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_bw_geforce_fp16 variant found — CUTE_DSL_GEMM_BLACKWELL_GEFORCE_ENABLED set"
    )
  endif()

  # Blackwell DC fused epilogue variants
  list(FIND _variants "gemm_blackwell_bias_silu_fp16"
       _gemm_blackwell_bias_silu_idx)
  if(NOT ${_gemm_blackwell_bias_silu_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_BLACKWELL_BIAS_SILU_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_blackwell_bias_silu_fp16 — CUTE_DSL_GEMM_BLACKWELL_BIAS_SILU_ENABLED set"
    )
  endif()

  list(FIND _variants "gemm_blackwell_bias_fp16" _gemm_blackwell_bias_idx)
  if(NOT ${_gemm_blackwell_bias_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(${_tgt}
                                 PRIVATE "CUTE_DSL_GEMM_BLACKWELL_BIAS_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_blackwell_bias_fp16 — CUTE_DSL_GEMM_BLACKWELL_BIAS_ENABLED set"
    )
  endif()

  # Blackwell DC small-tile variants (tile=64x128 cluster=(1,2)) for M <= 512.
  list(FIND _variants "gemm_blackwell_small_fp16" _gemm_blackwell_small_idx)
  if(NOT ${_gemm_blackwell_small_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_BLACKWELL_SMALL_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_blackwell_small_fp16 — CUTE_DSL_GEMM_BLACKWELL_SMALL_ENABLED set"
    )
  endif()

  list(FIND _variants "gemm_blackwell_small_bias_silu_fp16"
       _gemm_blackwell_small_bias_silu_idx)
  if(NOT ${_gemm_blackwell_small_bias_silu_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_BLACKWELL_SMALL_BIAS_SILU_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_blackwell_small_bias_silu_fp16 — CUTE_DSL_GEMM_BLACKWELL_SMALL_BIAS_SILU_ENABLED set"
    )
  endif()

  list(FIND _variants "gemm_blackwell_small_bias_fp16"
       _gemm_blackwell_small_bias_idx)
  if(NOT ${_gemm_blackwell_small_bias_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_BLACKWELL_SMALL_BIAS_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_blackwell_small_bias_fp16 — CUTE_DSL_GEMM_BLACKWELL_SMALL_BIAS_ENABLED set"
    )
  endif()

  # Blackwell DC small-tile FP16-in/FP32-out variant (tile=64x128, FP32 C
  # epilogue) for the parakeet mel GEMM (mel power spans ~17 orders of magnitude
  # and must not flush to zero in FP16 before the natural-log stats).
  list(FIND _variants "gemm_blackwell_small_fp16in_fp32out"
       _gemm_blackwell_small_fp16in_fp32out_idx)
  if(NOT ${_gemm_blackwell_small_fp16in_fp32out_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_BLACKWELL_SMALL_FP16IN_FP32OUT_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_blackwell_small_fp16in_fp32out — CUTE_DSL_GEMM_BLACKWELL_SMALL_FP16IN_FP32OUT_ENABLED set"
    )
  endif()

  # Blackwell DC 2-CTA variants (tile=256x256 cluster=(2,1) use_2cta=True) for
  # low-SM-count GPUs (Thor) at M >= 256.
  list(FIND _variants "gemm_blackwell_2cta_fp16" _gemm_blackwell_2cta_idx)
  if(NOT ${_gemm_blackwell_2cta_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(${_tgt}
                                 PRIVATE "CUTE_DSL_GEMM_BLACKWELL_2CTA_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_blackwell_2cta_fp16 — CUTE_DSL_GEMM_BLACKWELL_2CTA_ENABLED set"
    )
  endif()

  list(FIND _variants "gemm_blackwell_2cta_bias_silu_fp16"
       _gemm_blackwell_2cta_bias_silu_idx)
  if(NOT ${_gemm_blackwell_2cta_bias_silu_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_BLACKWELL_2CTA_BIAS_SILU_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_blackwell_2cta_bias_silu_fp16 — CUTE_DSL_GEMM_BLACKWELL_2CTA_BIAS_SILU_ENABLED set"
    )
  endif()

  list(FIND _variants "gemm_blackwell_2cta_bias_fp16"
       _gemm_blackwell_2cta_bias_idx)
  if(NOT ${_gemm_blackwell_2cta_bias_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_BLACKWELL_2CTA_BIAS_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_blackwell_2cta_bias_fp16 — CUTE_DSL_GEMM_BLACKWELL_2CTA_BIAS_ENABLED set"
    )
  endif()

  # BW GeForce fused epilogue variants
  list(FIND _variants "gemm_bw_geforce_bias_silu_fp16"
       _gemm_bw_geforce_bias_silu_idx)
  if(NOT ${_gemm_bw_geforce_bias_silu_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_BW_GEFORCE_BIAS_SILU_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_bw_geforce_bias_silu_fp16 — CUTE_DSL_GEMM_BW_GEFORCE_BIAS_SILU_ENABLED set"
    )
  endif()

  list(FIND _variants "gemm_bw_geforce_bias_fp16" _gemm_bw_geforce_bias_idx)
  if(NOT ${_gemm_bw_geforce_bias_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_BW_GEFORCE_BIAS_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_bw_geforce_bias_fp16 — CUTE_DSL_GEMM_BW_GEFORCE_BIAS_ENABLED set"
    )
  endif()

  # NVFP4 GEMM variants. The umbrella CUTE_DSL_GEMM_NVFP4_ENABLED comes from the
  # active gemm_nvfp4 group; these per-variant defines let callers compile only
  # the AOT entry points present in the selected artifact.
  list(FIND _variants "dual_gemm_blackwell_nvfp4_fp16" _dual_gemm_nvfp4_idx)
  list(FIND _variants "dual_gemm_blackwell_nvfp4_output"
       _dual_gemm_nvfp4_output_idx)
  list(FIND _variants "dual_gemm_blackwell_nvfp4_output_mix_ab"
       _dual_gemm_nvfp4_mix_ab_idx)
  list(FIND _variants "dual_gemm_blackwell_nvfp4_output_mix_b"
       _dual_gemm_nvfp4_mix_b_idx)
  if(NOT ${_dual_gemm_nvfp4_idx} EQUAL -1 OR NOT ${_dual_gemm_nvfp4_output_idx}
                                             EQUAL -1)
    if(${_dual_gemm_nvfp4_idx} EQUAL -1
       OR ${_dual_gemm_nvfp4_output_idx} EQUAL -1
       OR ${_dual_gemm_nvfp4_mix_ab_idx} EQUAL -1
       OR ${_dual_gemm_nvfp4_mix_b_idx} EQUAL -1)
      message(
        FATAL_ERROR
          "CuTe DSL NVFP4 dual GEMM artifact in ${_artifact_dir} requires FP16 and all three "
          "NVFP4 output tactic variants. Regenerate this target's artifact "
          "using kernelSrcs/build_cutedsl.py --kernels gemm_nvfp4 from the "
          "current source revision.")
    endif()
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(${_tgt}
                                 PRIVATE "CUTE_DSL_DUAL_GEMM_NVFP4_ENABLED")
    endforeach()
  endif()

  list(FIND _variants "gemm_blackwell_nvfp4_fp16_tn64"
       _gemm_bw_nvfp4_fp16_tn64_idx)
  if(NOT ${_gemm_bw_nvfp4_fp16_tn64_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_BLACKWELL_NVFP4_FP16_TN64_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_blackwell_nvfp4_fp16_tn64 — CUTE_DSL_GEMM_BLACKWELL_NVFP4_FP16_TN64_ENABLED set"
    )
  endif()

  list(FIND _variants "gemm_blackwell_nvfp4_fp16_tn128"
       _gemm_bw_nvfp4_fp16_tn128_idx)
  if(NOT ${_gemm_bw_nvfp4_fp16_tn128_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_BLACKWELL_NVFP4_FP16_TN128_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_blackwell_nvfp4_fp16_tn128 — CUTE_DSL_GEMM_BLACKWELL_NVFP4_FP16_TN128_ENABLED set"
    )
  endif()

  list(FIND _variants "gemm_blackwell_nvfp4_fp8_tn64"
       _gemm_bw_nvfp4_fp8_tn64_idx)
  if(NOT ${_gemm_bw_nvfp4_fp8_tn64_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_BLACKWELL_NVFP4_FP8_TN64_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_blackwell_nvfp4_fp8_tn64 — CUTE_DSL_GEMM_BLACKWELL_NVFP4_FP8_TN64_ENABLED set"
    )
  endif()

  list(FIND _variants "gemm_blackwell_nvfp4_fp8_tn128"
       _gemm_bw_nvfp4_fp8_tn128_idx)
  if(NOT ${_gemm_bw_nvfp4_fp8_tn128_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_BLACKWELL_NVFP4_FP8_TN128_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_blackwell_nvfp4_fp8_tn128 — CUTE_DSL_GEMM_BLACKWELL_NVFP4_FP8_TN128_ENABLED set"
    )
  endif()

  # Warp-specialised NVFP4 GEMM variants. Per-variant defines follow the
  # CUTE_DSL_GEMM_BLACKWELL_NVFP4_WS_<OUT_DTYPE>_TN<N>_ENABLED pattern so
  # callers can compile the FP16-output and FP8-output paths independently.
  list(FIND _variants "gemm_blackwell_nvfp4_ws_fp16_tn64"
       _gemm_bw_nvfp4_ws_fp16_tn64_idx)
  if(NOT ${_gemm_bw_nvfp4_ws_fp16_tn64_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_BLACKWELL_NVFP4_WS_FP16_TN64_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_blackwell_nvfp4_ws_fp16_tn64 — CUTE_DSL_GEMM_BLACKWELL_NVFP4_WS_FP16_TN64_ENABLED set"
    )
  endif()

  list(FIND _variants "gemm_blackwell_nvfp4_ws_fp16_tn128"
       _gemm_bw_nvfp4_ws_fp16_tn128_idx)
  if(NOT ${_gemm_bw_nvfp4_ws_fp16_tn128_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_BLACKWELL_NVFP4_WS_FP16_TN128_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_blackwell_nvfp4_ws_fp16_tn128 — CUTE_DSL_GEMM_BLACKWELL_NVFP4_WS_FP16_TN128_ENABLED set"
    )
  endif()

  list(FIND _variants "gemm_blackwell_nvfp4_ws_fp16_tn256"
       _gemm_bw_nvfp4_ws_fp16_tn256_idx)
  if(NOT ${_gemm_bw_nvfp4_ws_fp16_tn256_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_BLACKWELL_NVFP4_WS_FP16_TN256_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_blackwell_nvfp4_ws_fp16_tn256 — CUTE_DSL_GEMM_BLACKWELL_NVFP4_WS_FP16_TN256_ENABLED set"
    )
  endif()

  list(FIND _variants "gemm_blackwell_nvfp4_ws_fp8_tn64"
       _gemm_bw_nvfp4_ws_fp8_tn64_idx)
  if(NOT ${_gemm_bw_nvfp4_ws_fp8_tn64_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_BLACKWELL_NVFP4_WS_FP8_TN64_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_blackwell_nvfp4_ws_fp8_tn64 — CUTE_DSL_GEMM_BLACKWELL_NVFP4_WS_FP8_TN64_ENABLED set"
    )
  endif()

  list(FIND _variants "gemm_blackwell_nvfp4_ws_fp8_tn128"
       _gemm_bw_nvfp4_ws_fp8_tn128_idx)
  if(NOT ${_gemm_bw_nvfp4_ws_fp8_tn128_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt} PRIVATE "CUTE_DSL_GEMM_BLACKWELL_NVFP4_WS_FP8_TN128_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_blackwell_nvfp4_ws_fp8_tn128 — CUTE_DSL_GEMM_BLACKWELL_NVFP4_WS_FP8_TN128_ENABLED set"
    )
  endif()

  # Dense SM110 W4A16 variants. The group supports both IO dtypes and dispatch
  # relies on all six token tiles, so an active group must provide both complete
  # sets. An inactive group must not leak variant-derived feature guards.
  if("nvfp4_a16_blackwell_gemm" IN_LIST _active_groups)
    set(_nvfp4_a16_tiles 8 16 32 64 128 256)
    list(LENGTH _nvfp4_a16_tiles _nvfp4_a16_expected_count)
    foreach(_nvfp4_a16_dtype fp16 bf16)
      string(TOUPPER "${_nvfp4_a16_dtype}" _nvfp4_a16_dtype_upper)
      set(_nvfp4_a16_found_variants)
      set(_nvfp4_a16_missing_variants)
      foreach(_nvfp4_a16_tile ${_nvfp4_a16_tiles})
        set(_nvfp4_a16_variant
            "nvfp4_a16_blackwell_gemm_${_nvfp4_a16_dtype}_tm128_tn${_nvfp4_a16_tile}_tk64"
        )
        list(FIND _variants "${_nvfp4_a16_variant}" _nvfp4_a16_idx)
        if(NOT ${_nvfp4_a16_idx} EQUAL -1)
          list(APPEND _nvfp4_a16_found_variants "${_nvfp4_a16_variant}")
        else()
          list(APPEND _nvfp4_a16_missing_variants "${_nvfp4_a16_variant}")
        endif()
      endforeach()

      list(LENGTH _nvfp4_a16_found_variants _nvfp4_a16_found_count)
      if(NOT _nvfp4_a16_found_count EQUAL _nvfp4_a16_expected_count)
        message(
          FATAL_ERROR
            "CuTe DSL: incomplete ${_nvfp4_a16_dtype_upper} dense W4A16 artifact set in ${_metadata}.\n"
            "Found: ${_nvfp4_a16_found_variants}\n"
            "Missing: ${_nvfp4_a16_missing_variants}\n"
            "Regenerate the nvfp4_a16_blackwell_gemm group with both dtypes and all token tiles."
        )
      endif()

    endforeach()
  endif()

  # The SM110 grouped W4A16 MoE runner links the fixed FP16 FC1/FC2 variant set;
  # a partially regenerated artifact must fail at configure time.
  if("nvfp4_a16_blackwell_moe" IN_LIST _active_groups)
    set(_nvfp4_a16_moe_tiles 8 16 32 64 128)
    set(_nvfp4_a16_moe_found_variants)
    set(_nvfp4_a16_moe_missing_variants)
    foreach(_nvfp4_a16_moe_fusion fc1_relu2 fc2_scatter)
      foreach(_nvfp4_a16_moe_tile ${_nvfp4_a16_moe_tiles})
        set(_nvfp4_a16_moe_variant
            "nvfp4_a16_blackwell_moe_${_nvfp4_a16_moe_fusion}_fp16_tm128_tn${_nvfp4_a16_moe_tile}_tk64"
        )
        list(FIND _variants "${_nvfp4_a16_moe_variant}" _nvfp4_a16_moe_idx)
        if(NOT ${_nvfp4_a16_moe_idx} EQUAL -1)
          list(APPEND _nvfp4_a16_moe_found_variants "${_nvfp4_a16_moe_variant}")
        else()
          list(APPEND _nvfp4_a16_moe_missing_variants
               "${_nvfp4_a16_moe_variant}")
        endif()
      endforeach()
    endforeach()
    list(LENGTH _nvfp4_a16_moe_missing_variants _nvfp4_a16_moe_missing_count)
    if(NOT _nvfp4_a16_moe_missing_count EQUAL 0)
      message(
        FATAL_ERROR
          "CuTe DSL: incomplete SM110 grouped W4A16 MoE artifact set in ${_metadata}.\n"
          "Found: ${_nvfp4_a16_moe_found_variants}\n"
          "Missing: ${_nvfp4_a16_moe_missing_variants}\n"
          "Regenerate the nvfp4_a16_blackwell_moe group with both fusions and all token tiles."
      )
    endif()
  endif()

  # SM120/121 warp-level NVFP4 GEMM variants.
  list(FIND _variants "gemm_blackwell_geforce_nvfp4_fp16_tm64_tn64"
       _gemm_bw_geforce_nvfp4_fp16_tm64_tn64_idx)
  if(NOT ${_gemm_bw_geforce_nvfp4_fp16_tm64_tn64_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt}
        PRIVATE "CUTE_DSL_GEMM_BLACKWELL_GEFORCE_NVFP4_FP16_TM64_TN64_ENABLED")
    endforeach()
    message(
      STATUS "CuTe DSL: gemm_blackwell_geforce_nvfp4_fp16_tm64_tn64 enabled")
  endif()

  list(FIND _variants "gemm_blackwell_geforce_nvfp4_fp16_tm64_tn128"
       _gemm_bw_geforce_nvfp4_fp16_tm64_tn128_idx)
  if(NOT ${_gemm_bw_geforce_nvfp4_fp16_tm64_tn128_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt}
        PRIVATE "CUTE_DSL_GEMM_BLACKWELL_GEFORCE_NVFP4_FP16_TM64_TN128_ENABLED")
    endforeach()
    message(
      STATUS "CuTe DSL: gemm_blackwell_geforce_nvfp4_fp16_tm64_tn128 enabled")
  endif()

  list(FIND _variants "gemm_blackwell_geforce_nvfp4_fp16_tm64_tn128_tk256"
       _gemm_bw_geforce_nvfp4_fp16_tm64_tn128_tk256_idx)
  if(NOT ${_gemm_bw_geforce_nvfp4_fp16_tm64_tn128_tk256_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt}
        PRIVATE
          "CUTE_DSL_GEMM_BLACKWELL_GEFORCE_NVFP4_FP16_TM64_TN128_TK256_ENABLED")
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_blackwell_geforce_nvfp4_fp16_tm64_tn128_tk256 enabled")
  endif()

  list(FIND _variants "gemm_blackwell_geforce_nvfp4_fp16_tm64_tn64_raw_sfa_m1"
       _gemm_bw_geforce_nvfp4_fp16_tm64_tn64_raw_sfa_m1_idx)
  if(NOT ${_gemm_bw_geforce_nvfp4_fp16_tm64_tn64_raw_sfa_m1_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt}
        PRIVATE
          "CUTE_DSL_GEMM_BLACKWELL_GEFORCE_NVFP4_FP16_TM64_TN64_RAW_SFA_M1_ENABLED"
      )
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_blackwell_geforce_nvfp4_fp16_tm64_tn64_raw_sfa_m1 enabled"
    )
  endif()

  list(FIND _variants "gemm_blackwell_geforce_nvfp4_fp16_tm64_tn128_raw_sfa_m1"
       _gemm_bw_geforce_nvfp4_fp16_tm64_tn128_raw_sfa_m1_idx)
  if(NOT ${_gemm_bw_geforce_nvfp4_fp16_tm64_tn128_raw_sfa_m1_idx} EQUAL -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt}
        PRIVATE
          "CUTE_DSL_GEMM_BLACKWELL_GEFORCE_NVFP4_FP16_TM64_TN128_RAW_SFA_M1_ENABLED"
      )
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_blackwell_geforce_nvfp4_fp16_tm64_tn128_raw_sfa_m1 enabled"
    )
  endif()

  list(FIND _variants
       "gemm_blackwell_geforce_nvfp4_fp16_tm64_tn128_tk256_raw_sfa_m1"
       _gemm_bw_geforce_nvfp4_fp16_tm64_tn128_tk256_raw_sfa_m1_idx)
  if(NOT ${_gemm_bw_geforce_nvfp4_fp16_tm64_tn128_tk256_raw_sfa_m1_idx} EQUAL
     -1)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(
        ${_tgt}
        PRIVATE
          "CUTE_DSL_GEMM_BLACKWELL_GEFORCE_NVFP4_FP16_TM64_TN128_TK256_RAW_SFA_M1_ENABLED"
      )
    endforeach()
    message(
      STATUS
        "CuTe DSL: gemm_blackwell_geforce_nvfp4_fp16_tm64_tn128_tk256_raw_sfa_m1 enabled"
    )
  endif()

  # Umbrella CUTE_DSL_GEMM_ENABLED — set if ANY gemm variant was found. Source
  # files guard the entire GEMM path with this define.
  set(_any_gemm FALSE)
  foreach(
    _gv
    _gemm_ampere_decode_idx
    _gemm_ampere_small_prefill_idx
    _gemm_ampere_medium_prefill_idx
    _gemm_ampere_large_prefill_idx
    _gemm_ampere_splitk4_idx
    _gemm_ampere_splitk2_idx
    _gemm_ampere_medium_bias_silu_idx
    _gemm_ampere_medium_bias_idx
    _gemm_blackwell_idx
    _gemm_blackwell_bias_silu_idx
    _gemm_blackwell_bias_idx
    _gemm_bw_nvfp4_fp16_tn64_idx
    _gemm_bw_nvfp4_fp16_tn128_idx
    _gemm_bw_nvfp4_fp8_tn64_idx
    _gemm_bw_nvfp4_fp8_tn128_idx
    _gemm_bw_nvfp4_ws_fp16_tn64_idx
    _gemm_bw_nvfp4_ws_fp16_tn128_idx
    _gemm_bw_nvfp4_ws_fp16_tn256_idx
    _gemm_bw_nvfp4_ws_fp8_tn64_idx
    _gemm_bw_nvfp4_ws_fp8_tn128_idx
    _gemm_bw_geforce_nvfp4_fp16_tm64_tn64_idx
    _gemm_bw_geforce_nvfp4_fp16_tm64_tn128_idx
    _gemm_bw_geforce_nvfp4_fp16_tm64_tn128_tk256_idx
    _gemm_bw_geforce_nvfp4_fp16_tm64_tn64_raw_sfa_m1_idx
    _gemm_bw_geforce_nvfp4_fp16_tm64_tn128_raw_sfa_m1_idx
    _gemm_bw_geforce_nvfp4_fp16_tm64_tn128_tk256_raw_sfa_m1_idx
    _gemm_bw_geforce_idx
    _gemm_bw_geforce_small_idx
    _gemm_bw_geforce_bias_silu_idx
    _gemm_bw_geforce_bias_idx)
    if(DEFINED ${_gv} AND NOT ${${_gv}} EQUAL -1)
      set(_any_gemm TRUE)
    endif()
  endforeach()
  if(_any_gemm)
    foreach(_tgt ${ARG_TARGETS} ${ARG_LINK_TARGETS})
      target_compile_definitions(${_tgt} PRIVATE "CUTE_DSL_GEMM_ENABLED")
    endforeach()
    message(STATUS "CuTe DSL: CUTE_DSL_GEMM_ENABLED set (GEMM variants found)")
  endif()

  # Link the static archive + shim + driver lib into LINK_TARGETS.
  #
  # For STATIC libraries, use PUBLIC so executables that link edgellmCore /
  # edgellmKernels also inherit the CuTe DSL archive. Otherwise unresolved AOT
  # wrapper symbols only show up at the final executable link step.
  set(_link_libs)
  string(
    JSON
    _dispatch_source_name
    ERROR_VARIABLE
    _dispatch_source_err
    GET
    "${_meta_json}"
    "dispatch_source")
  if(NOT _dispatch_source_err AND NOT _dispatch_source_name STREQUAL "")
    set(_dispatch_source "${_artifact_dir}/${_dispatch_source_name}")
    if(NOT EXISTS "${_dispatch_source}")
      message(
        FATAL_ERROR "CuTe DSL dispatch source not found: ${_dispatch_source}")
    endif()
    if(NOT TARGET trt_edgellm_cutedsl_dispatch)
      add_library(trt_edgellm_cutedsl_dispatch STATIC "${_dispatch_source}")
      set_target_properties(trt_edgellm_cutedsl_dispatch
                            PROPERTIES POSITION_INDEPENDENT_CODE ON)
      target_include_directories(trt_edgellm_cutedsl_dispatch
                                 PRIVATE ${CUDA_INCLUDE_DIR})
    endif()
    list(APPEND _link_libs trt_edgellm_cutedsl_dispatch)
  endif()
  list(APPEND _link_libs edgellmCuteDsl)
  # The libcudart shim only exists for CUDA 12.0–12.6; outside that range the
  # target is an empty INTERFACE library.
  set(_cudart_shim_lib)
  if(NOT MSVC
     AND _cute_dsl_cuda_ver VERSION_GREATER_EQUAL 12.0
     AND _cute_dsl_cuda_ver VERSION_LESS 12.8)
    set(_cudart_shim_lib trt_edgellm_cutedsl_cudart_shim)
  endif()
  foreach(_tgt ${ARG_LINK_TARGETS})
    get_target_property(_tgt_type ${_tgt} TYPE)
    if(_tgt_type STREQUAL "STATIC_LIBRARY")
      target_link_libraries(${_tgt} PUBLIC ${_link_libs} ${_cudart_shim_lib})
    else()
      target_link_libraries(${_tgt} PRIVATE ${_link_libs} ${_cudart_shim_lib})
    endif()
    if(CUDA_DRIVER_LINK_LIB AND NOT CUDA_DRIVER_LINK_LIB MATCHES "-NOTFOUND$")
      target_link_libraries(${_tgt} PRIVATE "${CUDA_DRIVER_LINK_LIB}")
      if(CUDA_DRIVER_LINK_LIB STREQUAL "cuda" AND COMMAND
                                                  add_cross_build_link_options)
        add_cross_build_link_options(${_tgt})
      endif()
    endif()
    # CUDA 12.0–12.6: wrap _cudaLaunchKernelEx (cudaKernel_t → CUfunction, e.g.
    # JetPack 6). cudaLaunchKernelEx is 11.8+, so there is nothing to wrap at
    # 11.4.
    if(NOT MSVC
       AND _cute_dsl_cuda_ver VERSION_GREATER_EQUAL 12.0
       AND _cute_dsl_cuda_ver VERSION_LESS 12.8)
      target_link_options(${_tgt} PRIVATE "-Wl,--wrap=_cudaLaunchKernelEx")
    endif()
  endforeach()

  message(
    STATUS
      "CuTe DSL: arch=${_arch}  artifact_tag=${_artifact_tag}  groups=[${_active_groups}]  lib=${_static_lib}"
  )
endfunction()
