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

# Engine-cache fingerprints include builder/plugin bytes. Checkout-specific
# paths and generated CUDA symbols must not invalidate an identical build.
option(EDGELLM_REPRODUCIBLE_BUILD "Normalize build paths and CUDA symbol seeds"
       OFF)

# NVCC requires a distinct seed per source. Relative identities keep seeds
# stable across relocated source trees and generated build directories.
function(edgellm_seed_cuda_sources directory)
  get_property(
    _targets
    DIRECTORY "${directory}"
    PROPERTY BUILDSYSTEM_TARGETS)
  set(_seeded_sources "")
  foreach(_target IN LISTS _targets)
    get_target_property(_type ${_target} TYPE)
    if(_type MATCHES
       "^(EXECUTABLE|STATIC_LIBRARY|SHARED_LIBRARY|MODULE_LIBRARY)$")
      # Device-link debug info names NVCC's generated sources. Keep stable names
      # in a target-private directory so concurrent links cannot overwrite them.
      get_target_property(_binary_dir ${_target} BINARY_DIR)
      set(_link_dir "${_binary_dir}/CMakeFiles/${_target}.dir/cuda-device-link")
      file(MAKE_DIRECTORY "${_link_dir}")
      target_link_options(${_target} PRIVATE "$<DEVICE_LINK:--keep>"
                          "$<DEVICE_LINK:--keep-dir=${_link_dir}>")
    endif()
    get_target_property(_sources ${_target} SOURCES)
    foreach(_source IN LISTS _sources)
      if(NOT _source MATCHES "\\.cu$")
        continue()
      endif()
      get_filename_component(_absolute "${_source}" ABSOLUTE BASE_DIR
                             "${directory}")
      if(_absolute IN_LIST _seeded_sources)
        continue()
      endif()
      list(APPEND _seeded_sources "${_absolute}")
      file(RELATIVE_PATH _generated "${CMAKE_BINARY_DIR}" "${_absolute}")
      if(NOT _generated MATCHES "^\\.\\./")
        set(_identity "build/${_generated}")
      else()
        file(RELATIVE_PATH _identity "${CMAKE_SOURCE_DIR}" "${_absolute}")
      endif()
      string(SHA256 _seed "${_identity}")
      # NVCC can overflow its internal buffer for empty CUDA units with 64-bit
      # seeds. Keep the deterministic source seed within its 32-bit range.
      string(SUBSTRING "${_seed}" 0 8 _seed)
      set_property(
        SOURCE "${_source}"
        DIRECTORY "${directory}"
        APPEND
        PROPERTY COMPILE_OPTIONS
                 "$<$<COMPILE_LANGUAGE:CUDA>:--frandom-seed=0x${_seed}>")
    endforeach()
  endforeach()
  get_property(
    _children
    DIRECTORY "${directory}"
    PROPERTY SUBDIRECTORIES)
  foreach(_child IN LISTS _children)
    edgellm_seed_cuda_sources("${_child}")
  endforeach()
endfunction()

if(EDGELLM_REPRODUCIBLE_BUILD
   AND CMAKE_SYSTEM_NAME STREQUAL "Linux"
   AND CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$")
  # Debug info, __FILE__ strings and in-tree RPATHs all affect binary hashes.
  set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
  if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    # Ccache normalizes host path flags only when they are visible, not nested
    # inside an opaque -Xcompiler argument containing the checkout directory.
    add_compile_options(
      "$<$<COMPILE_LANGUAGE:CUDA>:--forward-unknown-to-host-compiler>")
  endif()
  foreach(_path SOURCE BINARY)
    if(_path STREQUAL "SOURCE")
      set(_replacement ".")
    else()
      set(_replacement "./build")
    endif()
    set(_map "-ffile-prefix-map=${CMAKE_${_path}_DIR}=${_replacement}")
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:${_map}>")
    if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
      add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:${_map}>")
      # NVCC compiles a generated host stub during the separate device link.
      add_link_options("$<DEVICE_LINK:-Xcompiler=${_map}>")
    endif()
  endforeach()
  # Older NVCC versions lack --frandom-seed and retain only path normalization.
  if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND CMAKE_CUDA_COMPILER_VERSION
                                                  VERSION_GREATER_EQUAL 12.9)
    # The launcher handles namespace symbols that prefix maps cannot normalize.
    find_package(
      Python3
      COMPONENTS Interpreter
      REQUIRED)
    set(_edgellm_cuda_launcher
        "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_LIST_DIR}/reproducible_cuda_compile.py"
        --source-root
        "${CMAKE_SOURCE_DIR}"
        --build-root
        "${CMAKE_BINARY_DIR}"
        --compiler
        "${CMAKE_CUDA_COMPILER}"
        --)
    list(APPEND _edgellm_cuda_launcher ${CMAKE_CUDA_COMPILER_LAUNCHER})
    set(CMAKE_CUDA_COMPILER_LAUNCHER "${_edgellm_cuda_launcher}")
    add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--objdir-as-tempdir>")
    # Wait for subdirectories to register targets and generated-source paths.
    cmake_language(DEFER CALL edgellm_seed_cuda_sources "${CMAKE_SOURCE_DIR}")
  endif()
endif()
