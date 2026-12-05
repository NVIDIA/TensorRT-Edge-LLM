# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(edgellm_cuda_check LANGUAGES CXX)
endif()

find_package(Threads REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_path(
  EDGELLM_CUDA_CHECK_INCLUDE_DIR cuda_runtime_api.h
  HINTS ${CUDA_INCLUDE_DIR} ${CUDA_RUNTIME_API_INCLUDE_DIR}
        ${CUDAToolkit_INCLUDE_DIRS} ${CUDA_DIR}/include $ENV{CUDA_HOME}/include
        /usr/local/cuda/include)
if(NOT EDGELLM_CUDA_CHECK_INCLUDE_DIR)
  message(
    FATAL_ERROR
      "Select the project's CUDA headers using CUDA_DIR or EDGELLM_CUDA_CHECK_INCLUDE_DIR"
  )
endif()

set_property(
  DIRECTORY
  APPEND
  PROPERTY CMAKE_CONFIGURE_DEPENDS
           "${EDGELLM_CUDA_CHECK_INCLUDE_DIR}/driver_types.h"
           "${EDGELLM_CUDA_CHECK_INCLUDE_DIR}/cuda.h"
           "${CMAKE_CURRENT_SOURCE_DIR}/generate_error_names.py")
execute_process(
  COMMAND
    "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/generate_error_names.py"
    "${EDGELLM_CUDA_CHECK_INCLUDE_DIR}"
    "${CMAKE_CURRENT_BINARY_DIR}/error_names.inc" COMMAND_ERROR_IS_FATAL ANY)

add_library(edgellm_cuda_check SHARED src/interposer.cpp)
set_target_properties(
  edgellm_cuda_check
  PROPERTIES OUTPUT_NAME edgellm_cuda_check
             CXX_STANDARD 17
             CXX_STANDARD_REQUIRED ON
             CXX_VISIBILITY_PRESET hidden
             VISIBILITY_INLINES_HIDDEN ON)
target_include_directories(
  edgellm_cuda_check
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE "${EDGELLM_CUDA_CHECK_INCLUDE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(edgellm_cuda_check PRIVATE ${CMAKE_DL_LIBS}
                                                 Threads::Threads)
target_link_options(edgellm_cuda_check PRIVATE "-Wl,--no-undefined")

option(EDGELLM_CUDA_CHECK_BUILD_PROBE
       "Build the standalone GPU library-contract probe" OFF)
if(EDGELLM_CUDA_CHECK_BUILD_PROBE)
  find_library(EDGELLM_CUDA_CHECK_CUDART cudart HINTS ${CUDA_DIR}/lib64
                                                      ${CUDA_DIR}/lib)
  find_library(EDGELLM_CUDA_CHECK_DRIVER cuda HINTS ${CUDA_DIR}/lib64
                                                    ${CUDA_DIR}/lib64/stubs)
  if(NOT EDGELLM_CUDA_CHECK_CUDART OR NOT EDGELLM_CUDA_CHECK_DRIVER)
    message(
      FATAL_ERROR
        "The optional probe requires real CUDA Runtime/Driver link libraries")
  endif()
  add_executable(edgellmCudaCheckProbe probes/injectionProbe.cpp)
  target_compile_features(edgellmCudaCheckProbe PRIVATE cxx_std_17)
  target_include_directories(
    edgellmCudaCheckProbe PRIVATE include "${EDGELLM_CUDA_CHECK_INCLUDE_DIR}")
  target_link_libraries(
    edgellmCudaCheckProbe PRIVATE ${EDGELLM_CUDA_CHECK_CUDART}
                                  ${EDGELLM_CUDA_CHECK_DRIVER} Threads::Threads)
endif()
