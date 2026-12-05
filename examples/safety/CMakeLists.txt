# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

add_executable(llm_inference_safe llm_inference_safe.cpp)
add_custom_target(
  safetyBenchSourceRevision
  COMMAND
    ${CMAKE_COMMAND} "-DSOURCE_DIR=${CMAKE_SOURCE_DIR}"
    "-DOUTPUT_HEADER=${CMAKE_CURRENT_BINARY_DIR}/benchSourceRevision.h" -P
    ${CMAKE_SOURCE_DIR}/examples/cpp/benchSourceRevision.cmake
  BYPRODUCTS ${CMAKE_CURRENT_BINARY_DIR}/benchSourceRevision.h
  SOURCES ${CMAKE_SOURCE_DIR}/examples/cpp/benchSourceRevision.cmake
  VERBATIM)
add_dependencies(llm_inference_safe safetyBenchSourceRevision)
target_include_directories(
  llm_inference_safe PRIVATE "${CMAKE_SOURCE_DIR}/cpp"
                             ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(
  llm_inference_safe SYSTEM PRIVATE ${CUDA_INCLUDE_DIR}
                                    "${CMAKE_SOURCE_DIR}/3rdParty/stb")
target_link_libraries(
  llm_inference_safe PRIVATE edgellmSafetyRuntime TensorRT::TensorRTSafe
                             ${CUDART_LIB} ${EDGELLM_SAFETY_CUDA_DRIVER})
if(IS_QNX_SAFE)
  target_include_directories(llm_inference_safe
                             PRIVATE "${QNX_SAFE_PDK_ROOT}/include")
  target_link_libraries(llm_inference_safe PRIVATE nvdvms_client)
endif()
set_target_properties(llm_inference_safe PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                    "${CMAKE_BINARY_DIR}/bin")
add_cross_build_link_options(llm_inference_safe)
edgellm_apply_qnx_warning_suppressions(llm_inference_safe)
