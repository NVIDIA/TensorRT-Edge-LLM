# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

add_subdirectory(edgellm_cuda_check)
set_target_properties(edgellm_cuda_check PROPERTIES LIBRARY_OUTPUT_DIRECTORY
                                                    "${CMAKE_BINARY_DIR}/lib")

add_executable(
  safetyCudaUnitTest cudaInitializationTest.cpp
                     ${CMAKE_SOURCE_DIR}/unittests/support/deviceLinkStub.cu)
add_dependencies(safetyCudaUnitTest edgellm_cuda_check)
target_compile_features(safetyCudaUnitTest PRIVATE cxx_std_17)
target_include_directories(
  safetyCudaUnitTest
  PRIVATE ${COMMON_INCLUDE_DIRS} ${CMAKE_SOURCE_DIR}/cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/edgellm_cuda_check/include)
target_link_libraries(
  safetyCudaUnitTest PRIVATE gtest gtest_main edgellmCore ${CUDART_LIB}
                             ${CUDA_DRIVER_LIB})
# The checker is preloaded by the runner, never linked into this executable.
set_target_properties(
  safetyCudaUnitTest
  PROPERTIES CUDA_RUNTIME_LIBRARY Shared
             CUDA_RESOLVE_DEVICE_SYMBOLS ON
             RUNTIME_OUTPUT_DIRECTORY
             "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_BINDIR}/unitTests")
add_cross_build_link_options(safetyCudaUnitTest)

add_test(NAME cudaStub.resultValidation
         COMMAND ${Python3_EXECUTABLE}
                 ${CMAKE_CURRENT_SOURCE_DIR}/test_result_validation.py)
set_tests_properties(cudaStub.resultValidation PROPERTIES LABELS "cuda-stub"
                                                          TIMEOUT 30)

# CTest delegates to the same pytest entry and YAML list used by other UTs.
execute_process(
  COMMAND ${Python3_EXECUTABLE} -c "import pytest, yaml"
  RESULT_VARIABLE CUDA_STUB_PYTEST_IMPORT_RESULT
  ERROR_QUIET)
if(NOT CUDA_STUB_PYTEST_IMPORT_RESULT EQUAL 0)
  message(
    FATAL_ERROR
      "CUDA stub tests use the existing pytest framework. Select Python3_EXECUTABLE with pytest and PyYAML installed."
  )
endif()
add_test(
  NAME cudaStub.unitTests
  COMMAND
    ${CMAKE_COMMAND} -E env "LLM_SDK_DIR=${CMAKE_SOURCE_DIR}"
    "BUILD_DIR=${CMAKE_BINARY_DIR}"
    "TEST_LOG_DIR=${CMAKE_BINARY_DIR}/cuda-stub-reports"
    "ONNX_DIR=${CMAKE_BINARY_DIR}/cuda-stub-test-env/onnx" "PYTEST_ADDOPTS="
    ${Python3_EXECUTABLE} -m pytest
    ${CMAKE_SOURCE_DIR}/tests/defs/test_common.py::test_cuda_stub_unit_tests
    --priority=${CMAKE_SOURCE_DIR}/tests/test_lists/cuda_stub.yml
    --execution-mode=local)
set_tests_properties(
  cudaStub.unitTests
  PROPERTIES LABELS
             "cuda-stub;safety-cuda-component"
             TIMEOUT
             300
             RESOURCE_LOCK
             edgellm_cuda_gpu
             WORKING_DIRECTORY
             ${CMAKE_SOURCE_DIR})
