# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0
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

# Built-in backends. Each one is an OBJECT library compiled with the same
# TensorRT-free include path as the EngineExecutor interface check, then folded
# into edgellmCore, and found by name through builtinBackends.cpp.

# edgellm_add_backend(<name> <sources>...) defines edgellmBackend_<name>. Link
# the backend's own libraries with edgellm_backend_link_libraries().
function(edgellm_add_backend name)
  set(_target edgellmBackend_${name})
  add_library(${_target} OBJECT ${ARGN})
  set_target_properties(
    ${_target} PROPERTIES INCLUDE_DIRECTORIES
                          "${TRT_HEADER_STUB_DIR};${CMAKE_SOURCE_DIR}/cpp")
  target_include_directories(${_target} SYSTEM
                             PRIVATE ${EDGELLM_BACKEND_SYSTEM_INCLUDE_DIRS})
  set_target_properties(${_target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_sources(edgellmCore PRIVATE $<TARGET_OBJECTS:${_target}>)
  string(TOUPPER ${name} _upper)
  set_property(
    SOURCE ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/builtinBackends.cpp
           TARGET_DIRECTORY edgellmCore
    APPEND
    PROPERTY COMPILE_DEFINITIONS EDGELLM_BACKEND_${_upper}=1)
endfunction()

# Links a backend's external libraries into edgellmCore, the library its objects
# are folded into.
function(edgellm_backend_link_libraries name)
  target_link_libraries(edgellmBackend_${name} PRIVATE ${ARGN})
  # Link-only: the libraries' include directories and definitions stay with the
  # backend, so turning a backend on does not change how the rest of edgellmCore
  # compiles.
  foreach(_lib IN LISTS ARGN)
    target_link_libraries(edgellmCore PRIVATE $<LINK_ONLY:${_lib}>)
  endforeach()
endfunction()

target_sources(edgellmCore
               PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/builtinBackends.cpp)

option(EDGELLM_BACKEND_TEMPLATE
       "Build the template backend, which loads no model" OFF)
if(EDGELLM_BACKEND_TEMPLATE)
  add_subdirectory(template)
endif()
