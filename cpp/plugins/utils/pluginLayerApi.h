/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "pluginUtils.h"

#include <cstdint>

// Plugin-layer insertion for the checkpoint-direct Python builder. The TensorRT-RTX Python bindings have no
// INetworkDefinition.add_plugin_v3, so the builder passes the native objects behind its Python handles to
// edgellmAddPluginV3. It obtains those native pointers through the pybind11 conduit protocol
// (https://github.com/pybind/pybind11/pull/5296), which these functions describe for this library's C++ ABI.

//! TensorRT interface types accepted by edgellmTensorRTTypeInfo.
inline constexpr int32_t kEDGELLM_TRT_TYPE_NETWORK_DEFINITION = 0;
inline constexpr int32_t kEDGELLM_TRT_TYPE_TENSOR = 1;
inline constexpr int32_t kEDGELLM_TRT_TYPE_PLUGIN_V3 = 2;

//! @brief Return the pybind11 platform ABI identifier of this library's C++ ABI.
//!
//! The builder uses it only for a TensorRT binding whose types do not name their own identifier; TensorRT's Windows
//! bindings, for example, use a custom one.
//!
//! @return The identifier, or nullptr when the compiler is not one the conduit protocol defines.
extern "C" EDGELLM_PLUGIN_EXPORT char const* edgellmPybind11PlatformAbiId() noexcept;

//! @brief Return typeid(std::type_info).name(), the name a conduit type-info capsule must carry.
extern "C" EDGELLM_PLUGIN_EXPORT char const* edgellmTypeInfoCapsuleName() noexcept;

//! @brief Return the std::type_info of one TensorRT interface type.
//! @param kind One of the kEDGELLM_TRT_TYPE_* constants.
//! @return The type_info address, or nullptr for an unknown kind.
extern "C" EDGELLM_PLUGIN_EXPORT void const* edgellmTensorRTTypeInfo(int32_t kind) noexcept;

//! @brief Add an IPluginV3 layer to a network.
//!
//! TensorRT-RTX exposes addPluginV3 only through its private network API, the path its ONNX parser uses; TensorRT
//! uses the public INetworkDefinition::addPluginV3.
//!
//! @param network nvinfer1::INetworkDefinition that receives the layer.
//! @param inputs nbInputs nvinfer1::ITensor pointers.
//! @param nbInputs Number of entries in inputs.
//! @param shapeInputs nbShapeInputs nvinfer1::ITensor pointers; may be nullptr when nbShapeInputs is 0.
//! @param nbShapeInputs Number of entries in shapeInputs.
//! @param plugin nvinfer1::IPluginV3 to insert. The caller keeps it alive until the network is built.
//! @return The new nvinfer1::IPluginV3Layer, or nullptr on failure; the TensorRT logger reports the reason.
extern "C" EDGELLM_PLUGIN_EXPORT void* edgellmAddPluginV3(void* network, void* const* inputs, int32_t nbInputs,
    void* const* shapeInputs, int32_t nbShapeInputs, void* plugin) noexcept;
