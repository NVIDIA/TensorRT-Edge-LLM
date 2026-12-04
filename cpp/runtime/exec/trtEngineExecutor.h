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

#include "runtime/exec/engineExecutor.h"

#include <filesystem>
#include <memory>
#include <string_view>

namespace nvinfer1
{
class ICudaEngine;
class IExecutionContext;
} // namespace nvinfer1

namespace trt_edgellm
{
namespace rt
{

class ExternalWeightManager;

//! The executor of a serialized TensorRT engine: the tensorrt entry of the backend table. Declared without TensorRT
//! types.
std::unique_ptr<EngineExecutor> createTrtEngineExecutor(std::filesystem::path const& enginePath,
    TensorRegistry registry, std::shared_ptr<RtxRuntimeCache> runtimeCache, EngineRefitOptions refit);

//! validateAgainstModel() over a TensorRT engine, its optimization profiles included.
void validateAgainstEngine(LLMEngineConfig const& config, nvinfer1::ICudaEngine const& engine, char const* engineLabel);

//! ExternalWeightManager::bindToModel() for a runner that drives a TensorRT engine directly: validates each weight
//! against @p engine and points the matching input of @p context at it.
void bindExternalWeights(ExternalWeightManager& weights, nvinfer1::ICudaEngine const& engine,
    nvinfer1::IExecutionContext& context, std::string_view engineLabel);

//! The TensorRT engine behind @p executor.
//! @throws std::runtime_error when @p executor does not run a TensorRT engine
nvinfer1::ICudaEngine const& tensorrtEngineOf(EngineExecutor const& executor);

} // namespace rt
} // namespace trt_edgellm
