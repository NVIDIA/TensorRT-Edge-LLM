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
#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace trt_edgellm
{
namespace backends
{

//! The backend an engine directory without a backend.json selects.
inline constexpr char kTensorrtBackendName[] = "tensorrt";

//! What the runtime passes a backend besides the engine directory and the tensors it binds.
struct BackendOptions
{
    //! The model file of the directory the runtime asks for: llm.engine, spec_base.engine or spec_draft.engine. Only a
    //! TensorRT deployment has this file; another backend may use its name to tell a base model from a draft.
    std::filesystem::path enginePath;
    //! A TensorRT-RTX runtime cache shared across engines, or null.
    std::shared_ptr<rt::RtxRuntimeCache> runtimeCache;
    //! Checkpoint weights for a weightless TensorRT engine. Reaches only a backend that takes refit weights.
    rt::EngineRefitOptions refit;
};

//! Creates the executor of a model in @p engineDir. @p registry names the tensors the runtime binds and how their
//! shapes follow the step's InferenceDims (TensorRegistry::resolveShape).
//! @throws std::runtime_error naming the file or setting when the model cannot be loaded
using BackendFactory = std::function<std::unique_ptr<rt::EngineExecutor>(
    std::filesystem::path const& engineDir, rt::TensorRegistry, BackendOptions)>;

struct Backend
{
    BackendFactory factory;
    bool takesRefitWeights{false};
};

//! The backend named @p name, or nullopt. The backends compiled into this build, TensorRT among them, are found by the
//! name an engine directory's backend.json gives.
std::optional<Backend> findBackend(std::string const& name);

//! Adds a backend that is not compiled in, such as a test double.
//! @throws std::runtime_error when @p name is taken
void registerBackend(std::string const& name, Backend backend);

} // namespace backends
} // namespace trt_edgellm
