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

#include "backends/builtinBackends.h"
#include "runtime/exec/engineExecutor.h"

#include <filesystem>
#include <memory>

namespace trt_edgellm
{
namespace backends
{
namespace template_backend
{

inline constexpr char kName[] = "template";

//! The starting point for a new backend: copy this directory, rename, and follow skills/edge-llm-new-backend.
//! As shipped, it is found by name and throws that nothing is implemented.
std::unique_ptr<rt::EngineExecutor> create(
    std::filesystem::path const& engineDir, rt::TensorRegistry registry, BackendOptions options);

} // namespace template_backend
} // namespace backends
} // namespace trt_edgellm
