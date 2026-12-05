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

#include "backends/builtinBackends.h"

#include "common/checkMacros.h"
#include "runtime/exec/trtEngineExecutor.h"

#include <map>
#include <mutex>
#include <utility>

#if EDGELLM_BACKEND_TEMPLATE
#include "backends/template/templateBackend.h"
#endif

namespace trt_edgellm
{
namespace backends
{
namespace
{

std::mutex& backendTableMutex()
{
    static std::mutex mutex;
    return mutex;
}

std::unique_ptr<rt::EngineExecutor> createTensorrt(
    std::filesystem::path const& /*engineDir*/, rt::TensorRegistry registry, BackendOptions options)
{
    return rt::createTrtEngineExecutor(
        options.enginePath, std::move(registry), std::move(options.runtimeCache), std::move(options.refit));
}

std::map<std::string, Backend>& backendTable()
{
    static std::map<std::string, Backend> table{
        {kTensorrtBackendName, {&createTensorrt, /*takesRefitWeights=*/true}},
#if EDGELLM_BACKEND_TEMPLATE
        {template_backend::kName, {&template_backend::create}},
#endif
    };
    return table;
}

} // namespace

std::optional<Backend> findBackend(std::string const& name)
{
    std::lock_guard<std::mutex> const lock(backendTableMutex());
    auto const found = backendTable().find(name);
    return found == backendTable().end() ? std::nullopt : std::optional<Backend>{found->second};
}

void registerBackend(std::string const& name, Backend backend)
{
    std::lock_guard<std::mutex> const lock(backendTableMutex());
    ELLM_CHECK(backendTable().emplace(name, std::move(backend)).second, "backend '" + name + "' is already registered");
}

} // namespace backends
} // namespace trt_edgellm
