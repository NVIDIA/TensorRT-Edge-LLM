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

#include "backends/template/templateBackend.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace trt_edgellm
{
namespace backends
{
namespace template_backend
{
namespace
{

//! One loaded model. The runtime calls prepare() and then execute() once per step, on the same stream.
class TemplateExecutor final : public rt::EngineExecutor
{
public:
    TemplateExecutor(std::filesystem::path const& engineDir, rt::TensorRegistry registry)
        : mRegistry{std::move(registry)}
    {
        // TODO: load the platform's model from engineDir. Throw std::runtime_error naming the file or setting that
        // is missing or unsupported; startup stops with that message.
        throw std::runtime_error("template: loading is not implemented (engine directory " + engineDir.string() + ")");
    }

    bool prepare(
        int32_t profileIndex, rt::InferenceDims const& dims, rt::TensorMap const& map, cudaStream_t stream) override
    {
        // TODO: what the step does is static_cast<rt::ExecutionPhase>(dims.executionPhaseLen). For each spec in
        // mRegistry.allExpandedSpecs(), map.get(spec.name) holds its memory and mRegistry.resolveShape(spec.shape,
        // dims) its shape this step. Record the platform call for execute(); launch nothing and read no device data.
        (void) profileIndex;
        (void) dims;
        (void) map;
        (void) stream;
        return false;
    }

    bool execute(cudaStream_t stream) override
    {
        // TODO: launch the prepared call on stream, and nothing else.
        (void) stream;
        return false;
    }

    //! Every step runs eagerly through execute().
    bool captureGraph(cudaStream_t /*stream*/) override
    {
        return false;
    }

    int64_t getRequiredContextMemorySize() const override
    {
        return 0;
    }

    bool setContextMemory(rt::Tensor& /*sharedMem*/) override
    {
        return true;
    }

    //! The model's bindings are the registry's: the tensors the runtime binds every step.
    int32_t getNumIOTensors() const override
    {
        return static_cast<int32_t>(mRegistry.allExpandedSpecs().size());
    }

    char const* getIOTensorName(int32_t index) const override
    {
        return mRegistry.allExpandedSpecs().at(static_cast<size_t>(index)).name.c_str();
    }

    bool hasIOTensor(char const* name) const override
    {
        return mRegistry.contains(name);
    }

    bool isInputTensor(char const* name) const override
    {
        rt::TensorSpec const* const spec = find(name);
        return spec != nullptr && spec->io == rt::TensorIO::kInput;
    }

    trt_edgellm::DataType getBindingDataType(char const* name) const override
    {
        rt::TensorSpec const* const spec = find(name);
        if (spec == nullptr)
        {
            throw std::runtime_error(std::string("template: no binding named ") + name);
        }
        return spec->dtype;
    }

private:
    rt::TensorSpec const* find(char const* name) const
    {
        for (rt::TensorSpec const& spec : mRegistry.allExpandedSpecs())
        {
            if (spec.name == name)
            {
                return &spec;
            }
        }
        return nullptr;
    }

    rt::TensorRegistry mRegistry;
};

} // namespace

std::unique_ptr<rt::EngineExecutor> create(
    std::filesystem::path const& engineDir, rt::TensorRegistry registry, BackendOptions /*options*/)
{
    return std::make_unique<TemplateExecutor>(engineDir, std::move(registry));
}

} // namespace template_backend
} // namespace backends
} // namespace trt_edgellm
