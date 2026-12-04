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

#include "common/checkMacros.h"
#include "common/trtInterop.h"
#include "runtime/exec/trtEngineExecutor.h"
#include "runtime/state/externalWeightManager.h"
#include "scratchDir.h"

#include <NvInfer.h>
#include <cuda_fp16.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <fstream>

using namespace trt_edgellm;
using namespace trt_edgellm::rt;
using Json = nlohmann::json;
using ::testing::AllOf;
using ::testing::HasSubstr;

namespace
{

constexpr char kWeightName[] = "linear.weight";

class TrtExternalWeightBindingTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        CUDA_CHECK(cudaStreamCreateWithFlags(&mStream, cudaStreamNonBlocking));
        mDir = makeScratchDir("trtExternalWeightBindingTests");
        buildEngine();
    }

    void TearDown() override
    {
        mContext.reset();
        mEngine.reset();
        mRuntime.reset();
        CUDA_CHECK(cudaStreamDestroy(mStream));
        std::filesystem::remove_all(mDir);
    }

    //! An engine whose only input is a static FP16 [2, 2] weight.
    void buildEngine()
    {
        auto builder = std::unique_ptr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(TrtLogger::instance()));
        ELLM_CHECK(builder != nullptr, "Test builder creation failed");
        auto network = std::unique_ptr<nvinfer1::INetworkDefinition>(builder->createNetworkV2(
            1U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kSTRONGLY_TYPED)));
        auto config = std::unique_ptr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
        ELLM_CHECK(network != nullptr && config != nullptr, "Test network creation failed");
        auto* weight = network->addInput(kWeightName, nvinfer1::DataType::kHALF, nvinfer1::Dims{2, {2, 2}});
        ELLM_CHECK(weight != nullptr, "Test input creation failed");
        // An input that reaches no output is pruned from the engine.
        auto* identity = network->addIdentity(*weight);
        ELLM_CHECK(identity != nullptr, "Test identity creation failed");
        identity->getOutput(0)->setName("output");
        network->markOutput(*identity->getOutput(0));
        config->setBuilderOptimizationLevel(0);

        auto plan = std::unique_ptr<nvinfer1::IHostMemory>(builder->buildSerializedNetwork(*network, *config));
        ELLM_CHECK(plan != nullptr, "Test engine build failed");
        mRuntime.reset(nvinfer1::createInferRuntime(TrtLogger::instance()));
        mEngine.reset(mRuntime->deserializeCudaEngine(plan->data(), plan->size()));
        ELLM_CHECK(mEngine != nullptr, "Test engine deserialization failed");
        mContext.reset(mEngine->createExecutionContext());
        ELLM_CHECK(mContext != nullptr, "Test context creation failed");
    }

    //! Load a sidecar holding one FP16 weight of @p rows x @p cols through the production loader.
    void load(ExternalWeightManager& manager, int64_t rows, int64_t cols)
    {
        std::vector<__half> payload;
        for (int64_t i = 0; i < rows * cols; ++i)
        {
            payload.push_back(__float2half(mValues[i % mValues.size()]));
        }
        size_t const bytes = payload.size() * sizeof(payload[0]);
        Json const header{{kWeightName, {{"dtype", "F16"}, {"shape", {rows, cols}}, {"data_offsets", {0, bytes}}}}};
        std::string text = header.dump();
        text.resize((text.size() + 7) / 8 * 8, ' ');
        uint64_t const length = text.size();
        std::string const file = "weights_" + std::to_string(rows) + "x" + std::to_string(cols) + ".safetensors";
        std::ofstream shard(mDir / file, std::ios::binary);
        shard.write(reinterpret_cast<char const*>(&length), sizeof(length));
        shard.write(text.data(), text.size());
        shard.write(reinterpret_cast<char const*>(payload.data()), bytes);
        shard.close();

        std::filesystem::path const configPath = mDir / ("config_" + file + ".json");
        std::ofstream(configPath) << Json{{"external_weight_files", {{{"file", file}}}}}.dump();
        manager.load(mDir, configPath, mStream);
    }

    //! The message bindExternalWeights() throws, or an empty string when it binds.
    std::string bindError(ExternalWeightManager& manager)
    {
        try
        {
            bindExternalWeights(manager, *mEngine, *mContext, "test");
        }
        catch (std::exception const& error)
        {
            return error.what();
        }
        return {};
    }

    cudaStream_t mStream{};
    std::filesystem::path mDir;
    std::unique_ptr<nvinfer1::IRuntime> mRuntime;
    std::unique_ptr<nvinfer1::ICudaEngine> mEngine;
    std::unique_ptr<nvinfer1::IExecutionContext> mContext;
    std::vector<float> const mValues{1.0F, -2.0F, 0.5F, 4.0F};
};

TEST_F(TrtExternalWeightBindingTest, BindsMatchingWeightAndRejectsMismatchedShape)
{
    // Given a TensorRT engine with a static FP16 [2, 2] weight input, and external weights for it of shape [2, 3] and
    // [2, 2]
    // When each is bound to an execution context of the engine
    // Then the mismatched weight fails naming the weight, and the matching one points the context's input at the
    // weight
    ExternalWeightManager mismatched;
    load(mismatched, 2, 3);
    EXPECT_THAT(bindError(mismatched), AllOf(HasSubstr(kWeightName), HasSubstr("has shape")));

    ExternalWeightManager matching;
    load(matching, 2, 2);
    ASSERT_EQ(bindError(matching), "");
    void const* const address = mContext->getTensorAddress(kWeightName);
    ASSERT_NE(address, nullptr);
    std::vector<__half> bound(mValues.size());
    CUDA_CHECK(cudaMemcpy(bound.data(), address, bound.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    std::vector<float> boundValues;
    for (__half value : bound)
    {
        boundValues.push_back(__half2float(value));
    }
    EXPECT_EQ(boundValues, mValues);
}

} // namespace
