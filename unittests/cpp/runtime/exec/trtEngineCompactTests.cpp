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

#include "common/bindingNames.h"
#include "common/checkMacros.h"
#include "common/cudaUtils.h"
#include "common/executionPhase.h"
#include "common/pagedKvTypes.h"
#include "common/trtInterop.h"
#include "runtime/config/compactCapability.h"
#include "runtime/config/llmEngineConfig.h"
#include "runtime/exec/engineExecutor.h"
#include "runtime/exec/tensorRegistry.h"
#include "scratchDir.h"

#include <NvInfer.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <fstream>

using namespace trt_edgellm;
using namespace trt_edgellm::rt;
using ::testing::HasSubstr;

namespace
{

constexpr int32_t kPhase3 = static_cast<int32_t>(ExecutionPhase::kAutoregressiveDecode);
constexpr int32_t kPhase8 = static_cast<int32_t>(ExecutionPhase::kMixedPrefillDecode);

class TrtEngineCompactTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
#if IS_TRT_RTX
        GTEST_SKIP() << "TensorRT-RTX engines never run compact steps";
#endif
        mDir = makeScratchDir("trtEngineCompactTests");
        std::string const gap = compactExecutionGap(makeConfig(/*headDim=*/128), getSMVersion());
        if (!gap.empty())
        {
            GTEST_SKIP() << gap;
        }
    }

    void TearDown() override
    {
        if (!mDir.empty())
        {
            std::filesystem::remove_all(mDir);
        }
    }

    //! An engine whose only input is the execution-phase marker, with a prefill profile admitting phases up to 8 and a
    //! decode profile admitting phases up to @p decodeMaxPhase.
    std::filesystem::path buildEngine(int32_t decodeMaxPhase, char const* file)
    {
        auto builder = std::unique_ptr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(TrtLogger::instance()));
        ELLM_CHECK(builder != nullptr, "Test builder creation failed");
        auto network = std::unique_ptr<nvinfer1::INetworkDefinition>(builder->createNetworkV2(
            1U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kSTRONGLY_TYPED)));
        auto config = std::unique_ptr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
        ELLM_CHECK(network != nullptr && config != nullptr, "Test network creation failed");
        auto* marker = network->addInput(
            binding_names::kExecutionPhaseMarker, nvinfer1::DataType::kINT32, nvinfer1::Dims{1, {-1}});
        ELLM_CHECK(marker != nullptr, "Test input creation failed");
        // An input that reaches no output is pruned from the engine.
        auto* identity = network->addIdentity(*marker);
        ELLM_CHECK(identity != nullptr, "Test identity creation failed");
        identity->getOutput(0)->setName("output");
        network->markOutput(*identity->getOutput(0));
        for (int32_t const maxPhase : {kPhase8, decodeMaxPhase})
        {
            auto* profile = builder->createOptimizationProfile();
            ELLM_CHECK(profile->setDimensions(binding_names::kExecutionPhaseMarker, nvinfer1::OptProfileSelector::kMIN,
                           nvinfer1::Dims{1, {1}})
                    && profile->setDimensions(binding_names::kExecutionPhaseMarker, nvinfer1::OptProfileSelector::kOPT,
                        nvinfer1::Dims{1, {maxPhase}})
                    && profile->setDimensions(binding_names::kExecutionPhaseMarker, nvinfer1::OptProfileSelector::kMAX,
                        nvinfer1::Dims{1, {maxPhase}}),
                "Test profile creation failed");
            config->addOptimizationProfile(profile);
        }
        config->setBuilderOptimizationLevel(0);

        auto plan = std::unique_ptr<nvinfer1::IHostMemory>(builder->buildSerializedNetwork(*network, *config));
        ELLM_CHECK(plan != nullptr, "Test engine build failed");
        auto const path = mDir / file;
        std::ofstream out(path, std::ios::binary);
        out.write(static_cast<char const*>(plan->data()), plan->size());
        return path;
    }

    //! One attention layer of 4 query and 2 KV heads, built for compact execution.
    static LLMEngineConfig makeConfig(int32_t headDim)
    {
        LLMEngineConfig config{};
        config.numAttentionHeads = 4;
        config.numAttentionLayers = 1;
        config.kvLayerConfigs = {KVLayerConfig{2, headDim, 2 * kTOKENS_PER_PAGE}};
        config.maxKVCacheCapacity = 2 * kTOKENS_PER_PAGE;
        config.kvCacheDtype = trt_edgellm::DataType::kHALF;
        config.compactExecution = true;
        return config;
    }

    std::filesystem::path mDir;
};

// Kernel support and the compact workspace are properties of the TensorRT engine and its plugins, so the TensorRT
// backend answers whether it runs compact steps, and says why not.
//
// Given a TensorRT engine whose profiles admit phase 8 and one whose decode profile stops at phase 3, and configs that
//       are compact-ready, lack builder_config.compact_execution, or have a layer with no compact kernel on this GPU
//       (head dim 80)
// When each executor is asked whether it runs compact steps
// Then only the admitting engine with the compact-ready config says yes; each other case names its own cause: the
//      decode profile, "not built for compact execution", "no compact-execution kernels on SM..."
TEST_F(TrtEngineCompactTest, RunsCompactStepsOnlyWhenProfilesKernelsAndBuildAllowThem)
{
    auto const admitting = EngineExecutor::createWithRegistry(buildEngine(kPhase8, "admitting.engine"), {});
    auto const decodeUpTo3 = EngineExecutor::createWithRegistry(buildEngine(kPhase3, "decode3.engine"), {});
    LLMEngineConfig const ready = makeConfig(128);
    LLMEngineConfig notBuilt = ready;
    notBuilt.compactExecution = false;
    LLMEngineConfig const noKernel = makeConfig(80);

    EXPECT_EQ(admitting->compactStepBlocker(ready), "");
    EXPECT_THAT(
        decodeUpTo3->compactStepBlocker(ready), HasSubstr("the engine's decode profile does not admit compact"));
    EXPECT_THAT(admitting->compactStepBlocker(notBuilt), HasSubstr("not built for compact execution"));
    EXPECT_THAT(admitting->compactStepBlocker(noKernel),
        HasSubstr("no compact-execution kernels on SM" + std::to_string(getSMVersion())));
}

} // namespace
