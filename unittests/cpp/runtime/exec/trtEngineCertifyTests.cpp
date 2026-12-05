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
#include "common/logger.h"
#include "common/pagedKvTypes.h"
#include "common/trtInterop.h"
#include "runtime/config/llmEngineConfig.h"
#include "runtime/exec/engineExecutor.h"
#include "runtime/exec/tensorRegistry.h"
#include "scratchDir.h"

#include <NvInfer.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <fstream>
#include <initializer_list>

using namespace trt_edgellm;
using namespace trt_edgellm::rt;
using ::testing::AllOf;
using ::testing::HasSubstr;
using ::testing::Not;

namespace
{

constexpr int32_t kEngineMaxBatch = 4;
constexpr int32_t kNumKVHeads = 2;
constexpr int32_t kHeadDim = 8;
constexpr int32_t kKVPoolPages = 4;
constexpr int32_t kMaxKVCacheCapacity = 2 * kTOKENS_PER_PAGE;

class TrtEngineCertifyTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        mDir = makeScratchDir("trtEngineCertifyTests");
    }

    void TearDown() override
    {
        std::filesystem::remove_all(mDir);
    }

    //! An engine with the one-attention-layer bindings the startup checks read up to the page table, which is built for
    //! batches 1 to kEngineMaxBatch.
    std::filesystem::path buildEngine()
    {
        auto builder = std::unique_ptr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(TrtLogger::instance()));
        ELLM_CHECK(builder != nullptr, "Test builder creation failed");
        auto network = std::unique_ptr<nvinfer1::INetworkDefinition>(builder->createNetworkV2(
            1U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kSTRONGLY_TYPED)));
        auto config = std::unique_ptr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
        ELLM_CHECK(network != nullptr && config != nullptr, "Test network creation failed");

        int32_t const maxPages = computeMaxPagesPerSeq(kMaxKVCacheCapacity);
        std::string const kvName = binding_names::formatKVCacheName(0, /*isPast=*/true);
        auto* carrier = network->addInput(
            binding_names::kContextSequenceCountCarrier, nvinfer1::DataType::kINT32, nvinfer1::Dims{1, {1}});
        auto* kv = network->addInput(kvName.c_str(), nvinfer1::DataType::kHALF,
            nvinfer1::Dims{5, {2, kKVPoolPages, kTOKENS_PER_PAGE, kNumKVHeads, kHeadDim}});
        auto* pageTable = network->addInput(
            binding_names::kKVPageTable, nvinfer1::DataType::kINT32, nvinfer1::Dims{3, {-1, 2, maxPages}});
        ELLM_CHECK(carrier != nullptr && kv != nullptr && pageTable != nullptr, "Test input creation failed");
        // An input that reaches no output is pruned from the engine, so each one is passed through.
        int32_t outputIndex = 0;
        for (nvinfer1::ITensor* input : std::initializer_list<nvinfer1::ITensor*>{carrier, kv, pageTable})
        {
            auto* identity = network->addIdentity(*input);
            ELLM_CHECK(identity != nullptr, "Test identity creation failed");
            identity->getOutput(0)->setName(("output_" + std::to_string(outputIndex++)).c_str());
            network->markOutput(*identity->getOutput(0));
        }

        auto* profile = builder->createOptimizationProfile();
        ELLM_CHECK(profile->setDimensions(binding_names::kKVPageTable, nvinfer1::OptProfileSelector::kMIN,
                       nvinfer1::Dims{3, {1, 2, maxPages}})
                && profile->setDimensions(binding_names::kKVPageTable, nvinfer1::OptProfileSelector::kOPT,
                    nvinfer1::Dims{3, {kEngineMaxBatch, 2, maxPages}})
                && profile->setDimensions(binding_names::kKVPageTable, nvinfer1::OptProfileSelector::kMAX,
                    nvinfer1::Dims{3, {kEngineMaxBatch, 2, maxPages}}),
            "Test profile creation failed");
        config->addOptimizationProfile(profile);
        config->setBuilderOptimizationLevel(0);

        auto plan = std::unique_ptr<nvinfer1::IHostMemory>(builder->buildSerializedNetwork(*network, *config));
        ELLM_CHECK(plan != nullptr, "Test engine build failed");
        auto const path = mDir / "llm.engine";
        std::ofstream file(path, std::ios::binary);
        file.write(static_cast<char const*>(plan->data()), plan->size());
        return path;
    }

    static LLMEngineConfig makeConfig(int32_t maxBatch)
    {
        LLMEngineConfig config{};
        config.numAttentionLayers = 1;
        config.kvLayerConfigs = {KVLayerConfig{kNumKVHeads, kHeadDim, kMaxKVCacheCapacity}};
        config.kvCacheDtype = trt_edgellm::DataType::kHALF;
        config.maxKVCacheCapacity = kMaxKVCacheCapacity;
        config.kvPoolPages = kKVPoolPages;
        config.maxSupportedBatchSize = maxBatch;
        return config;
    }

    //! The message certify() throws, or an empty string when it accepts.
    static std::string certifyError(EngineExecutor const& executor, LLMEngineConfig const& config)
    {
        try
        {
            executor.certify(config, "base");
        }
        catch (std::exception const& error)
        {
            return error.what();
        }
        return {};
    }

    std::filesystem::path mDir;
};

TEST_F(TrtEngineCertifyTest, RejectsConfigWhoseBatchDisagreesWithPageTableProfile)
{
    // Given a TensorRT engine whose page-table binding was built for max batch 4, and an engine config that says max
    // batch 2
    // When the engine's executor is certified against that config
    // Then startup fails with a page-table profile mismatch that names the binding
    auto const executor = EngineExecutor::createWithRegistry(buildEngine(), TensorRegistry{});

    EXPECT_THAT(certifyError(*executor, makeConfig(/*maxBatch=*/2)),
        AllOf(HasSubstr("Page-table profile mismatch"), HasSubstr(binding_names::kKVPageTable)));
    EXPECT_THAT(certifyError(*executor, makeConfig(kEngineMaxBatch)), Not(HasSubstr("Page-table profile mismatch")));
}

} // namespace
