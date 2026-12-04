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
#include "common/pagedKvTypes.h"
#include "kernels/posEncoding/initializeCosSinCache.h"
#include "runtime/decoding/decoderUtils.h"
#include "runtime/exec/tensorMap.h"
#include "runtime/state/pipelineIO.h"
#include "runtime/state/sharedResources.h"

#include <algorithm>
#include <array>
#include <gtest/gtest.h>
#include <string>
#include <unordered_map>
#include <vector>

using namespace trt_edgellm;
using namespace trt_edgellm::rt;

namespace
{

__global__ void delayMetadataUploads(unsigned long long cycles)
{
    unsigned long long const start = clock64();
    while (clock64() - start < cycles)
    {
    }
}

LLMEngineConfig makeBindingConfig(bool useSwa)
{
    LLMEngineConfig cfg;
    cfg.hiddenSize = 16;
    cfg.outputVocabSize = 32;
    cfg.numAttentionLayers = 3;
    cfg.numDecoderLayers = 3;
    cfg.numKVHeads = 1;
    cfg.headDim = 8;
    cfg.rotaryDim = 8;
    cfg.maxSupportedBatchSize = 2;
    cfg.maxSupportedInputLength = 4;
    cfg.maxKVCacheCapacity = 8192;
    cfg.kvPoolPages
        = static_cast<int32_t>(computeMinimumKvPoolPages(cfg.maxSupportedBatchSize, cfg.maxKVCacheCapacity));
    cfg.numSwaPages = 64;
    cfg.kvCacheDtype = trt_edgellm::DataType::kHALF;
    cfg.ropeConfig.type = RopeType::kNoRope;

    int32_t const window = useSwa ? 129 : 0;
    cfg.kvLayerConfigs = {
        KVLayerConfig{/*numKVHeads=*/1, /*headDim=*/8},
        KVLayerConfig{/*numKVHeads=*/1, /*headDim=*/8, /*kvCacheCapacity=*/window},
        KVLayerConfig{/*numKVHeads=*/1, /*headDim=*/8, /*kvCacheCapacity=*/window},
    };
    cfg.kvSharingDonors = {-1, -1, 1};

    // Mirror the per-layer state table parseEngineConfig derives: three attention layers, each
    // owning (layer 2 sharing) its KV pool. buildTensorMap walks this table, so a hand-built
    // config must populate it to route the same bindings production does.
    for (int32_t absIdx = 0; absIdx < 3; ++absIdx)
    {
        LayerSpec spec;
        spec.absLayerIdx = absIdx;
        spec.kv = cfg.kvLayerConfigs[absIdx];
        spec.kvSharingDonor = cfg.kvSharingDonors[absIdx];
        cfg.layers.push_back(spec);
    }
    return cfg;
}

std::unique_ptr<SharedResources> makeResources(LLMEngineConfig const& cfg)
{
    std::unordered_map<std::string, std::string> const noLoraWeights;
    return SharedResources::createForLLM(cfg, noLoraWeights, nullptr);
}

//! Four stateful layers interleaving attention and GDN recurrence, with the n-gram injection riding
//! one recurrent and one attention layer. Exercises every binding kind buildTensorMap routes, and
//! an aux state that attaches to a non-recurrent layer. `cfg.layers` mirrors what parseEngineConfig
//! derives so the table-driven walk sees what production feeds it.
LLMEngineConfig makeHybridNgramConfig()
{
    LLMEngineConfig cfg;
    cfg.hiddenSize = 16;
    cfg.outputVocabSize = 32;
    cfg.numDecoderLayers = 4;
    cfg.numAttentionLayers = 2;
    cfg.numLinearAttnLayers = 2;
    cfg.numKVHeads = 1;
    cfg.headDim = 8;
    cfg.rotaryDim = 8;
    cfg.maxSupportedBatchSize = 2;
    cfg.maxSupportedInputLength = 4;
    cfg.maxKVCacheCapacity = 8192;
    cfg.kvPoolPages
        = static_cast<int32_t>(computeMinimumKvPoolPages(cfg.maxSupportedBatchSize, cfg.maxKVCacheCapacity));
    cfg.kvCacheDtype = trt_edgellm::DataType::kHALF;
    cfg.ropeConfig.type = RopeType::kNoRope;

    cfg.recurrentStateNumHeads = 2;
    cfg.recurrentStateHeadDim = 4;
    cfg.recurrentStateSize = 4;
    cfg.recurrentStateNumGroups = 0;
    cfg.convDim = 8;
    cfg.convKernel = 4;
    cfg.recurrentStateDtype = trt_edgellm::DataType::kHALF;
    cfg.convStateDtype = trt_edgellm::DataType::kHALF;

    cfg.ngramConvDim = 8;
    cfg.ngramConvKernel = 2;
    cfg.ngramSize = 2;
    cfg.ngramConvStateDtype = trt_edgellm::DataType::kHALF;
    cfg.ngramLayers = {1, 2};

    std::array<bool, 4> const layerIsAttention = {true, false, true, false};
    cfg.kvLayerConfigs = {
        KVLayerConfig{/*numKVHeads=*/1, /*headDim=*/8},
        KVLayerConfig{/*numKVHeads=*/1, /*headDim=*/8},
    };
    cfg.kvSharingDonors = {-1, -1};

    StateKind const mixerKind = StateKind::kGdn;
    int32_t localAttnIdx = 0;
    for (int32_t absIdx = 0; absIdx < 4; ++absIdx)
    {
        LayerSpec spec;
        spec.absLayerIdx = absIdx;
        if (layerIsAttention[absIdx])
        {
            spec.kv = cfg.kvLayerConfigs[localAttnIdx];
            spec.kvSharingDonor = cfg.kvSharingDonors[localAttnIdx];
            ++localAttnIdx;
        }
        else
        {
            spec.states.push_back({mixerKind, absIdx,
                Coords{cfg.recurrentStateNumHeads, cfg.recurrentStateHeadDim, cfg.recurrentStateSize},
                cfg.recurrentStateDtype});
            spec.states.push_back({StateKind::kConv, absIdx, Coords{cfg.convDim, cfg.convKernel}, cfg.convStateDtype});
        }
        cfg.layers.push_back(spec);
    }
    for (int32_t layer : cfg.ngramLayers)
    {
        cfg.layers[layer].states.push_back(
            {StateKind::kNgramConv, layer, Coords{cfg.ngramConvDim, cfg.ngramConvStateLen()}, cfg.ngramConvStateDtype});
    }
    return cfg;
}

//! A ternary stack interleaving recurrent, a standalone MoE, recurrent, then attention -- the
//! Nemotron-H shape where a bare MoE layer keeps its absolute slot but carries no KV and no state.
//! `cfg.layers` mirrors what parseEngineConfig derives, so buildTensorMap walks the same table
//! production feeds it. The Mamba cache is sized to the two recurrent layers only; a bare layer that
//! advanced the local recurrent index would bind a third, out-of-range slot.
LLMEngineConfig makeTernaryMoeBindingConfig()
{
    LLMEngineConfig cfg;
    cfg.hiddenSize = 16;
    cfg.outputVocabSize = 32;
    cfg.numDecoderLayers = 4;
    cfg.numAttentionLayers = 1;
    cfg.numLinearAttnLayers = 2;
    cfg.numKVHeads = 1;
    cfg.headDim = 8;
    cfg.rotaryDim = 8;
    cfg.maxSupportedBatchSize = 2;
    cfg.maxSupportedInputLength = 4;
    cfg.maxKVCacheCapacity = 8192;
    cfg.kvPoolPages
        = static_cast<int32_t>(computeMinimumKvPoolPages(cfg.maxSupportedBatchSize, cfg.maxKVCacheCapacity));
    cfg.kvCacheDtype = trt_edgellm::DataType::kHALF;
    cfg.ropeConfig.type = RopeType::kNoRope;

    cfg.recurrentStateNumHeads = 2;
    cfg.recurrentStateHeadDim = 4;
    cfg.recurrentStateSize = 4;
    cfg.recurrentStateNumGroups = 0;
    cfg.convDim = 8;
    cfg.convKernel = 4;
    cfg.recurrentStateDtype = trt_edgellm::DataType::kHALF;
    cfg.convStateDtype = trt_edgellm::DataType::kHALF;

    cfg.kvLayerConfigs = {KVLayerConfig{/*numKVHeads=*/1, /*headDim=*/8}};
    cfg.kvSharingDonors = {-1};

    auto pushRecurrent = [&](int32_t absIdx) {
        LayerSpec spec;
        spec.absLayerIdx = absIdx;
        spec.states.push_back({StateKind::kGdn, absIdx,
            Coords{cfg.recurrentStateNumHeads, cfg.recurrentStateHeadDim, cfg.recurrentStateSize},
            cfg.recurrentStateDtype});
        spec.states.push_back({StateKind::kConv, absIdx, Coords{cfg.convDim, cfg.convKernel}, cfg.convStateDtype});
        cfg.layers.push_back(spec);
    };
    pushRecurrent(0);
    cfg.layers.push_back([] {
        LayerSpec moe;
        moe.absLayerIdx = 1; // bare MoE: no kv, no states.
        return moe;
    }());
    pushRecurrent(2);
    LayerSpec attn;
    attn.absLayerIdx = 3;
    attn.kv = cfg.kvLayerConfigs[0];
    attn.kvSharingDonor = -1;
    cfg.layers.push_back(attn);
    return cfg;
}

//! An attention/ngram-only/attention stack: the middle non-attention layer carries only the n-gram
//! injection's conv state -- no mixer -- so it claims no recurrent slot (numLinearAttnLayers == 0).
//! `cfg.layers` mirrors what parseEngineConfig derives. The recurrent store sizes to the single aux
//! kNgramConv spec; a layer that leaked into the recurrent walk would make the hybrid cache manager
//! count one recurrent layer against zero and throw at construction.
LLMEngineConfig makeAttentionNgramOnlyConfig()
{
    LLMEngineConfig cfg;
    cfg.hiddenSize = 16;
    cfg.outputVocabSize = 32;
    cfg.numDecoderLayers = 3;
    cfg.numAttentionLayers = 2;
    cfg.numLinearAttnLayers = 0;
    cfg.numKVHeads = 1;
    cfg.headDim = 8;
    cfg.rotaryDim = 8;
    cfg.maxSupportedBatchSize = 2;
    cfg.maxSupportedInputLength = 4;
    cfg.maxKVCacheCapacity = 8192;
    cfg.kvPoolPages
        = static_cast<int32_t>(computeMinimumKvPoolPages(cfg.maxSupportedBatchSize, cfg.maxKVCacheCapacity));
    cfg.kvCacheDtype = trt_edgellm::DataType::kHALF;
    cfg.ropeConfig.type = RopeType::kNoRope;

    cfg.ngramConvDim = 8;
    cfg.ngramConvKernel = 2;
    cfg.ngramSize = 2;
    cfg.ngramConvStateDtype = trt_edgellm::DataType::kHALF;
    cfg.ngramLayers = {1};

    cfg.kvLayerConfigs = {
        KVLayerConfig{/*numKVHeads=*/1, /*headDim=*/8},
        KVLayerConfig{/*numKVHeads=*/1, /*headDim=*/8},
    };
    cfg.kvSharingDonors = {-1, -1};

    int32_t localAttnIdx = 0;
    for (int32_t absIdx = 0; absIdx < 3; ++absIdx)
    {
        LayerSpec spec;
        spec.absLayerIdx = absIdx;
        if (absIdx == 1)
        {
            spec.states.push_back({StateKind::kNgramConv, absIdx, Coords{cfg.ngramConvDim, cfg.ngramConvStateLen()},
                cfg.ngramConvStateDtype});
        }
        else
        {
            spec.kv = cfg.kvLayerConfigs[localAttnIdx];
            spec.kvSharingDonor = cfg.kvSharingDonors[localAttnIdx];
            ++localAttnIdx;
        }
        cfg.layers.push_back(spec);
    }
    return cfg;
}

} // namespace

TEST(PipelineIOSwaBindingTest, ReusablePinnedMetadataIsNotOverwrittenWhileUploadIsPending)
{
    LLMEngineConfig cfg;
    cfg.hiddenSize = 16;
    cfg.outputVocabSize = 32;
    cfg.maxSupportedBatchSize = 2;
    cfg.maxSupportedInputLength = 4;
    cfg.maxKVCacheCapacity = 8;
    cfg.maxPhysicalTokens = 8;
    cfg.maxNumSequences = 2;
    cfg.recurrentPoolRows = 2;
    cfg.rotaryDim = 8;
    cfg.ropeConfig.type = RopeType::kNoRope;

    auto makeBatch = [](int32_t positionBase, int32_t stateBase) {
        RaggedExecutionBatch batch;
        batch.shape = {/*numSequences=*/2, /*validTokens=*/4, /*physicalTokens=*/4, /*queryWidth=*/2,
            /*numContextSequences=*/2, /*numContextTokens=*/4, /*numLogits=*/2};
        batch.positions = {positionBase, positionBase + 1, positionBase + 2, positionBase + 3};
        batch.queryStartOffsets = {0, 2, 4};
        batch.queryLengths = {2, 2};
        batch.pastLengths = {0, 0};
        batch.attentionSequenceLengths = {2, 2};
        batch.stateIndices = {stateBase, stateBase + 1};
        batch.logitsIndices = {1, 3};
        return batch;
    };

    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    {
        PipelineIO io = PipelineIO::createForLLM(cfg, stream);
        RaggedExecutionBatch const first = makeBatch(10, 0);
        RaggedExecutionBatch const second = makeBatch(20, 0);
        Tensor firstSnapshot({4}, DeviceType::kGPU, trt_edgellm::DataType::kINT32, "firstMetadataSnapshot");
        Tensor secondSnapshot({4}, DeviceType::kGPU, trt_edgellm::DataType::kINT32, "secondMetadataSnapshot");

        constexpr unsigned long long kDELAY_CYCLES{50000000ULL};
        delayMetadataUploads<<<1, 1, 0, stream>>>(kDELAY_CYCLES);
        io.uploadRaggedMetadata(first, stream);
        ASSERT_EQ(cudaMemcpyAsync(firstSnapshot.rawPointer(), io.positions.rawPointer(), 4 * sizeof(int32_t),
                      cudaMemcpyDeviceToDevice, stream),
            cudaSuccess);
        io.uploadRaggedMetadata(second, stream);
        ASSERT_EQ(cudaMemcpyAsync(secondSnapshot.rawPointer(), io.positions.rawPointer(), 4 * sizeof(int32_t),
                      cudaMemcpyDeviceToDevice, stream),
            cudaSuccess);

        std::array<int32_t, 4> firstHost{};
        std::array<int32_t, 4> secondHost{};
        ASSERT_EQ(cudaMemcpyAsync(
                      firstHost.data(), firstSnapshot.rawPointer(), sizeof(firstHost), cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(secondHost.data(), secondSnapshot.rawPointer(), sizeof(secondHost),
                      cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_EQ(firstHost, (std::array<int32_t, 4>{10, 11, 12, 13}));
        EXPECT_EQ(secondHost, (std::array<int32_t, 4>{20, 21, 22, 23}));
    }
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(PipelineIOSwaBindingTest, StateIndexOnlyUploadSharesRaggedMetadataStagingFence)
{
    LLMEngineConfig cfg;
    cfg.hiddenSize = 16;
    cfg.outputVocabSize = 32;
    cfg.maxSupportedBatchSize = 2;
    cfg.maxSupportedInputLength = 4;
    cfg.maxKVCacheCapacity = 8;
    cfg.maxPhysicalTokens = 8;
    cfg.maxNumSequences = 2;
    cfg.recurrentPoolRows = 4;
    cfg.rotaryDim = 8;
    cfg.ropeConfig.type = RopeType::kNoRope;

    auto makeBatch = [](std::array<int32_t, 2> const& stateIndices) {
        RaggedExecutionBatch batch;
        batch.shape = {/*numSequences=*/2, /*validTokens=*/4, /*physicalTokens=*/4, /*queryWidth=*/2,
            /*numContextSequences=*/2, /*numContextTokens=*/4, /*numLogits=*/2};
        batch.positions = {0, 1, 0, 1};
        batch.queryStartOffsets = {0, 2, 4};
        batch.queryLengths = {2, 2};
        batch.pastLengths = {0, 0};
        batch.attentionSequenceLengths = {2, 2};
        batch.stateIndices.assign(stateIndices.begin(), stateIndices.end());
        batch.logitsIndices = {1, 3};
        return batch;
    };

    RaggedExecutionBatch const first = makeBatch({3, 1});
    std::vector<ResidentRef> const second{{1, 10}, {3, 11}};
    RaggedExecutionBatch const third = makeBatch({0, 2});

    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    {
        PipelineIO io = PipelineIO::createForLLM(cfg, stream);
        Tensor firstSnapshot({2}, DeviceType::kGPU, trt_edgellm::DataType::kINT32, "firstStateIndexSnapshot");
        Tensor secondSnapshot({2}, DeviceType::kGPU, trt_edgellm::DataType::kINT32, "secondStateIndexSnapshot");
        Tensor thirdSnapshot({2}, DeviceType::kGPU, trt_edgellm::DataType::kINT32, "thirdStateIndexSnapshot");
        Tensor identitySnapshot({2}, DeviceType::kGPU, trt_edgellm::DataType::kINT32, "identityStateIndexSnapshot");

        constexpr unsigned long long kDELAY_CYCLES{50000000ULL};
        delayMetadataUploads<<<1, 1, 0, stream>>>(kDELAY_CYCLES);
        io.uploadRaggedMetadata(first, stream);
        ASSERT_EQ(cudaMemcpyAsync(firstSnapshot.rawPointer(), io.stateIndices.rawPointer(), 2 * sizeof(int32_t),
                      cudaMemcpyDeviceToDevice, stream),
            cudaSuccess);
        delayMetadataUploads<<<1, 1, 0, stream>>>(kDELAY_CYCLES);
        io.uploadStateIndices(&second, 2, stream);
        ASSERT_EQ(cudaMemcpyAsync(secondSnapshot.rawPointer(), io.stateIndices.rawPointer(), 2 * sizeof(int32_t),
                      cudaMemcpyDeviceToDevice, stream),
            cudaSuccess);
        io.uploadRaggedMetadata(third, stream);
        ASSERT_EQ(cudaMemcpyAsync(thirdSnapshot.rawPointer(), io.stateIndices.rawPointer(), 2 * sizeof(int32_t),
                      cudaMemcpyDeviceToDevice, stream),
            cudaSuccess);
        io.uploadStateIndices(nullptr, 2, stream);
        ASSERT_EQ(cudaMemcpyAsync(identitySnapshot.rawPointer(), io.stateIndices.rawPointer(), 2 * sizeof(int32_t),
                      cudaMemcpyDeviceToDevice, stream),
            cudaSuccess);

        std::array<int32_t, 2> firstHost{};
        std::array<int32_t, 2> secondHost{};
        std::array<int32_t, 2> thirdHost{};
        std::array<int32_t, 2> identityHost{};
        ASSERT_EQ(cudaMemcpyAsync(
                      firstHost.data(), firstSnapshot.rawPointer(), sizeof(firstHost), cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(secondHost.data(), secondSnapshot.rawPointer(), sizeof(secondHost),
                      cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(
                      thirdHost.data(), thirdSnapshot.rawPointer(), sizeof(thirdHost), cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(identityHost.data(), identitySnapshot.rawPointer(), sizeof(identityHost),
                      cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_EQ(firstHost, (std::array<int32_t, 2>{3, 1}));
        EXPECT_EQ(secondHost, (std::array<int32_t, 2>{1, 3}));
        EXPECT_EQ(thirdHost, (std::array<int32_t, 2>{0, 2}));
        EXPECT_EQ(identityHost, (std::array<int32_t, 2>{0, 1}));
    }
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(PipelineIOSwaBindingTest, StepFenceProtectsReusablePinnedTokenSnapshots)
{
    LLMEngineConfig cfg;
    cfg.hiddenSize = 16;
    cfg.outputVocabSize = 32;
    cfg.maxSupportedBatchSize = 2;
    cfg.maxSupportedInputLength = 2;
    cfg.maxKVCacheCapacity = 8;
    cfg.maxPhysicalTokens = 4;
    cfg.maxNumSequences = 2;
    cfg.recurrentPoolRows = 2;
    cfg.rotaryDim = 8;
    cfg.ropeConfig.type = RopeType::kNoRope;

    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    {
        PipelineIO io = PipelineIO::createForLLM(cfg, stream);
        Tensor hostTokens({2}, DeviceType::kCPU, trt_edgellm::DataType::kINT32, "hostTokens");
        Tensor deviceTokens({2}, DeviceType::kGPU, trt_edgellm::DataType::kINT32, "deviceTokens");
        auto* source = hostTokens.dataPointer<int32_t>();
        constexpr size_t kBytes{2 * sizeof(int32_t)};

        source[0] = 11;
        source[1] = 22;
        delayMetadataUploads<<<1, 1, 0, stream>>>(50000000ULL);
        ASSERT_EQ(
            cudaMemcpyAsync(deviceTokens.rawPointer(), hostTokens.rawPointer(), kBytes, cudaMemcpyHostToDevice, stream),
            cudaSuccess);
        io.recordStepHostUploads(stream);
        io.waitForStepHostStaging();
        source[0] = 33;
        source[1] = 44;

        std::array<int32_t, 2> first{};
        ASSERT_EQ(cudaMemcpyAsync(first.data(), deviceTokens.rawPointer(), kBytes, cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_EQ(first, (std::array<int32_t, 2>{11, 22}));

        ASSERT_EQ(
            cudaMemcpyAsync(deviceTokens.rawPointer(), hostTokens.rawPointer(), kBytes, cudaMemcpyHostToDevice, stream),
            cudaSuccess);
        io.recordStepHostUploads(stream);
        io.waitForStepHostStaging();
        std::array<int32_t, 2> second{};
        ASSERT_EQ(cudaMemcpyAsync(second.data(), deviceTokens.rawPointer(), kBytes, cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_EQ(second, (std::array<int32_t, 2>{33, 44}));
    }
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(PipelineIOSwaBindingTest, PrefillToDenoiseStepStagingIsNotOverwrittenWhileUploadIsPending)
{
    LLMEngineConfig cfg;
    cfg.hiddenSize = 16;
    cfg.outputVocabSize = 32;
    cfg.maxSupportedBatchSize = 2;
    cfg.maxSupportedInputLength = 4;
    cfg.maxKVCacheCapacity = 8;
    cfg.maxPhysicalTokens = 8;
    cfg.maxNumSequences = 2;
    cfg.recurrentPoolRows = 2;
    cfg.rotaryDim = 8;
    cfg.ropeConfig.type = RopeType::kNoRope;

    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    {
        PipelineIO io = PipelineIO::createForLLM(cfg, stream);
        Tensor hostTemperature({1}, DeviceType::kCPU, trt_edgellm::DataType::kFLOAT, "hostTemperature");
        Tensor deviceTemperature({1}, DeviceType::kGPU, trt_edgellm::DataType::kFLOAT, "deviceTemperature");
        Tensor firstContext({2}, DeviceType::kGPU, trt_edgellm::DataType::kINT32, "firstContext");
        Tensor secondContext({2}, DeviceType::kGPU, trt_edgellm::DataType::kINT32, "secondContext");
        Tensor firstPhase({1}, DeviceType::kGPU, trt_edgellm::DataType::kINT32, "firstPhase");
        Tensor secondPhase({1}, DeviceType::kGPU, trt_edgellm::DataType::kINT32, "secondPhase");
        Tensor firstTemperature({1}, DeviceType::kGPU, trt_edgellm::DataType::kFLOAT, "firstTemperature");
        Tensor secondTemperature({1}, DeviceType::kGPU, trt_edgellm::DataType::kFLOAT, "secondTemperature");

        auto upload = [&](std::array<int32_t, 2> const& lengths, int32_t phase, float temperature,
                          Tensor& contextSnapshot, Tensor& phaseSnapshot, Tensor& temperatureSnapshot) {
            std::copy(lengths.begin(), lengths.end(), io.hostContextLengths.dataPointer<int32_t>());
            io.hostPhaseIsEncoder.dataPointer<int32_t>()[0] = phase;
            hostTemperature.dataPointer<float>()[0] = temperature;
            ASSERT_EQ(cudaMemcpyAsync(io.contextLengths.rawPointer(), io.hostContextLengths.rawPointer(),
                          sizeof(lengths), cudaMemcpyHostToDevice, stream),
                cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(io.phaseIsEncoder.rawPointer(), io.hostPhaseIsEncoder.rawPointer(),
                          sizeof(int32_t), cudaMemcpyHostToDevice, stream),
                cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(deviceTemperature.rawPointer(), hostTemperature.rawPointer(), sizeof(float),
                          cudaMemcpyHostToDevice, stream),
                cudaSuccess);
            io.recordStepHostUploads(stream);
            ASSERT_EQ(cudaMemcpyAsync(contextSnapshot.rawPointer(), io.contextLengths.rawPointer(), sizeof(lengths),
                          cudaMemcpyDeviceToDevice, stream),
                cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(phaseSnapshot.rawPointer(), io.phaseIsEncoder.rawPointer(), sizeof(int32_t),
                          cudaMemcpyDeviceToDevice, stream),
                cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(temperatureSnapshot.rawPointer(), deviceTemperature.rawPointer(), sizeof(float),
                          cudaMemcpyDeviceToDevice, stream),
                cudaSuccess);
        };

        constexpr unsigned long long kDELAY_CYCLES{50000000ULL};
        delayMetadataUploads<<<1, 1, 0, stream>>>(kDELAY_CYCLES);
        upload({8, 5}, 1, 0.75F, firstContext, firstPhase, firstTemperature);
        io.waitForStepHostStaging();
        upload({2, 1}, 0, 0.25F, secondContext, secondPhase, secondTemperature);

        std::array<int32_t, 2> firstContextHost{};
        std::array<int32_t, 2> secondContextHost{};
        int32_t firstPhaseHost{};
        int32_t secondPhaseHost{};
        float firstTemperatureHost{};
        float secondTemperatureHost{};
        ASSERT_EQ(cudaMemcpyAsync(firstContextHost.data(), firstContext.rawPointer(), sizeof(firstContextHost),
                      cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(secondContextHost.data(), secondContext.rawPointer(), sizeof(secondContextHost),
                      cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(
            cudaMemcpyAsync(&firstPhaseHost, firstPhase.rawPointer(), sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(
                      &secondPhaseHost, secondPhase.rawPointer(), sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(&firstTemperatureHost, firstTemperature.rawPointer(), sizeof(float),
                      cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(&secondTemperatureHost, secondTemperature.rawPointer(), sizeof(float),
                      cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_EQ(firstContextHost, (std::array<int32_t, 2>{8, 5}));
        EXPECT_EQ(secondContextHost, (std::array<int32_t, 2>{2, 1}));
        EXPECT_EQ(firstPhaseHost, 1);
        EXPECT_EQ(secondPhaseHost, 0);
        EXPECT_FLOAT_EQ(firstTemperatureHost, 0.75F);
        EXPECT_FLOAT_EQ(secondTemperatureHost, 0.25F);
    }
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(PipelineIOSwaBindingTest, SharedSwaConsumerUsesDonorPoolAndIndependentTable)
{
    LLMEngineConfig const cfg = makeBindingConfig(/*useSwa=*/true);
    auto resources = makeResources(cfg);
    PipelineIO io;
    TensorMap map;
    buildTensorMap(map, io, *resources, cfg, /*kvCacheIndex=*/0);

    KVCacheManager& kv = resources->cacheManagers[0]->getKVCacheManager();
    EXPECT_EQ(map.get(binding_names::formatKVCacheName(1, /*isPast=*/true)), &kv.getCombinedKVCache(1));
    EXPECT_EQ(map.get(binding_names::formatKVCacheName(2, /*isPast=*/true)), &kv.getCombinedKVCache(1));
    EXPECT_EQ(map.get(binding_names::formatKVCacheName(2, /*isPast=*/false)), &kv.getCombinedKVCache(1));

    ASSERT_TRUE(map.contains(binding_names::kKVPageTable));
    ASSERT_TRUE(map.contains(binding_names::kSwaKVPageTable));
    ASSERT_TRUE(map.contains(binding_names::kSwaKVCacheMode));
    ASSERT_NE(resources->getSwaKVPageTable(0), nullptr);
    EXPECT_EQ(map.get(binding_names::kKVPageTable), &io.raggedKVPageTable);
    EXPECT_EQ(map.get(binding_names::kSwaKVPageTable), &io.raggedSwaKVPageTable);
    EXPECT_EQ(map.get(binding_names::kSwaKVCacheMode), &resources->swaKVCacheMode);
    EXPECT_EQ(cfg.prefillDims(/*batch=*/1, /*seqLen=*/1, ExecutionPhase::kContextPrefill).swaKVCacheModeLen, 1);

    int32_t const logicalPages = computeMaxPagesPerSeq(cfg.maxKVCacheCapacity);
    EXPECT_EQ(resources->kvPageTables[0]->maxPagesPerSeq(), logicalPages);
    EXPECT_EQ(resources->getSwaKVPageTable(0)->maxPagesPerSeq(), logicalPages);
    EXPECT_NE(kv.numPages(), kv.numPages(1));

    // The two V namespaces are derived from their own physical page counts.
    int32_t const* fullRow = resources->kvPageTables[0]->hostRow(0);
    EXPECT_EQ(fullRow[logicalPages], kv.numPages());
    resources->getSwaKVPageTable(0)->setEntry(/*slot=*/0, /*logicalPage=*/0, /*kPageId=*/0);
    int32_t const* swaRow = resources->getSwaKVPageTable(0)->hostRow(0);
    EXPECT_EQ(swaRow[logicalPages], kv.numPages(1));
}

TEST(PipelineIOSwaBindingTest, DefaultOffKeepsFullTableAndExistingDonorRouting)
{
    LLMEngineConfig const cfg = makeBindingConfig(/*useSwa=*/false);
    auto resources = makeResources(cfg);
    PipelineIO io;
    TensorMap map;
    buildTensorMap(map, io, *resources, cfg, /*kvCacheIndex=*/0);

    KVCacheManager& kv = resources->cacheManagers[0]->getKVCacheManager();
    ASSERT_EQ(resources->swaKVPageTables.size(), 1u);
    EXPECT_EQ(resources->getSwaKVPageTable(0), nullptr);
    EXPECT_FALSE(map.contains(binding_names::kSwaKVPageTable));
    EXPECT_FALSE(map.contains(binding_names::kSwaKVCacheMode));
    EXPECT_TRUE(map.contains(binding_names::kKVPageTable));
    EXPECT_EQ(map.get(binding_names::formatKVCacheName(2, /*isPast=*/true)), &kv.getCombinedKVCache(1));
    EXPECT_EQ(kv.numPages(0), kv.numPages(1));
}

TEST(PipelineIOSwaBindingTest, FullModeAliasesOrdinaryTableAndUsesFullPhysicalPools)
{
    LLMEngineConfig cfg = makeBindingConfig(/*useSwa=*/true);
    int32_t const capabilityMarker = cfg.kvLayerConfigs[1].kvCacheCapacity;
    cfg.setSwaKVCacheMode(SwaKVCacheMode::kFull);
    auto resources = makeResources(cfg);
    PipelineIO io;
    TensorMap map;
    buildTensorMap(map, io, *resources, cfg, /*kvCacheIndex=*/0);

    KVCacheManager& kv = resources->cacheManagers[0]->getKVCacheManager();
    EXPECT_FALSE(kv.hasReducedKVCache());
    EXPECT_EQ(kv.numPages(0), cfg.kvPoolPages);
    EXPECT_EQ(kv.numPages(1), cfg.kvPoolPages);
    EXPECT_EQ(resources->getSwaKVPageTable(0), nullptr);
    ASSERT_TRUE(map.contains(binding_names::kSwaKVPageTable));
    ASSERT_TRUE(map.contains(binding_names::kSwaKVCacheMode));
    EXPECT_EQ(map.get(binding_names::kSwaKVPageTable), &io.raggedKVPageTable);
    EXPECT_EQ(map.get(binding_names::kSwaKVCacheMode), &resources->swaKVCacheMode);
    EXPECT_EQ(cfg.prefillDims(/*batch=*/1, /*seqLen=*/1, ExecutionPhase::kContextPrefill).swaKVCacheModeLen, 0);
    EXPECT_EQ(cfg.kvLayerConfigs[1].kvCacheCapacity, capabilityMarker);
}

// Given a hybrid engine whose layers interleave attention and recurrence and whose n-gram injection
//   rides one recurrent and one attention layer,
// When buildTensorMap routes the per-layer state table,
// Then each kind's past/present bindings alias the live slab the engine advances, keyed by LOCAL
//   attention/recurrent rank and by injected-layer rank for the aux conv state — the latter tracking
//   injection order, not layer type, so an aux state on an attention layer still binds.
TEST(PipelineIOSwaBindingTest, HybridNgramBindingsAliasLiveStatePerKindAndLocalIndex)
{
    LLMEngineConfig const cfg = makeHybridNgramConfig();
    auto resources = makeResources(cfg);
    PipelineIO io;
    TensorMap map;
    buildTensorMap(map, io, *resources, cfg, /*kvCacheIndex=*/0);

    HybridCacheManager& cacheMgr = *resources->cacheManagers[0];
    KVCacheManager& kv = cacheMgr.getKVCacheManager();

    // Attention layers (abs 0, 2) bind their own pool by local rank 0, 1; past and present alias.
    EXPECT_EQ(map.get(binding_names::formatKVCacheName(0, /*isPast=*/true)), &kv.getCombinedKVCache(0));
    EXPECT_EQ(map.get(binding_names::formatKVCacheName(0, /*isPast=*/false)), &kv.getCombinedKVCache(0));
    EXPECT_EQ(map.get(binding_names::formatKVCacheName(1, /*isPast=*/true)), &kv.getCombinedKVCache(1));

    // Recurrent layers (abs 1, 3) bind mixer and conv slabs by local recurrent rank 0, 1.
    EXPECT_EQ(map.get(binding_names::formatRecurrentStateName(0, /*isPast=*/true)), &cacheMgr.getRecurrentState(1));
    EXPECT_EQ(map.get(binding_names::formatRecurrentStateName(0, /*isPast=*/false)), &cacheMgr.getRecurrentState(1));
    EXPECT_EQ(map.get(binding_names::formatRecurrentStateName(1, /*isPast=*/true)), &cacheMgr.getRecurrentState(3));
    EXPECT_EQ(map.get(binding_names::formatConvStateName(0, /*isPast=*/true)), &cacheMgr.getConvState(1));
    EXPECT_EQ(map.get(binding_names::formatConvStateName(1, /*isPast=*/true)), &cacheMgr.getConvState(3));

    // Injected layers (abs 1, 2) bind aux conv state by injection rank 0, 1. Rank 1 rides attention
    // layer abs 2, so the aux index tracks injection order rather than the recurrent walk.
    EXPECT_EQ(map.get(binding_names::formatNgramConvStateName(0, /*isPast=*/true)), &cacheMgr.getAuxConvState(0));
    EXPECT_EQ(map.get(binding_names::formatNgramConvStateName(0, /*isPast=*/false)), &cacheMgr.getAuxConvState(0));
    EXPECT_EQ(map.get(binding_names::formatNgramConvStateName(1, /*isPast=*/true)), &cacheMgr.getAuxConvState(1));
    EXPECT_EQ(map.get(binding_names::formatNgramConvStateName(1, /*isPast=*/false)), &cacheMgr.getAuxConvState(1));
}

// Given a ternary hybrid stack recurrent/moe/recurrent/attention where the MoE layer keeps its
//   absolute slot but carries no KV and no recurrent state,
// When buildTensorMap walks the per-layer table,
// Then the bare MoE layer must bind no recurrent_state_*/conv_state_* tensor and must not advance the
//   local recurrent index: the two recurrent layers bind contiguous local slots 0 and 1, so a third
//   (out-of-range) slot would appear only if the bare layer leaked into the recurrent walk.
TEST(PipelineIOSwaBindingTest, BareMoeLayerBindsNoRecurrentStateAndKeepsLocalRecurrentIndexContiguous)
{
    LLMEngineConfig const cfg = makeTernaryMoeBindingConfig();
    auto resources = makeResources(cfg);
    PipelineIO io;
    TensorMap map;
    buildTensorMap(map, io, *resources, cfg, /*kvCacheIndex=*/0);

    HybridCacheManager& cacheMgr = *resources->cacheManagers[0];

    // The two recurrent layers (abs 0, 2) bind contiguous local slots 0 and 1.
    EXPECT_EQ(map.get(binding_names::formatRecurrentStateName(0, /*isPast=*/true)), &cacheMgr.getRecurrentState(0));
    EXPECT_EQ(map.get(binding_names::formatRecurrentStateName(1, /*isPast=*/true)), &cacheMgr.getRecurrentState(2));
    EXPECT_EQ(map.get(binding_names::formatConvStateName(0, /*isPast=*/true)), &cacheMgr.getConvState(0));
    EXPECT_EQ(map.get(binding_names::formatConvStateName(1, /*isPast=*/true)), &cacheMgr.getConvState(2));

    // No third recurrent slot is bound: the bare MoE layer did not advance the local recurrent index.
    EXPECT_FALSE(map.contains(binding_names::formatRecurrentStateName(2, /*isPast=*/true)));
    EXPECT_FALSE(map.contains(binding_names::formatConvStateName(2, /*isPast=*/true)));

    // The attention layer (abs 3) binds the one KV pool at local rank 0.
    KVCacheManager& kv = cacheMgr.getKVCacheManager();
    EXPECT_EQ(map.get(binding_names::formatKVCacheName(0, /*isPast=*/true)), &kv.getCombinedKVCache(0));
    EXPECT_FALSE(map.contains(binding_names::formatKVCacheName(1, /*isPast=*/true)));
}

// Given an attention/ngram-only/attention stack whose middle non-attention layer carries only the
//   n-gram injection's conv state (a kNgramConv, not a mixer), and so claims no recurrent slot,
// When the hybrid cache manager is constructed and buildTensorMap walks the per-layer table,
// Then construction must succeed (the ngram-only layer must not be counted as a recurrent layer
//   against the engine's zero recurrent layers), no recurrent_state_*/conv_state_* tensor is bound,
//   the layer's aux conv state binds by injection rank, and the two attention layers bind KV at
//   contiguous local ranks 0 and 1.
TEST(PipelineIOSwaBindingTest, AttentionNgramOnlyLayerBindsNoRecurrentStateAndRoutesTheAuxConvState)
{
    LLMEngineConfig const cfg = makeAttentionNgramOnlyConfig();
    auto resources = makeResources(cfg);
    PipelineIO io;
    TensorMap map;
    buildTensorMap(map, io, *resources, cfg, /*kvCacheIndex=*/0);

    HybridCacheManager& cacheMgr = *resources->cacheManagers[0];

    // The ngram-only layer claims no recurrent slot: no mixer or conv binding appears.
    EXPECT_FALSE(map.contains(binding_names::formatRecurrentStateName(0, /*isPast=*/true)));
    EXPECT_FALSE(map.contains(binding_names::formatConvStateName(0, /*isPast=*/true)));

    // Its n-gram conv state binds at injection rank 0; past and present alias the one live aux slab.
    EXPECT_EQ(map.get(binding_names::formatNgramConvStateName(0, /*isPast=*/true)), &cacheMgr.getAuxConvState(0));
    EXPECT_EQ(map.get(binding_names::formatNgramConvStateName(0, /*isPast=*/false)), &cacheMgr.getAuxConvState(0));

    // The attention layers (abs 0, 2) bind the two KV pools at contiguous local ranks 0 and 1.
    KVCacheManager& kv = cacheMgr.getKVCacheManager();
    EXPECT_EQ(map.get(binding_names::formatKVCacheName(0, /*isPast=*/true)), &kv.getCombinedKVCache(0));
    EXPECT_EQ(map.get(binding_names::formatKVCacheName(1, /*isPast=*/true)), &kv.getCombinedKVCache(1));
}

TEST(PipelineIOSwaBindingTest, SpecDecodeAllocatesRopeBuffersForHeterogeneousBaseAndDraft)
{
    DeploymentConfig deployment;
    deployment.base.hiddenSize = 64;
    deployment.base.outputVocabSize = 16;
    deployment.base.maxSupportedInputLength = 4;
    deployment.base.maxKVCacheCapacity = 8;
    deployment.base.maxPhysicalTokens = 8;
    deployment.base.maxNumSequences = 2;
    deployment.base.rotaryDim = 128;
    deployment.base.useDualRope = true;
    deployment.base.slidingRotaryDim = 64;
    deployment.base.fullRotaryDim = 128;
    deployment.base.specDecodeType = SpecDecodeMode::kEAGLE;

    LLMEngineConfig draft = deployment.base;
    draft.vocabSize = 16;
    draft.maxPhysicalTokens = 10;
    draft.useDualRope = false;
    draft.rotaryDim = 128;
    deployment.draft = draft;

    SpecDecodeConfig spec;
    spec.baseOutputHiddenDim = 64;
    spec.draftHiddenSize = 64;
    spec.maxVerifyTokens = 2;
    spec.maxDraftTokens = 2;
    spec.draftTopK = 1;
    spec.draftSteps = 1;
    spec.verifyTokenCount = 2;
    deployment.specConfig = spec;

    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    {
        PipelineIO io = PipelineIO::createForSpecDecode(deployment, /*maxRuntimeBatchSize=*/1, stream,
            /*hasAcceptHiddenOutput=*/false,
            /*hasTreeMetadataInputs=*/false);
        EXPECT_EQ(io.raggedRopeCosSin.getShape(), Coords({10, 128}));
        EXPECT_EQ(io.raggedRopeCosSinSliding.getShape(), Coords({8, 64}));
        EXPECT_EQ(io.raggedRopeCosSinFull.getShape(), Coords({8, 128}));

        std::array<int32_t, 2> const positions{0, 1};
        std::array<int32_t, 2> const queryStartOffsets{0, 2};
        std::array<int32_t, 1> const queryLengths{2};
        ASSERT_EQ(cudaMemcpyAsync(
                      io.positions.rawPointer(), positions.data(), sizeof(positions), cudaMemcpyHostToDevice, stream),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(io.queryStartOffsets.rawPointer(), queryStartOffsets.data(),
                      sizeof(queryStartOffsets), cudaMemcpyHostToDevice, stream),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(io.queryLengths.rawPointer(), queryLengths.data(), sizeof(queryLengths),
                      cudaMemcpyHostToDevice, stream),
            cudaSuccess);

        SharedResources resources;
        EXPECT_NO_THROW(prepareRaggedRope(io, resources, *deployment.draft, /*physicalTokens=*/2,
            /*numSequences=*/1, stream));
        EXPECT_EQ(io.raggedRopeCosSin.getShape(), Coords({2, 128}));
        EXPECT_NO_THROW(
            prepareRaggedRope(io, resources, deployment.base, /*physicalTokens=*/2, /*numSequences=*/1, stream));
        EXPECT_EQ(io.raggedRopeCosSinSliding.getShape(), Coords({2, 64}));
        EXPECT_EQ(io.raggedRopeCosSinFull.getShape(), Coords({2, 128}));
        EXPECT_NO_THROW(prepareRaggedRope(io, resources, *deployment.draft, /*physicalTokens=*/2,
            /*numSequences=*/1, stream));
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        DeploymentConfig reverse = deployment;
        reverse.base.useDualRope = false;
        reverse.base.rotaryDim = 128;
        reverse.draft->useDualRope = true;
        reverse.draft->slidingRotaryDim = 64;
        reverse.draft->fullRotaryDim = 128;
        PipelineIO reverseIO = PipelineIO::createForSpecDecode(reverse, /*maxRuntimeBatchSize=*/1, stream,
            /*hasAcceptHiddenOutput=*/false,
            /*hasTreeMetadataInputs=*/false);
        EXPECT_EQ(reverseIO.raggedRopeCosSin.getShape(), Coords({8, 128}));
        EXPECT_EQ(reverseIO.raggedRopeCosSinSliding.getShape(), Coords({10, 64}));
        EXPECT_EQ(reverseIO.raggedRopeCosSinFull.getShape(), Coords({10, 128}));
        ASSERT_EQ(cudaMemcpyAsync(reverseIO.positions.rawPointer(), positions.data(), sizeof(positions),
                      cudaMemcpyHostToDevice, stream),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(reverseIO.queryStartOffsets.rawPointer(), queryStartOffsets.data(),
                      sizeof(queryStartOffsets), cudaMemcpyHostToDevice, stream),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(reverseIO.queryLengths.rawPointer(), queryLengths.data(), sizeof(queryLengths),
                      cudaMemcpyHostToDevice, stream),
            cudaSuccess);
        SharedResources reverseResources;
        EXPECT_NO_THROW(prepareRaggedRope(reverseIO, reverseResources, reverse.base, /*physicalTokens=*/2,
            /*numSequences=*/1, stream));
        EXPECT_NO_THROW(prepareRaggedRope(reverseIO, reverseResources, *reverse.draft, /*physicalTokens=*/2,
            /*numSequences=*/1, stream));
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    }
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// Given an MTP deployment whose base engine verifies up to 60 rows while the runtime verifies 4 rows per round
//      and grafts 16
// When its speculative buffers are sized
// Then the logits hold the 16-row grafting width per sequence, and the draft hidden-state output one row per
//      sequence
TEST(PipelineIOSwaBindingTest, SpecDecodeSizesBuffersForTheRuntimeVerifyWidth)
{
    constexpr int32_t kRuntimeBatch = 2;
    constexpr int32_t kGraftingWidth = 16;
    constexpr int32_t kVocab = 16;
    constexpr int32_t kHidden = 64;
    DeploymentConfig deployment;
    deployment.base.hiddenSize = kHidden;
    deployment.base.outputVocabSize = kVocab;
    deployment.base.maxSupportedInputLength = 4;
    deployment.base.maxKVCacheCapacity = 8;
    deployment.base.maxPhysicalTokens = 8;
    deployment.base.maxNumSequences = kRuntimeBatch;
    deployment.base.rotaryDim = kHidden;
    deployment.base.specDecodeType = SpecDecodeMode::kMTP;

    LLMEngineConfig draft = deployment.base;
    draft.vocabSize = kVocab;
    deployment.draft = draft;

    SpecDecodeConfig spec;
    spec.baseOutputHiddenDim = kHidden;
    spec.draftHiddenSize = kHidden;
    spec.maxVerifyTokens = 60;
    spec.maxDraftTokens = 60;
    spec.draftTopK = 1;
    spec.draftSteps = 3;
    spec.verifyTokenCount = 4;
    spec.jumpVerifyTokenCount = kGraftingWidth;
    deployment.specConfig = spec;

    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    {
        PipelineIO io = PipelineIO::createForSpecDecode(
            deployment, kRuntimeBatch, stream, /*hasAcceptHiddenOutput=*/false, /*hasTreeMetadataInputs=*/false);
        EXPECT_EQ(io.outputLogits.getMemoryCapacity(),
            static_cast<int64_t>(kRuntimeBatch) * kGraftingWidth * kVocab * static_cast<int64_t>(sizeof(float)));
        EXPECT_EQ(io.draftHiddenStatesOut.getShape(), Coords({kRuntimeBatch, 1, kHidden}));
    }
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(PipelineIOSwaBindingTest, SpecDecodeMRopeUsesResidentPoolAndPreservesInactiveSlots)
{
    constexpr int32_t kRuntimeBatch = 2;
    constexpr int32_t kResidentRows = 6;
    DeploymentConfig deployment;
    deployment.base.hiddenSize = 64;
    deployment.base.outputVocabSize = 16;
    deployment.base.maxSupportedInputLength = 4;
    deployment.base.maxKVCacheCapacity = 8;
    deployment.base.maxPhysicalTokens = 8;
    deployment.base.maxNumSequences = kResidentRows;
    deployment.base.recurrentPoolRows = kResidentRows;
    deployment.base.rotaryDim = 64;
    deployment.base.ropeConfig.type = RopeType::kMRope;
    deployment.base.specDecodeType = SpecDecodeMode::kMTP;

    LLMEngineConfig draft = deployment.base;
    draft.vocabSize = 16;
    deployment.draft = draft;
    SpecDecodeConfig spec;
    spec.baseOutputHiddenDim = 64;
    spec.draftHiddenSize = 64;
    spec.maxVerifyTokens = 2;
    spec.maxDraftTokens = 2;
    spec.draftTopK = 1;
    spec.draftSteps = 1;
    spec.verifyTokenCount = 2;
    deployment.specConfig = spec;

    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    {
        PipelineIO io = PipelineIO::createForSpecDecode(
            deployment, kRuntimeBatch, stream, /*hasAcceptHiddenOutput=*/false, /*hasTreeMetadataInputs=*/false);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_EQ(io.executionPhaseMarker.getMemoryCapacity(), 8 * static_cast<int64_t>(sizeof(int32_t)));
        EXPECT_EQ(
            io.contextSequenceCountCarrier.getMemoryCapacity(), kResidentRows * static_cast<int64_t>(sizeof(int32_t)));
        EXPECT_EQ(io.mropeCosSin.getShape(), Coords({kResidentRows, 8, 64}));
        EXPECT_EQ(io.mropeActiveCosSin.getShape(), Coords({kRuntimeBatch, 8, 64}));

        std::vector<float> activeRope(static_cast<size_t>(kRuntimeBatch * 8 * 64));
        for (int32_t activeRow = 0; activeRow < kRuntimeBatch; ++activeRow)
        {
            for (int32_t position = 0; position < 8; ++position)
            {
                for (int32_t dim = 0; dim < 64; ++dim)
                {
                    activeRope[static_cast<size_t>((activeRow * 8 + position) * 64 + dim)]
                        = static_cast<float>((5 - activeRow * 4) * 100 + position * 10 + dim);
                }
            }
        }
        std::array<int32_t, 2> const positions{1, 2};
        std::array<int32_t, 3> const queryStartOffsets{0, 1, 2};
        std::array<int32_t, 2> const queryLengths{1, 1};
        std::array<int32_t, 2> const stateIndices{5, 1};
        ASSERT_EQ(cudaMemcpyAsync(io.mropeActiveCosSin.rawPointer(), activeRope.data(),
                      activeRope.size() * sizeof(float), cudaMemcpyHostToDevice, stream),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(
                      io.positions.rawPointer(), positions.data(), sizeof(positions), cudaMemcpyHostToDevice, stream),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(io.queryStartOffsets.rawPointer(), queryStartOffsets.data(),
                      sizeof(queryStartOffsets), cudaMemcpyHostToDevice, stream),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(io.queryLengths.rawPointer(), queryLengths.data(), sizeof(queryLengths),
                      cudaMemcpyHostToDevice, stream),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(io.stateIndices.rawPointer(), stateIndices.data(), sizeof(stateIndices),
                      cudaMemcpyHostToDevice, stream),
            cudaSuccess);

        RaggedExecutionBatch batch;
        batch.shape.numSequences = kRuntimeBatch;
        batch.stateIndices.assign(stateIndices.begin(), stateIndices.end());
        scatterActiveMRopeToResident(io, batch, deployment.base, stream);
        EXPECT_EQ(io.mropeCosSin.getShape(), Coords({kResidentRows, 8, 64}));

        SharedResources resources;
        prepareRaggedRope(io, resources, deployment.base, /*physicalTokens=*/2, /*numSequences=*/2, stream);
        std::array<float, 128> gathered{};
        ASSERT_EQ(cudaMemcpyAsync(gathered.data(), io.raggedRopeCosSin.rawPointer(), sizeof(gathered),
                      cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        for (int32_t dim = 0; dim < 64; ++dim)
        {
            EXPECT_EQ(gathered[static_cast<size_t>(dim)], static_cast<float>(510 + dim));
            EXPECT_EQ(gathered[static_cast<size_t>(64 + dim)], static_cast<float>(120 + dim));
        }

        std::vector<float> residentSentinel(static_cast<size_t>(8 * 64), 777.0F);
        auto* residentBase = static_cast<float*>(io.mropeCosSin.rawPointer());
        ASSERT_EQ(cudaMemcpyAsync(residentBase + 5 * 8 * 64, residentSentinel.data(),
                      residentSentinel.size() * sizeof(float), cudaMemcpyHostToDevice, stream),
            cudaSuccess);
        kernel::initializeTextOnlyMRopeCosSin(io.mropeActiveCosSin.dataPointer<float>(),
            deployment.base.ropeConfig.rotaryTheta, deployment.base.rotaryDim, deployment.base.maxKVCacheCapacity,
            kRuntimeBatch, stream);
        batch.stateIndices = {1, 2};
        ASSERT_EQ(cudaMemcpyAsync(io.stateIndices.rawPointer(), batch.stateIndices.data(),
                      batch.stateIndices.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
            cudaSuccess);
        scatterActiveMRopeToResident(io, batch, deployment.base, stream);

        std::vector<float> preserved(residentSentinel.size());
        std::vector<float> activeText(residentSentinel.size());
        std::vector<float> residentText(residentSentinel.size());
        ASSERT_EQ(cudaMemcpyAsync(preserved.data(), residentBase + 5 * 8 * 64, preserved.size() * sizeof(float),
                      cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(activeText.data(), io.mropeActiveCosSin.rawPointer(),
                      activeText.size() * sizeof(float), cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(residentText.data(), residentBase + 1 * 8 * 64, residentText.size() * sizeof(float),
                      cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_EQ(preserved, residentSentinel);
        EXPECT_EQ(residentText, activeText);
    }
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(PipelineIOSwaBindingTest, VanillaTextMRopeNarrowsActiveScratchBeforeResidentScatter)
{
    LLMEngineConfig cfg;
    cfg.hiddenSize = 64;
    cfg.outputVocabSize = 16;
    cfg.maxSupportedBatchSize = 8;
    cfg.maxSupportedInputLength = 4;
    cfg.maxKVCacheCapacity = 8;
    cfg.maxPhysicalTokens = 8;
    cfg.maxNumSequences = 6;
    cfg.recurrentPoolRows = 6;
    cfg.rotaryDim = 64;
    cfg.ropeConfig.type = RopeType::kMRope;

    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    {
        PipelineIO io = PipelineIO::createForLLM(cfg, stream);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_EQ(io.mropeActiveCosSin.getShape(), Coords({8, 8, 64}));

        prepareTextOnlyMRope(io, cfg, /*activeRows=*/1, stream);
        EXPECT_EQ(io.mropeActiveCosSin.getShape(), Coords({1, 8, 64}));
        RaggedExecutionBatch batch;
        batch.shape.numSequences = 1;
        batch.stateIndices = {5};
        EXPECT_NO_THROW(scatterActiveMRopeToResident(io, batch, cfg, stream));
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    }
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// Given an MRoPE engine whose rope config requests YaRN
// When PipelineIO fills its resident rows and prepares text-only active rows
// Then every row holds the table of a YaRN engine with the same parameters
TEST(PipelineIOSwaBindingTest, TextMRopeWithYarnUsesTheYarnTable)
{
    nlohmann::json yarnConfig{{"rope_theta", 10000000.0F},
        {"rope_scaling", {{"rope_type", "yarn"}, {"factor", 4.0F}, {"original_max_position_embeddings", 262144}}}};
    RopeConfig const yarnRope = collectRopeConfig(yarnConfig);
    yarnConfig["rope_scaling"]["mrope_section"] = nlohmann::json::array({11, 11, 10});

    LLMEngineConfig cfg;
    cfg.hiddenSize = 64;
    cfg.outputVocabSize = 16;
    cfg.maxSupportedBatchSize = 2;
    cfg.maxSupportedInputLength = 4;
    cfg.maxKVCacheCapacity = 512;
    cfg.maxPhysicalTokens = 8;
    cfg.maxNumSequences = 2;
    cfg.recurrentPoolRows = 3;
    cfg.rotaryDim = 64;
    cfg.ropeConfig = collectRopeConfig(yarnConfig);
    ASSERT_EQ(cfg.ropeConfig.type, RopeType::kMRope);
    size_t const rowSize = static_cast<size_t>(cfg.maxKVCacheCapacity) * cfg.rotaryDim;

    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    {
        Tensor yarnTable({1, cfg.maxKVCacheCapacity, cfg.rotaryDim}, DeviceType::kGPU, trt_edgellm::DataType::kFLOAT);
        ASSERT_TRUE(initializeRopeCosSinCache(yarnTable, yarnRope, stream));
        PipelineIO io = PipelineIO::createForLLM(cfg, stream);
        prepareTextOnlyMRope(io, cfg, /*activeRows=*/2, stream);

        std::vector<float> expected(rowSize);
        std::vector<float> resident(rowSize * cfg.recurrentPoolRows);
        std::vector<float> active(rowSize * 2);
        ASSERT_EQ(cudaMemcpyAsync(expected.data(), yarnTable.rawPointer(), expected.size() * sizeof(float),
                      cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(resident.data(), io.mropeCosSin.rawPointer(), resident.size() * sizeof(float),
                      cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(active.data(), io.mropeActiveCosSin.rawPointer(), active.size() * sizeof(float),
                      cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        for (int32_t row = 0; row < cfg.recurrentPoolRows; ++row)
        {
            EXPECT_TRUE(std::equal(expected.begin(), expected.end(), resident.begin() + row * rowSize))
                << "resident row " << row;
        }
        for (int32_t row = 0; row < 2; ++row)
        {
            EXPECT_TRUE(std::equal(expected.begin(), expected.end(), active.begin() + row * rowSize))
                << "active row " << row;
        }
    }
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// Given an MTP deployment whose base and draft MRoPE configs request the same YaRN scaling
// When spec-decode PipelineIO fills its resident rows and prepares text-only active rows
// Then every row holds the table of a YaRN engine with the same parameters
TEST(PipelineIOSwaBindingTest, SpecDecodeTextMRopeWithYarnUsesTheYarnTable)
{
    constexpr int32_t kRuntimeBatch = 2;
    constexpr int32_t kResidentRows = 3;
    nlohmann::json yarnConfig{{"rope_theta", 10000000.0F},
        {"rope_scaling", {{"rope_type", "yarn"}, {"factor", 4.0F}, {"original_max_position_embeddings", 262144}}}};
    RopeConfig const yarnRope = collectRopeConfig(yarnConfig);
    yarnConfig["rope_scaling"]["mrope_section"] = nlohmann::json::array({11, 11, 10});

    DeploymentConfig deployment;
    deployment.base.hiddenSize = 64;
    deployment.base.outputVocabSize = 16;
    deployment.base.maxSupportedBatchSize = kRuntimeBatch;
    deployment.base.maxSupportedInputLength = 4;
    deployment.base.maxKVCacheCapacity = 512;
    deployment.base.maxPhysicalTokens = 8;
    deployment.base.maxNumSequences = kResidentRows;
    deployment.base.recurrentPoolRows = kResidentRows;
    deployment.base.rotaryDim = 64;
    deployment.base.ropeConfig = collectRopeConfig(yarnConfig);
    deployment.base.specDecodeType = SpecDecodeMode::kMTP;
    ASSERT_EQ(deployment.base.ropeConfig.type, RopeType::kMRope);

    LLMEngineConfig draft = deployment.base;
    draft.vocabSize = 16;
    deployment.draft = draft;
    SpecDecodeConfig spec;
    spec.baseOutputHiddenDim = 64;
    spec.draftHiddenSize = 64;
    spec.maxVerifyTokens = 2;
    spec.maxDraftTokens = 2;
    spec.draftTopK = 1;
    spec.draftSteps = 1;
    spec.verifyTokenCount = 2;
    deployment.specConfig = spec;
    size_t const rowSize = static_cast<size_t>(deployment.base.maxKVCacheCapacity) * deployment.base.rotaryDim;

    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    {
        Tensor yarnTable({1, deployment.base.maxKVCacheCapacity, deployment.base.rotaryDim}, DeviceType::kGPU,
            trt_edgellm::DataType::kFLOAT);
        ASSERT_TRUE(initializeRopeCosSinCache(yarnTable, yarnRope, stream));
        PipelineIO io = PipelineIO::createForSpecDecode(
            deployment, kRuntimeBatch, stream, /*hasAcceptHiddenOutput=*/false, /*hasTreeMetadataInputs=*/false);
        std::vector<float> resident(rowSize * kResidentRows);
        ASSERT_EQ(cudaMemcpyAsync(resident.data(), io.mropeCosSin.rawPointer(), resident.size() * sizeof(float),
                      cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        prepareTextOnlyMRope(io, deployment.base, kRuntimeBatch, stream);

        std::vector<float> expected(rowSize);
        std::vector<float> active(rowSize * kRuntimeBatch);
        ASSERT_EQ(cudaMemcpyAsync(expected.data(), yarnTable.rawPointer(), expected.size() * sizeof(float),
                      cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(active.data(), io.mropeActiveCosSin.rawPointer(), active.size() * sizeof(float),
                      cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        for (int32_t row = 0; row < kResidentRows; ++row)
        {
            EXPECT_TRUE(std::equal(expected.begin(), expected.end(), resident.begin() + row * rowSize))
                << "resident row " << row;
        }
        for (int32_t row = 0; row < kRuntimeBatch; ++row)
        {
            EXPECT_TRUE(std::equal(expected.begin(), expected.end(), active.begin() + row * rowSize))
                << "active row " << row;
        }
    }
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(PipelineIOSwaBindingTest, RaggedExecutionBindingsGatherResidentMRopeRows)
{
    LLMEngineConfig cfg;
    cfg.hiddenSize = 64;
    cfg.outputVocabSize = 32;
    cfg.numAttentionLayers = 1;
    cfg.numDecoderLayers = 1;
    cfg.numKVHeads = 1;
    cfg.headDim = 64;
    cfg.rotaryDim = 64;
    cfg.maxSupportedBatchSize = 2;
    cfg.maxSupportedInputLength = 4;
    cfg.maxKVCacheCapacity = 8;
    cfg.maxPhysicalTokens = 8;
    cfg.maxNumSequences = 2;
    cfg.recurrentPoolRows = 2;
    cfg.kvPoolPages = static_cast<int32_t>(computeMinimumKvPoolPages(cfg.recurrentPoolRows, cfg.maxKVCacheCapacity));
    cfg.kvCacheDtype = trt_edgellm::DataType::kHALF;
    cfg.ropeConfig.type = RopeType::kMRope;
    cfg.kvLayerConfigs = {KVLayerConfig{/*numKVHeads=*/1, /*headDim=*/64}};
    cfg.kvSharingDonors = {-1};
    {
        LayerSpec spec;
        spec.absLayerIdx = 0;
        spec.kv = cfg.kvLayerConfigs[0];
        spec.kvSharingDonor = cfg.kvSharingDonors[0];
        cfg.layers.push_back(spec);
    }

    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    {
        auto resources = makeResources(cfg);
        PipelineIO io = PipelineIO::createForLLM(cfg, stream);
        Tensor residentRope({cfg.recurrentPoolRows, cfg.maxKVCacheCapacity, cfg.rotaryDim}, DeviceType::kCPU,
            trt_edgellm::DataType::kFLOAT, "residentRopeStaging");
        float* const residentRopeData = residentRope.dataPointer<float>();
        for (int32_t row = 0; row < cfg.recurrentPoolRows; ++row)
        {
            for (int32_t position = 0; position < cfg.maxKVCacheCapacity; ++position)
            {
                for (int32_t dim = 0; dim < cfg.rotaryDim; ++dim)
                {
                    residentRopeData[(row * cfg.maxKVCacheCapacity + position) * cfg.rotaryDim + dim]
                        = static_cast<float>(row * 100 + position * 10 + dim);
                }
            }
        }
        ASSERT_EQ(cudaMemcpyAsync(io.mropeCosSin.rawPointer(), residentRope.rawPointer(),
                      residentRope.getMemoryCapacity(), cudaMemcpyHostToDevice, stream),
            cudaSuccess);

        RaggedExecutionBatch batch;
        batch.shape = {/*numSequences=*/2, /*validTokens=*/2, /*physicalTokens=*/2, /*queryWidth=*/1,
            /*numContextSequences=*/0, /*numContextTokens=*/0, /*numLogits=*/2};
        batch.positions = {3, 5};
        batch.queryStartOffsets = {0, 1, 2};
        batch.queryLengths = {1, 1};
        batch.pastLengths = {3, 5};
        batch.attentionSequenceLengths = {4, 6};
        batch.stateIndices = {1, 0};
        batch.logitsIndices = {0, 1};

        prepareRaggedExecutionBindings(io, *resources, cfg, batch, /*kvCacheIndex=*/0, stream);

        Tensor gatheredRope({2, cfg.rotaryDim}, DeviceType::kCPU, trt_edgellm::DataType::kFLOAT, "gatheredRopeStaging");
        ASSERT_EQ(cudaMemcpyAsync(gatheredRope.rawPointer(), io.raggedRopeCosSin.rawPointer(),
                      gatheredRope.getMemoryCapacity(), cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        float const* const gatheredRopeData = gatheredRope.dataPointer<float>();
        for (int32_t dim = 0; dim < cfg.rotaryDim; ++dim)
        {
            EXPECT_EQ(gatheredRopeData[dim], static_cast<float>(130 + dim));
            EXPECT_EQ(gatheredRopeData[cfg.rotaryDim + dim], static_cast<float>(50 + dim));
        }
        EXPECT_EQ(io.raggedKVPageTable.getShape(), Coords({2, 2, computeMaxPagesPerSeq(cfg.maxKVCacheCapacity)}));
        EXPECT_THROW(
            prepareRaggedExecutionBindings(io, *resources, cfg, batch, /*kvCacheIndex=*/1, stream), std::runtime_error);
    }
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(PipelineIOSwaBindingTest, RaggedExecutionBindingsPrepareBoundedSwaAndDualRope)
{
    LLMEngineConfig cfg = makeBindingConfig(/*useSwa=*/true);
    cfg.maxPhysicalTokens = 8;
    cfg.maxNumSequences = 2;
    cfg.recurrentPoolRows = 2;
    cfg.useDualRope = true;
    cfg.slidingRotaryDim = 4;
    cfg.fullRotaryDim = 8;

    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    {
        auto resources = makeResources(cfg);
        PipelineIO io = PipelineIO::createForLLM(cfg, stream);
        KVPageTable* const swaPageTable = resources->getSwaKVPageTable(0);
        ASSERT_NE(swaPageTable, nullptr);
        swaPageTable->setEntry(/*slot=*/0, /*logicalPage=*/0, /*kPageId=*/0);
        swaPageTable->setEntry(/*slot=*/1, /*logicalPage=*/0, /*kPageId=*/1);
        swaPageTable->uploadDirty(stream);

        RaggedExecutionBatch batch;
        batch.shape = {/*numSequences=*/2, /*validTokens=*/3, /*physicalTokens=*/4, /*queryWidth=*/2,
            /*numContextSequences=*/2, /*numContextTokens=*/3, /*numLogits=*/2};
        batch.positions = {4, 5, 7, -1};
        batch.queryStartOffsets = {0, 2, 4};
        batch.queryLengths = {2, 1};
        batch.pastLengths = {4, 7};
        batch.attentionSequenceLengths = {6, 8};
        batch.stateIndices = {1, 0};
        batch.logitsIndices = {1, 2};

        prepareRaggedExecutionBindings(io, *resources, cfg, batch, /*kvCacheIndex=*/0, stream);
        Tensor gatheredSwa({2}, DeviceType::kCPU, trt_edgellm::DataType::kINT32, "gatheredSwaStaging");
        int32_t const maxPagesPerSeq = computeMaxPagesPerSeq(cfg.maxKVCacheCapacity);
        ASSERT_EQ(cudaMemcpyAsync(gatheredSwa.rawPointer(), io.raggedSwaKVPageTable.rawPointer(), sizeof(int32_t),
                      cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(gatheredSwa.dataPointer<int32_t>() + 1,
                      static_cast<int32_t*>(io.raggedSwaKVPageTable.rawPointer()) + 2 * maxPagesPerSeq, sizeof(int32_t),
                      cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_EQ(gatheredSwa.dataPointer<int32_t>()[0], 1);
        EXPECT_EQ(gatheredSwa.dataPointer<int32_t>()[1], 0);
        EXPECT_EQ(io.raggedSwaKVPageTable.getShape(), Coords({2, 2, maxPagesPerSeq}));
        EXPECT_EQ(io.raggedRopeCosSinSliding.getShape(), Coords({4, cfg.slidingRotaryDim}));
        EXPECT_EQ(io.raggedRopeCosSinFull.getShape(), Coords({4, cfg.fullRotaryDim}));
    }
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(PipelineIOSwaBindingTest, VanillaDoesNotAllocateSpeculativeLayoutStorage)
{
    // Given vanilla inference, when allocating PipelineIO, then no speculative layout storage is allocated.
    LLMEngineConfig cfg;
    cfg.hiddenSize = 16;
    cfg.outputVocabSize = 32;
    cfg.maxSupportedBatchSize = 2;
    cfg.maxSupportedInputLength = 4;
    cfg.maxKVCacheCapacity = 8;
    cfg.maxPhysicalTokens = 8;
    cfg.maxNumSequences = 2;
    cfg.recurrentPoolRows = 2;
    cfg.rotaryDim = 8;
    cfg.ropeConfig.type = RopeType::kNoRope;
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    {
        PipelineIO io = PipelineIO::createForLLM(cfg, stream);
        EXPECT_EQ(io.specVerifyLayout.getMemoryCapacity(), 0);
    }
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(PipelineIOSwaBindingTest, TargetAndSharedAssistantBindCurrentPagesWithDifferentPhysicalEnds)
{
    // Given a padded branching proposal whose reservation is larger than its physical width,
    // when current bounded pages are bound, then valid output follows semantic ancestors
    // and ignores unused mask bits. This runtime portion protects the current page bindings and physical ends.
    DeploymentConfig deployment;
    deployment.base = makeBindingConfig(true);
    auto& cfg = deployment.base;
    cfg.maxPhysicalTokens = 80;
    cfg.maxNumSequences = 2;
    cfg.recurrentPoolRows = 2;
    cfg.maxSupportedInputLength = 40;
    cfg.maxSpecVerifyTokens = 40;
    cfg.isSpecDecodeBase = true;
    cfg.specDecodeType = SpecDecodeMode::kGemma4MTP;
    cfg.kvLayerConfigs[1].kvCacheCapacity = 64;
    cfg.kvLayerConfigs[2].kvCacheCapacity = 64;
    deployment.draft = cfg;
    deployment.draft->isSpecDecodeBase = false;
    deployment.draft->hasOwnKVCache = false;
    deployment.draft->sharesTargetKV = true;
    deployment.specConfig = SpecDecodeConfig{};
    deployment.specConfig->maxVerifyTokens = 40;
    deployment.specConfig->verifyTokenCount = 35;
    deployment.specConfig->maxDraftTokens = 34;
    deployment.specConfig->draftSteps = 34;
    deployment.specConfig->baseOutputHiddenDim = 16;

    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreate(&stream));
    {
        auto resources = SharedResources::createForSpecDecode(deployment, 2, {}, stream);
        PipelineIO io = PipelineIO::createForSpecDecode(deployment, 2, stream, false, true);
        auto& table = *resources->getSwaKVPageTable(0);
        Tensor positions({80}, DeviceType::kGPU, trt_edgellm::DataType::kINT32, "verifyPositions");
        Tensor lengths({2}, DeviceType::kGPU, trt_edgellm::DataType::kINT32, "settledLengths");
        Tensor validCounts({2}, DeviceType::kGPU, trt_edgellm::DataType::kINT32, "validTreeNodes");
        Tensor hostInputs({84}, DeviceType::kCPU, trt_edgellm::DataType::kINT32, "bindingInputs");
        int32_t* const inputs = hostInputs.dataPointer<int32_t>();
        std::fill_n(inputs, 82, 255);
        std::fill_n(inputs + 82, 2, 33);
        CUDA_CHECK(
            cudaMemcpyAsync(positions.rawPointer(), inputs, 80 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(
            cudaMemcpyAsync(lengths.rawPointer(), inputs + 80, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            validCounts.rawPointer(), inputs + 82, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        std::vector<ResidentRef> const residents{{1, 1}, {0, 1}};
        RaggedExecutionBatch assistantMetadata;

        auto readBindings = [&](int32_t queryWidth) {
            Tensor host({12}, DeviceType::kCPU, trt_edgellm::DataType::kINT32, "bindingObservation");
            int32_t* const values = host.dataPointer<int32_t>();
            for (int32_t row = 0; row < 2; ++row)
            {
                std::array<int32_t const*, 6> const sources{
                    io.raggedSwaKVPageTable.dataPointer<int32_t>() + 2 * row * table.maxPagesPerSeq() + 1,
                    io.raggedSwaKVPageTable.dataPointer<int32_t>() + (2 * row + 1) * table.maxPagesPerSeq() + 1,
                    io.pastLengths.dataPointer<int32_t>() + row,
                    io.attentionSequenceLengths.dataPointer<int32_t>() + row,
                    io.queryLengths.dataPointer<int32_t>() + row,
                    io.positions.dataPointer<int32_t>() + row * queryWidth};
                for (size_t field = 0; field < sources.size(); ++field)
                {
                    CUDA_CHECK(cudaMemcpyAsync(
                        values + row * 6 + field, sources[field], sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            return std::vector<int32_t>(values, values + 12);
        };
        for (std::array<int32_t, 2> const pages : {std::array<int32_t, 2>{3, 7}, std::array<int32_t, 2>{11, 13}})
        {
            table.setEntry(0, 1, pages[0]);
            table.setEntry(1, 1, pages[1]);
            table.uploadDirty(stream);
            decoder_utils::prepareSpecCacheBindings(io, *resources, cfg, 0, positions, lengths, &validCounts,
                &residents, 2, 35, ExecutionPhase::kSpecTargetVerify, stream);
            EXPECT_EQ(readBindings(35),
                (std::vector<int32_t>{
                    pages[1], pages[1] + 64, 255, 290, 33, 255, pages[0], pages[0] + 64, 255, 290, 33, 255}));
            decoder_utils::prepareSharedTargetCacheBindings(
                io, *resources, cfg, {255, 255}, residents, 2, assistantMetadata, stream);
            EXPECT_EQ(readBindings(1),
                (std::vector<int32_t>{
                    pages[1], pages[1] + 64, 255, 255, 1, 254, pages[0], pages[0] + 64, 255, 255, 1, 254}));
        }
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}

// Given an engine config with a prefill and a decode skip-softmax table, When ragged bindings are prepared for an
// all-decode batch and then for an all-context batch, Then `skip_softmax_prefill_scale` still holds the prefill table
// and `skip_softmax_decode_scale` the decode table, each at the address it was uploaded to (the executor re-reads the
// address every enqueue, so a step must never re-point either tensor).
TEST(PipelineIOSwaBindingTest, SkipSoftmaxTablesStayConstantAcrossRaggedSteps)
{
    LLMEngineConfig cfg = makeBindingConfig(false);
    cfg.maxPhysicalTokens = 8;
    cfg.maxNumSequences = 2;
    cfg.recurrentPoolRows = 2;
    cfg.skipSoftmaxPrefillScaleTable = {{0, 6000}};
    cfg.skipSoftmaxDecodeScaleTable = {{2048, 614}, {4096, 1228}};

    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    {
        auto resources = makeResources(cfg);
        PipelineIO io = PipelineIO::createForLLM(cfg, stream);
        void const* const prefillAddress = io.skipSoftmaxPrefillScale.rawPointer();
        void const* const decodeAddress = io.skipSoftmaxDecodeScale.rawPointer();
        auto readTable = [&](Tensor const& table) {
            std::vector<int32_t> host(static_cast<size_t>(table.getShape().volume()), 0);
            EXPECT_EQ(
                cudaMemcpy(host.data(), table.rawPointer(), host.size() * sizeof(int32_t), cudaMemcpyDeviceToHost),
                cudaSuccess);
            return host;
        };
        auto expectTablesUnchanged = [&]() {
            EXPECT_EQ(io.skipSoftmaxPrefillScale.rawPointer(), prefillAddress);
            EXPECT_EQ(io.skipSoftmaxDecodeScale.rawPointer(), decodeAddress);
            EXPECT_EQ(readTable(io.skipSoftmaxPrefillScale), (std::vector<int32_t>{0, 6000}));
            EXPECT_EQ(readTable(io.skipSoftmaxDecodeScale), (std::vector<int32_t>{2048, 614, 4096, 1228}));
        };
        expectTablesUnchanged();

        RaggedExecutionBatch decodeBatch;
        decodeBatch.shape = {/*numSequences=*/2, /*validTokens=*/2, /*physicalTokens=*/2, /*queryWidth=*/1,
            /*numContextSequences=*/0, /*numContextTokens=*/0, /*numLogits=*/2};
        decodeBatch.positions = {4, 7};
        decodeBatch.queryStartOffsets = {0, 1, 2};
        decodeBatch.queryLengths = {1, 1};
        decodeBatch.pastLengths = {4, 7};
        decodeBatch.attentionSequenceLengths = {5, 8};
        decodeBatch.stateIndices = {1, 0};
        decodeBatch.logitsIndices = {0, 1};
        decodeBatch.sequenceWorks = {SequenceWork::kDecode, SequenceWork::kDecode};
        prepareRaggedExecutionBindings(io, *resources, cfg, decodeBatch, /*kvCacheIndex=*/0, stream);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        expectTablesUnchanged();

        RaggedExecutionBatch contextBatch;
        contextBatch.shape = {/*numSequences=*/2, /*validTokens=*/3, /*physicalTokens=*/4, /*queryWidth=*/2,
            /*numContextSequences=*/2, /*numContextTokens=*/3, /*numLogits=*/2};
        contextBatch.positions = {0, 1, 0, -1};
        contextBatch.queryStartOffsets = {0, 2, 4};
        contextBatch.queryLengths = {2, 1};
        contextBatch.pastLengths = {0, 0};
        contextBatch.attentionSequenceLengths = {2, 1};
        contextBatch.stateIndices = {0, 1};
        contextBatch.logitsIndices = {1, 2};
        contextBatch.sequenceWorks = {SequenceWork::kContext, SequenceWork::kContext};
        prepareRaggedExecutionBindings(io, *resources, cfg, contextBatch, /*kvCacheIndex=*/0, stream);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        expectTablesUnchanged();
    }
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}
