/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "runtime/state/sharedResources.h"

#include "common/bindingNames.h"
#include "common/checkMacros.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace trt_edgellm
{
namespace rt
{

bool needsBaseVerifyIntermediateStates(DeploymentConfig const& bundle)
{
    if (bundle.base.numLinearAttnLayers == 0)
    {
        return false;
    }
    switch (bundle.base.specDecodeType)
    {
    case SpecDecodeMode::kMTP:
    case SpecDecodeMode::kEAGLE:
    case SpecDecodeMode::kDFlash:
    case SpecDecodeMode::kJetSpec:
    case SpecDecodeMode::kDomino:
    case SpecDecodeMode::kDSpark: return true;
    case SpecDecodeMode::kGemma4MTP:
    case SpecDecodeMode::kNONE: return false;
    }
    return false;
}

namespace
{
//! Rows per sequence of the base spec-verify intermediate states: the widest verification the runtime issues.
int32_t baseVerifyIntermediateSeqLen(DeploymentConfig const& bundle)
{
    if (!needsBaseVerifyIntermediateStates(bundle))
    {
        return 0;
    }
    return std::max(bundle.specConfig->jumpVerifyTokenCount, bundle.specConfig->verifyTokenCount);
}

void initializeRopeCaches(SharedResources& resources, LLMEngineConfig const& cfg, cudaStream_t stream)
{
    if (cfg.useDualRope)
    {
        check::check(
            cfg.slidingRopeConfig.type != RopeType::kLongRope && cfg.fullRopeConfig.type != RopeType::kLongRope,
            "LongRope is not supported with dual RoPE bindings");
        resources.ropePool.getOrCreate(cfg.slidingRopeConfig, cfg.slidingRotaryDim, cfg.maxKVCacheCapacity, stream);
        resources.ropePool.getOrCreate(cfg.fullRopeConfig, cfg.fullRotaryDim, cfg.maxKVCacheCapacity, stream);
    }
    else if (cfg.ropeConfig.type != RopeType::kMRope)
    {
        resources.ropePool.getOrCreate(cfg.ropeConfig, cfg.rotaryDim, cfg.maxKVCacheCapacity, stream);
    }
}
} // namespace

void allocateZeroBuffer(SharedResources& res, int64_t bytes)
{
    res.zeroBuffer = Tensor({bytes}, DeviceType::kGPU, trt_edgellm::DataType::kUINT8, "SharedResources::zeroBuffer");
    CUDA_CHECK(cudaMemset(res.zeroBuffer.rawPointer(), 0, res.zeroBuffer.getMemoryCapacity()));
}

//! Build the initial full-capacity identity table. Context reuse may replace rows after admission.
std::unique_ptr<KVPageTable> makeIdentityPageTable(KVCacheManager const& kv, cudaStream_t stream)
{
    auto table = std::make_unique<KVPageTable>(
        kv.getConfig().maxBatchSize, computeMaxPagesPerSeq(kv.getConfig().maxSequenceLength), kv.numPages());
    table->setIdentity();
    table->upload(stream);
    return table;
}

//! Build an independent sparse SWA table with full logical width and the SWA pool's bounded ID space.
std::unique_ptr<KVPageTable> makeSwaPageTable(KVCacheManager const& kv, cudaStream_t stream)
{
    if (!kv.hasReducedKVCache())
    {
        return nullptr;
    }

    int32_t swaNumPages = 0;
    for (int32_t layerIdx = 0; layerIdx < kv.numLayers(); ++layerIdx)
    {
        if (isReducedKvCacheCapacity(kv.getLayerConfig(layerIdx).kvCacheCapacity, kv.getConfig().maxSequenceLength))
        {
            swaNumPages = kv.numPages(layerIdx);
            break;
        }
    }
    check::check(swaNumPages > 0, "SharedResources: reduced KV manager has no SWA pool.");

    auto table = std::make_unique<KVPageTable>(kv.getConfig().maxBatchSize,
        computeMaxPagesPerSeq(kv.getConfig().maxSequenceLength), swaNumPages, KVPageTable::Mode::kSparseWindow);
    // Leave logical entries unused until the runtime SWA cache manager admits a request.
    table->upload(stream);
    return table;
}

void appendPageTables(SharedResources& resources, KVCacheManager const& kv, cudaStream_t stream)
{
    resources.kvPageTables.push_back(makeIdentityPageTable(kv, stream));
    resources.swaKVPageTables.push_back(makeSwaPageTable(kv, stream));
}

bool hasReducedKVLayer(LLMEngineConfig const& cfg)
{
    return std::any_of(cfg.kvLayerConfigs.begin(), cfg.kvLayerConfigs.end(), [&](KVLayerConfig const& layerConfig) {
        return isReducedKvCacheCapacity(layerConfig.kvCacheCapacity, cfg.maxKVCacheCapacity);
    });
}

//! The Qwen4-Exp n-gram injection's dilated convolution keeps one state per injected layer. It is
//! an auxiliary state rather than a recurrent-layer one because ple_layer_ids may name a layer of
//! any type, and because the injected layer usually already has a mixer state of its own.
std::vector<rt::HybridCacheManager::AuxConvStateConfig> makeNgramConvStates(LLMEngineConfig const& cfg)
{
    std::vector<rt::HybridCacheManager::AuxConvStateConfig> states;
    states.reserve(cfg.ngramLayers.size());
    for (int32_t layer : cfg.ngramLayers)
    {
        states.push_back({/*.absLayerIdx=*/layer,
            /*.stateIdx=*/binding_names::kNgramConvStateIdx,
            /*.convDim=*/cfg.ngramConvDim,
            /*.convWidth=*/cfg.ngramConvStateLen(),
            /*.dataType=*/cfg.ngramConvStateDtype});
    }
    return states;
}

//! One flag per decoder layer, in absolute order: true where the layer attends. Dense over every
//! layer so the index is the true absolute layer index the engine binds recurrent state by; a
//! standalone MLP/MoE layer records false here and false in `makeLayerIsRecurrent`.
std::vector<bool> makeLayerIsAttention(LLMEngineConfig const& cfg)
{
    std::vector<bool> flags;
    flags.reserve(cfg.layers.size());
    for (LayerSpec const& spec : cfg.layers)
    {
        flags.push_back(spec.isAttention());
    }
    return flags;
}

//! Companion to `makeLayerIsAttention`: true where a non-attention layer carries recurrent mixer
//! state, false for attention and for layers with no mixer state (standalone MLP/MoE, or an
//! n-gram-only injection whose aux conv rides a separate pool). Keyed by the same dense absolute
//! index so a ternary stack (attention + recurrent + empty) routes each kind to its true layer.
std::vector<bool> makeLayerIsRecurrent(LLMEngineConfig const& cfg)
{
    std::vector<bool> flags;
    flags.reserve(cfg.layers.size());
    for (LayerSpec const& spec : cfg.layers)
    {
        flags.push_back(spec.isRecurrent());
    }
    return flags;
}

std::unique_ptr<SharedResources> SharedResources::createForLLM(
    LLMEngineConfig const& cfg, std::unordered_map<std::string, std::string> const& loraWeightsMap, cudaStream_t stream)
{
    auto resources = std::make_unique<SharedResources>();

    // Hybrid cache manager (attention KV + Mamba recurrent + conv states).
    // KVLayerConfig list is sized and populated by parseEngineConfig; its length
    // equals the attention-layer count and is indexed by LOCAL attention index.
    rt::KVCacheManager::Config kvCfg{
        /*.numAttentionLayers=*/static_cast<int32_t>(cfg.kvLayerConfigs.size()),
        /*.maxBatchSize=*/cfg.maxSupportedBatchSize,
        /*.maxSequenceLength=*/cfg.maxKVCacheCapacity,
        /*.layerConfigs=*/cfg.kvLayerConfigs,
        /*.kvCacheType=*/cfg.kvCacheDtype,
        /*.numPages=*/cfg.kvPoolPages,
        /*.numSwaPages=*/cfg.numSwaPages,
        /*.useBoundedSwaKVCache=*/cfg.usesBoundedSwaKVCache(),
    };
    rt::RecurrentCommitPolicy::Config recurrentCfg{
        /*.numRecurrentLayers=*/cfg.numLinearAttnLayers,
        /*.maxBatchSize=*/cfg.maxSupportedBatchSize,
        /*.recurrentStateNumHeads=*/cfg.recurrentStateNumHeads,
        /*.recurrentStateHeadDim=*/cfg.recurrentStateHeadDim,
        /*.recurrentStateSize=*/cfg.recurrentStateSize,
        /*.convDim=*/cfg.convDim,
        /*.convKernel=*/cfg.convKernel,
        /*.maxIntermediateSeqLen=*/0,
        /*.recurrentStateType=*/cfg.recurrentStateDtype,
        /*.convStateType=*/cfg.convStateDtype,
        /*.recurrentStateNumGroups=*/cfg.recurrentStateNumGroups,
    };
    rt::HybridCacheManager::Config hybridCfg{
        /*.layerIsAttention=*/makeLayerIsAttention(cfg),
        /*.layerIsRecurrent=*/makeLayerIsRecurrent(cfg),
        /*.kvConfig=*/std::move(kvCfg),
        /*.recurrentConfig=*/std::move(recurrentCfg),
        /*.maxBatchSize=*/cfg.maxSupportedBatchSize,
        /*.auxConvStateConfigs=*/makeNgramConvStates(cfg),
        /*.requiresTargetTreeCommit=*/false,
        /*.kvSharingDonors=*/{},
        /*.fixedStateSpecs=*/cfg.convOnlyStateSpecs,
    };
    resources->cacheManagers.push_back(std::make_unique<HybridCacheManager>(hybridCfg, stream));
    appendPageTables(*resources, resources->cacheManagers.back()->getKVCacheManager(), stream);

    initializeRopeCaches(*resources, cfg, stream);

    // LoRA
    if (cfg.maxSupportedLoraRank > 0)
    {
        resources->loraManager = std::make_unique<LoRAManager>();
        for (auto const& [loraWeightsName, loraWeightsPath] : loraWeightsMap)
        {
            if (loraWeightsPath.empty())
            {
                continue;
            }
            resources->loraManager->loadWeights(loraWeightsName, loraWeightsPath, stream);
        }
    }

    // Externalized model weights are immutable base-engine inputs. The manager
    // is constructed here, but file loading and engine validation are deferred
    // to runtime initialization with the loaded EngineExecutor.
    resources->externalWeightManager = std::make_unique<ExternalWeightManager>();

    // Zero buffer — sized to the largest shape any consumer binds:
    //  * deepstack_embeds_* during non-prefill phases
    //    (batch × seqLen × hiddenSize HALF; seqLen = maxSpecVerifyTokens for SpecDecode, else 1)
    //  * attention mask / pos ids on paths that still need a dummy bind
    //  * LoRA dummy weights on resetWeights paths
    // kvcache_start_index is now a registry-bound tensor and does not need a dummy.
    {
        int64_t const maxBatch = cfg.maxSupportedBatchSize;
        int64_t const deepstackSeqLen = cfg.isSpecDecodeBase ? std::max(cfg.maxSpecVerifyTokens, 1) : 1;
        int64_t deepstackSize = 0;
        if (!cfg.isDiffusionBackbone && cfg.numDeepstackFeatures > 0)
        {
            deepstackSize = maxBatch * deepstackSeqLen * cfg.hiddenSize * static_cast<int64_t>(sizeof(uint16_t));
        }
        int64_t const zeroBufferBytes = std::max(deepstackSize, static_cast<int64_t>(256));
        allocateZeroBuffer(*resources, zeroBufferBytes);
    }
    if (cfg.supportsBoundedSwaKVCache())
    {
        resources->swaKVCacheMode
            = Tensor({1}, DeviceType::kGPU, trt_edgellm::DataType::kINT32, "SharedResources::swaKVCacheMode");
    }

    return resources;
}

std::unique_ptr<SharedResources> SharedResources::createForSpecDecode(DeploymentConfig const& bundle,
    int32_t maxRuntimeBatchSize, std::unordered_map<std::string, std::string> const& loraWeightsMap,
    cudaStream_t stream)
{
    check::check(
        bundle.draft.has_value(), "SharedResources::createForSpecDecode requires DeploymentConfig.draft to be set");
    check::check(bundle.specConfig.has_value(),
        "SharedResources::createForSpecDecode requires DeploymentConfig.specConfig to be set");
    check::check(bundle.draft->sharesTargetKV || !hasReducedKVLayer(*bundle.draft),
        "Independent speculative drafts require full-capacity KV storage.");

    auto resources = std::make_unique<SharedResources>();

    int32_t const maxDraftTokens = bundle.specConfig->maxDraftTokens;

    // Base hybrid cache manager (index 0). Verification writes recurrent replay stashes
    // and conv snapshots; commit applies only the accepted path to persistent state pools.
    {
        int32_t const baseMaxIntermediateSeqLen = baseVerifyIntermediateSeqLen(bundle);
        rt::KVCacheManager::Config kvCfg{
            /*.numAttentionLayers=*/static_cast<int32_t>(bundle.base.kvLayerConfigs.size()),
            /*.maxBatchSize=*/bundle.base.maxSupportedBatchSize,
            /*.maxSequenceLength=*/bundle.base.maxKVCacheCapacity,
            /*.layerConfigs=*/bundle.base.kvLayerConfigs,
            /*.kvCacheType=*/bundle.base.kvCacheDtype,
            /*.numPages=*/bundle.base.kvPoolPages,
            /*.numSwaPages=*/bundle.base.numSwaPages,
            /*.useBoundedSwaKVCache=*/bundle.base.usesBoundedSwaKVCache(),
            /*.maxAppendTokens=*/bundle.base.maxSpecVerifyTokens,
            /*.publicationLag=*/bundle.base.maxSpecVerifyTokens,
        };
        rt::RecurrentCommitPolicy::Config recurrentCfg{
            /*.numRecurrentLayers=*/bundle.base.numLinearAttnLayers,
            /*.maxBatchSize=*/bundle.base.maxSupportedBatchSize,
            /*.recurrentStateNumHeads=*/bundle.base.recurrentStateNumHeads,
            /*.recurrentStateHeadDim=*/bundle.base.recurrentStateHeadDim,
            /*.recurrentStateSize=*/bundle.base.recurrentStateSize,
            /*.convDim=*/bundle.base.convDim,
            /*.convKernel=*/bundle.base.convKernel,
            /*.maxIntermediateSeqLen=*/baseMaxIntermediateSeqLen,
            /*.recurrentStateType=*/bundle.base.recurrentStateDtype,
            /*.convStateType=*/bundle.base.convStateDtype,
            /*.recurrentStateNumGroups=*/bundle.base.recurrentStateNumGroups,
        };
        rt::HybridCacheManager::Config hybridCfg{
            /*.layerIsAttention=*/makeLayerIsAttention(bundle.base),
            /*.layerIsRecurrent=*/makeLayerIsRecurrent(bundle.base),
            /*.kvConfig=*/std::move(kvCfg),
            /*.recurrentConfig=*/std::move(recurrentCfg),
            /*.maxBatchSize=*/bundle.base.maxSupportedBatchSize,
            /*.auxConvStateConfigs=*/makeNgramConvStates(bundle.base),
            /*.requiresTargetTreeCommit=*/bundle.specConfig->verifyLayout == SpecVerifyLayout::kTree
                || (bundle.base.specDecodeType == SpecDecodeMode::kEAGLE && bundle.specConfig->maxJumpTokens > 0),
            /*.kvSharingDonors=*/bundle.base.kvSharingDonors,
        };
        resources->cacheManagers.push_back(std::make_unique<HybridCacheManager>(hybridCfg, stream));
        appendPageTables(*resources, resources->cacheManagers.back()->getKVCacheManager(), stream);
    }

    // Draft hybrid cache manager (index 1). Gemma4 MTP assistant reads the
    // base/target KV cache directly and must not allocate a draft-owned cache.
    if (bundle.specDecodeMode() == SpecDecodeMode::kGemma4MTP)
    {
        check::check(bundle.draft->sharesTargetKV && !bundle.draft->hasOwnKVCache,
            "Gemma4 MTP assistant must share target KV and must not own a draft KV cache.");
    }
    else
    {
        rt::KVCacheManager::Config kvCfg{
            /*.numAttentionLayers=*/static_cast<int32_t>(bundle.draft->kvLayerConfigs.size()),
            /*.maxBatchSize=*/bundle.draft->maxSupportedBatchSize,
            /*.maxSequenceLength=*/bundle.draft->maxKVCacheCapacity,
            /*.layerConfigs=*/bundle.draft->kvLayerConfigs,
            /*.kvCacheType=*/bundle.draft->kvCacheDtype,
            /*.numPages=*/bundle.draft->kvPoolPages,
            /*.numSwaPages=*/bundle.draft->numSwaPages,
            /*.useBoundedSwaKVCache=*/bundle.draft->usesBoundedSwaKVCache(),
        };
        rt::RecurrentCommitPolicy::Config recurrentCfg{
            /*.numRecurrentLayers=*/0,
            /*.maxBatchSize=*/bundle.draft->maxSupportedBatchSize,
            /*.recurrentStateNumHeads=*/0,
            /*.recurrentStateHeadDim=*/0,
            /*.recurrentStateSize=*/0,
            /*.convDim=*/0,
            /*.convKernel=*/0,
            /*.maxIntermediateSeqLen=*/0,
            /*.recurrentStateType=*/trt_edgellm::DataType::kHALF,
            /*.convStateType=*/trt_edgellm::DataType::kHALF,
        };
        rt::HybridCacheManager::Config hybridCfg{
            /*.layerIsAttention=*/makeLayerIsAttention(*bundle.draft),
            /*.layerIsRecurrent=*/makeLayerIsRecurrent(*bundle.draft),
            /*.kvConfig=*/std::move(kvCfg),
            /*.recurrentConfig=*/std::move(recurrentCfg),
            /*.maxBatchSize=*/bundle.draft->maxSupportedBatchSize,
            /*.auxConvStateConfigs=*/makeNgramConvStates(*bundle.draft),
        };
        resources->cacheManagers.push_back(std::make_unique<HybridCacheManager>(hybridCfg, stream));
        appendPageTables(*resources, resources->cacheManagers.back()->getKVCacheManager(), stream);
    }

    initializeRopeCaches(*resources, bundle.base, stream);
    initializeRopeCaches(*resources, *bundle.draft, stream);

    // LoRA
    if (bundle.base.maxSupportedLoraRank > 0)
    {
        resources->loraManager = std::make_unique<LoRAManager>();
        for (auto const& [loraWeightsName, loraWeightsPath] : loraWeightsMap)
        {
            if (loraWeightsPath.empty())
            {
                continue;
            }
            resources->loraManager->loadWeights(loraWeightsName, loraWeightsPath, stream);
        }
    }

    // Externalized model weights currently apply to the base engine only.
    // The manager is constructed here, but file loading and engine validation
    // are deferred to runtime initialization with the loaded EngineExecutor.
    resources->externalWeightManager = std::make_unique<ExternalWeightManager>();

    // Zero buffer — sized to the largest shape any consumer binds:
    //  * deepstack_embeds_* during non-prefill phases
    //    (maxRuntimeBatchSize × jumpVerifyTokenCount × hiddenSize HALF)
    //  * attention_pos_id dummy shapes during vanilla fallback on a SpecDecode runtime
    {
        int64_t const maxBatch = maxRuntimeBatchSize;
        int64_t const verifySeqLen = bundle.specConfig->jumpVerifyTokenCount;
        int64_t deepstackSize = 0;
        if (!bundle.base.isDiffusionBackbone && bundle.base.numDeepstackFeatures > 0)
        {
            deepstackSize = maxBatch * verifySeqLen * bundle.base.hiddenSize * static_cast<int64_t>(sizeof(uint16_t));
        }
        int64_t const attnPosIdSize = maxBatch * std::max(maxDraftTokens, 1) * static_cast<int64_t>(sizeof(int32_t));
        int64_t const zeroBufferBytes = std::max({deepstackSize, attnPosIdSize, static_cast<int64_t>(256)});
        allocateZeroBuffer(*resources, zeroBufferBytes);
    }

    if (bundle.base.supportsBoundedSwaKVCache())
    {
        resources->swaKVCacheMode
            = Tensor({1}, DeviceType::kGPU, trt_edgellm::DataType::kINT32, "SharedResources::swaKVCacheMode");
    }
    return resources;
}

} // namespace rt
} // namespace trt_edgellm
