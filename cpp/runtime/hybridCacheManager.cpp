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

#include "runtime/hybridCacheManager.h"
#include "common/checkMacros.h"
#include "common/cudaMacros.h"
#include "common/logger.h"
#include "common/pagedKvTypes.h"
#include "kernels/kvCacheUtilKernels/kvCacheUtilsKernels.h"
#include "kernels/speculative/batchEvictKernels.h"
#include "kernels/speculative/mtpStateScatterKernels.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <iterator>
#include <unordered_map>

namespace trt_edgellm
{
namespace rt
{

namespace
{
//! A non-attention layer carries recurrent state unless `layerIsRecurrent` explicitly marks it a
//! standalone MLP/MoE layer. An empty `layerIsRecurrent` means every non-attention layer is
//! recurrent, which keeps a binary attention/recurrent config (no third layer kind) valid.
bool isRecurrentAt(HybridCacheManager::Config const& config, size_t absLayerIdx)
{
    if (config.layerIsAttention[absLayerIdx])
    {
        return false;
    }
    return config.layerIsRecurrent.empty() || config.layerIsRecurrent[absLayerIdx];
}
} // namespace

HybridCacheManager::HybridCacheManager(Config const& config, cudaStream_t stream)
    : mConfig(config)
{
    int32_t const totalLayers = static_cast<int32_t>(mConfig.layerIsAttention.size());
    check::check(totalLayers > 0, "HybridCacheManager: layerIsAttention must not be empty.");
    check::check(mConfig.maxBatchSize > 0, "HybridCacheManager: maxBatchSize must be positive.");
    check::check(mConfig.layerIsRecurrent.empty() || mConfig.layerIsRecurrent.size() == mConfig.layerIsAttention.size(),
        "HybridCacheManager: layerIsRecurrent, when present, must match layerIsAttention in length.");

    // Build the attention routing table: absolute layer index -> local KV index. Recurrent layers
    // resolve by {kind, absLayerIdx} through the live store's specs, so they need no local map.
    mAbsToKVIndex.resize(totalLayers, -1);

    int32_t kvLocalIdx = 0;
    int32_t mambaLocalIdx = 0;
    for (int32_t i = 0; i < totalLayers; ++i)
    {
        if (mConfig.layerIsAttention[i])
        {
            mAbsToKVIndex[i] = kvLocalIdx++;
        }
        else if (isRecurrentAt(mConfig, static_cast<size_t>(i)))
        {
            ++mambaLocalIdx;
        }
        // A standalone MLP/MoE layer owns neither a KV pool nor a recurrent slot: it keeps its dense
        // absolute slot in the routing vector but advances no local sub-manager index.
    }

    // Validate that local counts match sub-manager configs.
    check::check(kvLocalIdx == mConfig.kvConfig.numAttentionLayers,
        "HybridCacheManager: number of attention layers in layerIsAttention (" + std::to_string(kvLocalIdx)
            + ") must equal kvConfig.numAttentionLayers (" + std::to_string(mConfig.kvConfig.numAttentionLayers)
            + ").");
    check::check(mambaLocalIdx == mConfig.recurrentConfig.numRecurrentLayers,
        "HybridCacheManager: number of recurrent layers in layerIsAttention (" + std::to_string(mambaLocalIdx)
            + ") must equal recurrentConfig.numRecurrentLayers ("
            + std::to_string(mConfig.recurrentConfig.numRecurrentLayers) + ").");

    check::check(mConfig.fixedStateSpecs.empty()
            || (mConfig.recurrentConfig.numRecurrentLayers == 0 && mConfig.auxConvStateConfigs.empty()),
        "Combining standalone fixed-size states with recurrent or auxiliary state is not currently supported");
    for (StateSpec const& spec : mConfig.fixedStateSpecs)
    {
        check::check(spec.kind == StateKind::kConv && spec.absLayerIdx >= 0 && spec.absLayerIdx < totalLayers
                && !mConfig.layerIsAttention[spec.absLayerIdx]
                && !isRecurrentAt(mConfig, static_cast<size_t>(spec.absLayerIdx)),
            "Standalone convolution storage must name a convolution-only layer");
    }

    for (AuxConvStateConfig const& stateConfig : mConfig.auxConvStateConfigs)
    {
        check::check(stateConfig.absLayerIdx >= 0 && stateConfig.absLayerIdx < totalLayers,
            "HybridCacheManager: auxiliary conv state names layer " + std::to_string(stateConfig.absLayerIdx)
                + ", which is outside a " + std::to_string(totalLayers) + "-layer stack.");
        check::check(stateConfig.stateIdx > 0,
            "HybridCacheManager: auxiliary conv state index must be above 0, which "
            "belongs to the layer's own mixer.");
        check::check(stateConfig.convDim > 0 && stateConfig.convWidth > 0,
            "HybridCacheManager: auxiliary conv state must have positive dimensions.");
    }

    // Construct the attention sub-manager and the one live store backing every fixed-size state slot.
    mKVCache = KVCacheManager(mConfig.kvConfig, stream);
    mFixedStates = FixedSizeStateManager(fixedStateSpecs(mConfig), mConfig.maxBatchSize, "HybridCacheManager", stream);

    // The commit policy reads the live mixer and conv slabs the store owns through non-owning views,
    // so its commit bundles address live data. The mixer kind selects the commit math, so it is
    // derived once from the recurrent geometry.
    StateKind const mixerKind
        = mConfig.recurrentConfig.recurrentStateNumGroups > 0 ? StateKind::kMamba2 : StateKind::kGdn;
    mLiveRecurrentViews.reserve(mConfig.recurrentConfig.numRecurrentLayers);
    mLiveConvViews.reserve(mConfig.recurrentConfig.numRecurrentLayers);
    for (int32_t absLayerIdx = 0; absLayerIdx < totalLayers; ++absLayerIdx)
    {
        if (!isRecurrentAt(mConfig, static_cast<size_t>(absLayerIdx)))
        {
            continue;
        }
        rt::Tensor& mixerSlab = mFixedStates.state(mFixedStates.findState(mixerKind, absLayerIdx));
        rt::Tensor& convSlab = mFixedStates.state(mFixedStates.findState(StateKind::kConv, absLayerIdx));
        mLiveRecurrentViews.emplace_back(mixerSlab.rawPointer(), mixerSlab.getShape(), DeviceType::kGPU,
            mixerSlab.getDataType(), "HybridCacheManager::liveRecurrentView_" + std::to_string(absLayerIdx));
        mLiveConvViews.emplace_back(convSlab.rawPointer(), convSlab.getShape(), DeviceType::kGPU,
            convSlab.getDataType(), "HybridCacheManager::liveConvView_" + std::to_string(absLayerIdx));
    }

    // Always present so commit call sites dispatch unconditionally; an attention-only model yields a
    // no-op policy (zero recurrent layers ⇒ empty side buffers ⇒ every commit early-returns).
    mRecurrentCommitPolicy
        = makeRecurrentCommitPolicy(mixerKind, mConfig.recurrentConfig, mLiveRecurrentViews, mLiveConvViews, stream);

    // Allocate shared device KV cache lengths tensor (zero-initialised).
    mDeviceKVCacheLengths = rt::Tensor(
        {mConfig.maxBatchSize}, DeviceType::kGPU, DataType::kINT32, "HybridCacheManager::mDeviceKVCacheLengths");
    CUDA_CHECK(
        cudaMemsetAsync(mDeviceKVCacheLengths.rawPointer(), 0, mDeviceKVCacheLengths.getMemoryCapacity(), stream));

    // One snapshot per verified token, committed after acceptance like the GDN conv state; the two
    // share the switch that turns them on. The committed live aux conv slab is owned by the store, so
    // the scatter reads it through getAuxConvState rather than a private slab.
    // TODO: the registry declares these bindings from the spec mode alone, so a GDN-free n-gram base
    // would allocate nothing here and fail at the first verify; move both under one commit policy.
    int32_t const intermediateSeqLen = mConfig.recurrentConfig.maxIntermediateSeqLen;
    if (!mConfig.auxConvStateConfigs.empty() && intermediateSeqLen > 0)
    {
        std::vector<kernel::MtpLayerInfo> auxInfos(mConfig.auxConvStateConfigs.size());
        for (size_t i = 0; i < mConfig.auxConvStateConfigs.size(); ++i)
        {
            auto const& stateConfig = mConfig.auxConvStateConfigs[i];
            check::check(stateConfig.dataType == DataType::kHALF,
                "HybridCacheManager: the auxiliary conv state scatter supports FP16 states only.");
            check::check(stateConfig.convDim == mConfig.auxConvStateConfigs[0].convDim
                    && stateConfig.convWidth == mConfig.auxConvStateConfigs[0].convWidth,
                "HybridCacheManager: auxiliary conv states must share one geometry to be scattered together.");
            mIntermediateAuxConvStates.emplace_back(
                Coords{mConfig.maxBatchSize, intermediateSeqLen, stateConfig.convDim, stateConfig.convWidth},
                DeviceType::kGPU, stateConfig.dataType,
                "HybridCacheManager::mIntermediateAuxConvStates" + std::to_string(i));
            CUDA_CHECK(cudaMemsetAsync(mIntermediateAuxConvStates.back().rawPointer(), 0,
                mIntermediateAuxConvStates.back().getMemoryCapacity(), stream));
            auxInfos[i] = {nullptr, nullptr, getAuxConvState(static_cast<int32_t>(i)).rawPointer(),
                mIntermediateAuxConvStates.back().rawPointer()};
        }
        size_t const infoBytes = auxInfos.size() * sizeof(kernel::MtpLayerInfo);
        mDeviceAuxMtpLayerInfos = rt::Tensor({static_cast<int64_t>(infoBytes)}, DeviceType::kGPU, DataType::kINT8,
            "HybridCacheManager::auxMtpLayerInfos");
        CUDA_CHECK(cudaMemcpyAsync(
            mDeviceAuxMtpLayerInfos.rawPointer(), auxInfos.data(), infoBytes, cudaMemcpyHostToDevice, stream));
        // Sync before auxInfos goes out of scope.
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Pre-build per-headDim groups for batched kernel launches.
    if (mKVCache.numLayers() > 0)
    {
        // Group KV layers by headDim, preserving insertion order via an auxiliary vector.
        std::unordered_map<int32_t, size_t> headDimToGroupIdx;
        for (int32_t i = 0; i < mKVCache.numLayers(); ++i)
        {
            auto const& lc = mKVCache.getLayerConfig(i);
            if (mKVCache.hasReducedKVCache()
                && isReducedKvCacheCapacity(lc.kvCacheCapacity, mConfig.kvConfig.maxSequenceLength))
            {
                continue;
            }
            auto it = headDimToGroupIdx.find(lc.headDim);
            if (it == headDimToGroupIdx.end())
            {
                headDimToGroupIdx[lc.headDim] = mHeadDimGroups.size();
                // Positional init to satisfy -Werror=missing-field-initializers; order matches
                // the HeadDimGroup field declaration in hybridCacheManager.h.
                mHeadDimGroups.push_back(HeadDimGroup{lc.headDim, 0, 0, {}, {}, {}, {}});
            }
            size_t const gIdx = headDimToGroupIdx[lc.headDim];
            auto& group = mHeadDimGroups[gIdx];
            group.localKVIndices.push_back(i);
            group.maxKVHeads = std::max(group.maxKVHeads, lc.numKVHeads);
            group.numLayers++;

            // Dense batched-copy operations only include full-capacity layers.
            kernel::KVLayerInfo info{};
            info.data = mKVCache.kPoolPtr(i);
            info.numKVHeads = lc.numKVHeads;
            info.maxSeqLen = mKVCache.maxCapPadded(i);
            group.hostInfos.push_back(info);
        }

        // Upload each group's layer info array to the device and pre-allocate a scratch buffer
        // for save/restore operations (avoids per-call cudaMalloc/cudaFree synchronisation).
        for (auto& group : mHeadDimGroups)
        {
            size_t const infoBytes = group.hostInfos.size() * sizeof(kernel::KVLayerInfo);
            group.deviceLayerInfos = rt::Tensor({static_cast<int64_t>(infoBytes)}, DeviceType::kGPU, DataType::kINT8,
                "HybridCacheManager::headDimGroup_" + std::to_string(group.headDim));
            CUDA_CHECK(cudaMemcpyAsync(group.deviceLayerInfos.rawPointer(), group.hostInfos.data(), infoBytes,
                cudaMemcpyHostToDevice, stream));

            group.deviceScratchInfos = rt::Tensor({static_cast<int64_t>(infoBytes)}, DeviceType::kGPU, DataType::kINT8,
                "HybridCacheManager::scratchInfos_" + std::to_string(group.headDim));
        }
    }

    if (mConfig.requiresTargetTreeCommit)
    {
        std::vector<std::vector<kernel::KVLayerInfo>> infos;
        for (size_t absolute = 0; absolute < mAbsToKVIndex.size(); ++absolute)
        {
            int32_t const local = mAbsToKVIndex[absolute];
            if (local < 0
                || (static_cast<size_t>(local) < mConfig.kvSharingDonors.size() && mConfig.kvSharingDonors[local] >= 0))
            {
                continue;
            }
            auto const metadata = mKVCache.getLayerStorageMetadata(local);
            auto group = std::find_if(mTreeKVCommitGroups.begin(), mTreeKVCommitGroups.end(), [&](auto const& item) {
                return item.storage == metadata.kind && item.headDim == metadata.headDim
                    && item.numPages == metadata.physicalPages;
            });
            if (group == mTreeKVCommitGroups.end())
            {
                mTreeKVCommitGroups.push_back(
                    TreeKVCommitGroup{metadata.kind, metadata.headDim, 0, metadata.physicalPages, 0, {}, {}});
                infos.emplace_back();
                group = std::prev(mTreeKVCommitGroups.end());
            }
            size_t const index = static_cast<size_t>(group - mTreeKVCommitGroups.begin());
            infos[index].push_back({mKVCache.kPoolPtr(local), metadata.numKVHeads, mKVCache.maxCapPadded()});
            group->maxKVHeads = std::max(group->maxKVHeads, metadata.numKVHeads);
            ++group->numLayers;
        }
        for (size_t index = 0; index < mTreeKVCommitGroups.size(); ++index)
        {
            auto& group = mTreeKVCommitGroups[index];
            int64_t const bytes = static_cast<int64_t>(infos[index].size() * sizeof(kernel::KVLayerInfo));
            group.hostLayerInfos = Tensor({bytes}, DeviceType::kCPU, DataType::kINT8, "TreeKVCommit::hostInfos");
            group.deviceLayerInfos = Tensor({bytes}, DeviceType::kGPU, DataType::kINT8, "TreeKVCommit::deviceInfos");
            std::memcpy(group.hostLayerInfos.rawPointer(), infos[index].data(), static_cast<size_t>(bytes));
            CUDA_CHECK(cudaMemcpyAsync(group.deviceLayerInfos.rawPointer(), group.hostLayerInfos.rawPointer(),
                static_cast<size_t>(bytes), cudaMemcpyHostToDevice, stream));
        }
    }

    LOG_DEBUG("HybridCacheManager: totalLayers=%d, kvLayers=%d, mambaLayers=%d, maxBatchSize=%d, headDimGroups=%zu",
        totalLayers, kvLocalIdx, mambaLocalIdx, mConfig.maxBatchSize, mHeadDimGroups.size());
}

HybridCacheManager::~HybridCacheManager() noexcept {}

// ------------------------------------------------------------------
// Routing by absolute layer index
// ------------------------------------------------------------------

bool HybridCacheManager::isAttentionLayer(int32_t absLayerIdx) const
{
    check::check(absLayerIdx >= 0 && absLayerIdx < static_cast<int32_t>(mConfig.layerIsAttention.size()),
        "isAttentionLayer: absLayerIdx " + std::to_string(absLayerIdx) + " out of range.");
    return mConfig.layerIsAttention[absLayerIdx];
}

bool HybridCacheManager::isRecurrentLayer(int32_t absLayerIdx) const
{
    check::check(absLayerIdx >= 0 && absLayerIdx < static_cast<int32_t>(mConfig.layerIsAttention.size()),
        "isRecurrentLayer: absLayerIdx " + std::to_string(absLayerIdx) + " out of range.");
    return isRecurrentAt(mConfig, static_cast<size_t>(absLayerIdx));
}

rt::Tensor& HybridCacheManager::getCombinedKVCache(int32_t absLayerIdx)
{
    check::check(absLayerIdx >= 0 && absLayerIdx < static_cast<int32_t>(mAbsToKVIndex.size()),
        "getCombinedKVCache: absLayerIdx " + std::to_string(absLayerIdx) + " out of range.");
    int32_t const localIdx = mAbsToKVIndex[absLayerIdx];
    check::check(
        localIdx >= 0, "getCombinedKVCache: layer " + std::to_string(absLayerIdx) + " is not an attention layer.");
    return mKVCache.getCombinedKVCache(localIdx);
}

rt::Tensor const& HybridCacheManager::getCombinedKVCache(int32_t absLayerIdx) const
{
    check::check(absLayerIdx >= 0 && absLayerIdx < static_cast<int32_t>(mAbsToKVIndex.size()),
        "getCombinedKVCache: absLayerIdx " + std::to_string(absLayerIdx) + " out of range.");
    int32_t const localIdx = mAbsToKVIndex[absLayerIdx];
    check::check(
        localIdx >= 0, "getCombinedKVCache: layer " + std::to_string(absLayerIdx) + " is not an attention layer.");
    return mKVCache.getCombinedKVCache(localIdx);
}

std::pair<rt::Tensor, rt::Tensor> HybridCacheManager::getSeparateKVCache(int32_t absLayerIdx)
{
    check::check(absLayerIdx >= 0 && absLayerIdx < static_cast<int32_t>(mAbsToKVIndex.size()),
        "getSeparateKVCache: absLayerIdx " + std::to_string(absLayerIdx) + " out of range.");
    int32_t const localIdx = mAbsToKVIndex[absLayerIdx];
    check::check(
        localIdx >= 0, "getSeparateKVCache: layer " + std::to_string(absLayerIdx) + " is not an attention layer.");
    return mKVCache.getSeparateKVCache(localIdx);
}

KVLayerStorageMetadata HybridCacheManager::getKVLayerStorageMetadata(int32_t absLayerIdx) const
{
    check::check(absLayerIdx >= 0 && absLayerIdx < static_cast<int32_t>(mAbsToKVIndex.size()),
        "getKVLayerStorageMetadata: absolute layer index is out of range.");
    int32_t const localIdx = mAbsToKVIndex[absLayerIdx];
    check::check(localIdx >= 0, "getKVLayerStorageMetadata: layer is not an attention layer.");
    return mKVCache.getLayerStorageMetadata(localIdx);
}

rt::Tensor& HybridCacheManager::getRecurrentState(int32_t absLayerIdx)
{
    check::check(absLayerIdx >= 0 && absLayerIdx < numLayers(),
        "getRecurrentState: absLayerIdx " + std::to_string(absLayerIdx) + " out of range.");
    StateKind const mixerKind
        = mConfig.recurrentConfig.recurrentStateNumGroups > 0 ? StateKind::kMamba2 : StateKind::kGdn;
    int32_t const stateIdx = mFixedStates.findState(mixerKind, absLayerIdx);
    check::check(stateIdx >= 0, "getRecurrentState: layer " + std::to_string(absLayerIdx) + " is not a Mamba layer.");
    return mFixedStates.state(stateIdx);
}

HybridCacheManager::Config const& HybridCacheManager::getConfig() const noexcept
{
    return mConfig;
}

int32_t HybridCacheManager::numAuxConvStates() const noexcept
{
    return static_cast<int32_t>(mConfig.auxConvStateConfigs.size());
}

HybridCacheManager::AuxConvStateConfig const& HybridCacheManager::auxConvStateConfig(int32_t auxIdx) const
{
    check::check(auxIdx >= 0 && auxIdx < numAuxConvStates(),
        "auxConvStateConfig: index " + std::to_string(auxIdx) + " out of range.");
    return mConfig.auxConvStateConfigs[static_cast<size_t>(auxIdx)];
}

rt::Tensor& HybridCacheManager::getAuxConvState(int32_t auxIdx)
{
    check::check(auxIdx >= 0 && auxIdx < numAuxConvStates(),
        "getAuxConvState: index " + std::to_string(auxIdx) + " out of range.");
    int32_t const absLayerIdx = mConfig.auxConvStateConfigs[static_cast<size_t>(auxIdx)].absLayerIdx;
    return mFixedStates.state(mFixedStates.findState(StateKind::kNgramConv, absLayerIdx));
}

bool HybridCacheManager::hasIntermediateAuxConvStates() const noexcept
{
    return !mIntermediateAuxConvStates.empty();
}

rt::Tensor& HybridCacheManager::getIntermediateAuxConvState(int32_t auxIdx)
{
    check::check(auxIdx >= 0 && auxIdx < static_cast<int32_t>(mIntermediateAuxConvStates.size()),
        "getIntermediateAuxConvState: index " + std::to_string(auxIdx) + " out of range.");
    return mIntermediateAuxConvStates[static_cast<size_t>(auxIdx)];
}

void HybridCacheManager::reshapeIntermediateAuxConvStates(int32_t activeBatchSize, int32_t seqLen)
{
    for (size_t i = 0; i < mIntermediateAuxConvStates.size(); ++i)
    {
        auto const& stateConfig = mConfig.auxConvStateConfigs[i];
        check::check(mIntermediateAuxConvStates[i].reshape(
                         {activeBatchSize, seqLen, stateConfig.convDim, stateConfig.convWidth}),
            "Intermediate auxiliary conv state reshape failed");
    }
}

void HybridCacheManager::scatterAcceptedAuxConvStates(rt::Tensor const& acceptLengths, rt::Tensor const& stateIndices,
    cudaStream_t stream, rt::Tensor const* acceptedStateNodeIds)
{
    if (mIntermediateAuxConvStates.empty())
    {
        return;
    }
    auto const& stateConfig = mConfig.auxConvStateConfigs[0];
    int32_t const activeBatchSize = static_cast<int32_t>(acceptLengths.getShape()[0]);
    check::check(stateIndices.getDeviceType() == DeviceType::kGPU && stateIndices.getDataType() == DataType::kINT32
            && stateIndices.getShape().getNumDims() == 1 && stateIndices.getShape()[0] == activeBatchSize,
        "stateIndices must be a GPU INT32 tensor with shape [activeBatchSize].");
    auto const* layerInfos = static_cast<kernel::MtpLayerInfo const*>(mDeviceAuxMtpLayerInfos.rawPointer());
    int32_t const numLayers = static_cast<int32_t>(mIntermediateAuxConvStates.size());
    int32_t const verifySize = static_cast<int32_t>(mIntermediateAuxConvStates[0].getShape()[1]);
    int32_t const stateElements = stateConfig.convDim * stateConfig.convWidth;
    if (acceptedStateNodeIds == nullptr)
    {
        kernel::mtpScatterConvStates(layerInfos, numLayers, activeBatchSize, mConfig.maxBatchSize, verifySize,
            stateElements, acceptLengths.dataPointer<int32_t>(), stateIndices.dataPointer<int32_t>(), stream);
        return;
    }
    auto const idsShape = acceptedStateNodeIds->getShape();
    check::check(acceptedStateNodeIds->getDeviceType() == DeviceType::kGPU
            && acceptedStateNodeIds->getDataType() == DataType::kINT32 && idsShape.getNumDims() == 2
            && idsShape[0] == activeBatchSize,
        "acceptedStateNodeIds must be a GPU INT32 tensor with shape [activeBatchSize, maxAcceptLen].");
    kernel::mtpScatterAcceptedTreeConvStates(layerInfos, numLayers, activeBatchSize, mConfig.maxBatchSize, verifySize,
        stateElements, acceptedStateNodeIds->dataPointer<int32_t>(), static_cast<int32_t>(idsShape[1]),
        acceptLengths.dataPointer<int32_t>(), stateIndices.dataPointer<int32_t>(), stream);
}

std::vector<StateSpec> HybridCacheManager::fixedStateSpecs(Config const& config)
{
    RecurrentCommitPolicy::Config const& recurrentConfig = config.recurrentConfig;
    StateKind const mixerKind = recurrentConfig.recurrentStateNumGroups > 0 ? StateKind::kMamba2 : StateKind::kGdn;

    std::vector<StateSpec> specs;
    // One mixer + one conv state per recurrent layer, keyed by absolute layer index so the store
    // resolves each accessor by {kind, absLayerIdx} without a separate local map. Standalone MLP/MoE
    // layers in a ternary stack carry no recurrent state and contribute no spec.
    for (size_t absLayerIdx = 0; absLayerIdx < config.layerIsAttention.size(); ++absLayerIdx)
    {
        if (!isRecurrentAt(config, absLayerIdx))
        {
            continue;
        }
        int32_t const layer = static_cast<int32_t>(absLayerIdx);
        specs.push_back({mixerKind, layer,
            Coords{recurrentConfig.recurrentStateNumHeads, recurrentConfig.recurrentStateHeadDim,
                recurrentConfig.recurrentStateSize},
            recurrentConfig.recurrentStateType});
        specs.push_back({StateKind::kConv, layer, Coords{recurrentConfig.convDim, recurrentConfig.convKernel},
            recurrentConfig.convStateType});
    }

    specs.insert(specs.end(), config.fixedStateSpecs.begin(), config.fixedStateSpecs.end());

    for (AuxConvStateConfig const& auxConfig : config.auxConvStateConfigs)
    {
        specs.push_back({StateKind::kNgramConv, auxConfig.absLayerIdx, Coords{auxConfig.convDim, auxConfig.convWidth},
            auxConfig.dataType});
    }
    return specs;
}

rt::Tensor& HybridCacheManager::liveState(StateSpec const& spec)
{
    int32_t const stateIdx = mFixedStates.findState(spec.kind, spec.absLayerIdx);
    check::check(stateIdx >= 0,
        "liveState: layer " + std::to_string(spec.absLayerIdx) + " declares no " + std::string(stateKindName(spec.kind))
            + " state.");
    return mFixedStates.state(stateIdx);
}

std::vector<rt::Tensor> HybridCacheManager::captureResidentStates(int32_t slot, cudaStream_t stream)
{
    return mFixedStates.capture(slot, stream);
}

void HybridCacheManager::restoreResidentStates(std::vector<rt::Tensor> const& saved, int32_t slot, cudaStream_t stream)
{
    mFixedStates.restore(saved, slot, stream);
}

rt::Tensor& HybridCacheManager::getConvState(int32_t absLayerIdx, int32_t stateIdx)
{
    if (stateIdx != 0)
    {
        for (AuxConvStateConfig const& stateConfig : mConfig.auxConvStateConfigs)
        {
            if (stateConfig.absLayerIdx == absLayerIdx && stateConfig.stateIdx == stateIdx)
            {
                int32_t const ngramIdx = mFixedStates.findState(StateKind::kNgramConv, absLayerIdx);
                check::check(ngramIdx >= 0,
                    "getConvState: layer " + std::to_string(absLayerIdx) + " has no auxiliary conv state.");
                return mFixedStates.state(ngramIdx);
            }
        }
        check::check(false,
            "getConvState: layer " + std::to_string(absLayerIdx) + " has no conv state at index "
                + std::to_string(stateIdx) + ".");
    }

    int32_t const convIdx = mFixedStates.findState(StateKind::kConv, absLayerIdx);
    check::check(convIdx >= 0, "getConvState: layer " + std::to_string(absLayerIdx) + " has no convolution state.");
    return mFixedStates.state(convIdx);
}

// ------------------------------------------------------------------
// Sub-manager direct access
// ------------------------------------------------------------------

KVCacheManager& HybridCacheManager::getKVCacheManager() noexcept
{
    return mKVCache;
}

KVCacheManager const& HybridCacheManager::getKVCacheManager() const noexcept
{
    return mKVCache;
}

void HybridCacheManager::clearFixedStates(cudaStream_t stream)
{
    mFixedStates.clear(stream);
}

RecurrentCommitPolicy& HybridCacheManager::getRecurrentCommitPolicy() noexcept
{
    return *mRecurrentCommitPolicy;
}

std::vector<HybridCacheManager::KVHeadDimGroupView> HybridCacheManager::getKVHeadDimGroups() const
{
    std::vector<KVHeadDimGroupView> views;
    views.reserve(mHeadDimGroups.size());
    for (auto const& group : mHeadDimGroups)
    {
        views.push_back(KVHeadDimGroupView{
            static_cast<kernel::KVLayerInfo const*>(group.deviceLayerInfos.rawPointer()),
            group.numLayers,
            group.headDim,
            group.maxKVHeads,
        });
    }
    return views;
}

std::vector<HybridCacheManager::TreeKVCommitGroup> const& HybridCacheManager::getTreeKVCommitGroups() const noexcept
{
    return mTreeKVCommitGroups;
}

// ------------------------------------------------------------------
// Shared state
// ------------------------------------------------------------------

rt::Tensor& HybridCacheManager::getKVCacheLengths() noexcept
{
    return mDeviceKVCacheLengths;
}

void HybridCacheManager::resetForNewSequences(rt::Tensor const& reuseKVCacheLengths, cudaStream_t stream)
{
    int32_t const batchSize = static_cast<int32_t>(reuseKVCacheLengths.getShape()[0]);
    check::check(
        batchSize <= mConfig.maxBatchSize, "Batch size of request shall not exceed the max supported batch size.");
    check::check(
        reuseKVCacheLengths.getDeviceType() == DeviceType::kCPU, "The reuseKVCacheLengths tensor shall reside on CPU.");
    check::check(reuseKVCacheLengths.getDataType() == mDeviceKVCacheLengths.getDataType(),
        "The data type of the reuseKVCacheLengths tensor shall match the data type of the Device KVCache Lengths.");

    mActiveBatchSize = batchSize;
    check::check(mDeviceKVCacheLengths.reshape({mActiveBatchSize}), "Tensor reshape failed");

    // If all reuse lengths are 0, set mKVCacheAllEmpty to true.
    int32_t const* reuseData = reuseKVCacheLengths.dataPointer<int32_t>();
    bool allEmpty{true};
    for (int32_t i = 0; i < batchSize; ++i)
    {
        if (reuseData[i] != 0)
        {
            allEmpty = false;
            break;
        }
    }
    mKVCacheAllEmpty = allEmpty;
    CUDA_CHECK(cudaMemcpyAsync(mDeviceKVCacheLengths.rawPointer(), reuseKVCacheLengths.rawPointer(),
        reuseKVCacheLengths.getMemoryCapacity(), cudaMemcpyHostToDevice, stream));
}

void HybridCacheManager::commitSequenceLength(rt::Tensor const& newContextLengths, cudaStream_t stream)
{
    check::check(newContextLengths.getDataType() == DataType::kINT32,
        "The newContextLengths tensor shall have data type of int32_t.");
    check::check(
        newContextLengths.getDeviceType() == DeviceType::kGPU, "The newContextLengths tensor shall reside on GPU.");
    check::check(newContextLengths.getShape()[0] == mActiveBatchSize,
        "The newContextLengths tensor shall have the same batch size as the active batch size.");

    kernel::incrementLengthTensor(mDeviceKVCacheLengths, newContextLengths, stream);

    // No longer empty after committing a sequence length.
    mKVCacheAllEmpty = false;
}

void HybridCacheManager::commitSequenceLength(int32_t increment, cudaStream_t stream)
{
    kernel::incrementLengthTensor(mDeviceKVCacheLengths, increment, stream);

    // No longer empty after committing a sequence length.
    mKVCacheAllEmpty = false;
}

// ------------------------------------------------------------------
// Batch management
// ------------------------------------------------------------------

int32_t HybridCacheManager::getActiveBatchSize() const noexcept
{
    return mActiveBatchSize;
}

void HybridCacheManager::setActiveBatchSize(int32_t newActiveBatchSize)
{
    check::check(newActiveBatchSize >= 0 && newActiveBatchSize <= mConfig.maxBatchSize,
        "Invalid active batch size: must be in range [0, maxBatchSize]");
    mActiveBatchSize = newActiveBatchSize;
    check::check(mDeviceKVCacheLengths.reshape({mActiveBatchSize}), "Tensor reshape failed");
}

void HybridCacheManager::appendSequence(int32_t committedLength, cudaStream_t stream)
{
    check::check(committedLength >= 0, "Appended sequence KV length must not be negative.");
    check::check(mActiveBatchSize < mConfig.maxBatchSize, "Cannot append a sequence to a full batch.");
    // The row is written before the batch grows to include it: a device enqueue that fails leaves
    // the manager exactly as it was, so the caller can give the reservation back.
    int32_t const row = mActiveBatchSize;
    rt::Tensor rowView(
        mDeviceKVCacheLengths.dataPointer<int32_t>() + row, {1}, DeviceType::kGPU, trt_edgellm::DataType::kINT32);
    CUDA_CHECK(cudaMemsetAsync(rowView.rawPointer(), 0, sizeof(int32_t), stream));
    if (committedLength > 0)
    {
        kernel::incrementLengthTensor(rowView, committedLength, stream);
    }
    mActiveBatchSize += 1;
    check::check(mDeviceKVCacheLengths.reshape({mActiveBatchSize}), "Tensor reshape failed");
    if (committedLength > 0)
    {
        mKVCacheAllEmpty = false;
    }
}

void HybridCacheManager::restoreActiveBatchSize(int32_t activeBatchSize) noexcept
{
    mActiveBatchSize = activeBatchSize;
    bool const reshaped = mDeviceKVCacheLengths.reshape({activeBatchSize});
    if (!reshaped)
    {
        std::terminate();
    }
}

void HybridCacheManager::swapExecutionRows(int32_t rowA, int32_t rowB, cudaStream_t stream)
{
    check::check(rowA >= 0 && rowA < mActiveBatchSize && rowB >= 0 && rowB < mActiveBatchSize,
        "Swapped KV-length rows are outside the active batch.");
    kernel::swapLengthTensorEntries(mDeviceKVCacheLengths, rowA, rowB, stream);
}

void HybridCacheManager::materializeExecutionLengths(rt::Tensor const& executionLengths, cudaStream_t stream)
{
    check::check(executionLengths.getDeviceType() == DeviceType::kGPU, "Execution lengths tensor shall reside on GPU.");
    check::check(
        executionLengths.getDataType() == DataType::kINT32, "Execution lengths tensor shall have data type int32_t.");
    check::check(executionLengths.getShape().getNumDims() == 1, "Execution lengths tensor shall be one-dimensional.");
    int32_t const batchSize = static_cast<int32_t>(executionLengths.getShape()[0]);
    check::check(batchSize > 0 && batchSize <= mConfig.maxBatchSize,
        "Execution lengths batch size must be in range [1, maxBatchSize].");

    mActiveBatchSize = batchSize;
    check::check(mDeviceKVCacheLengths.reshape({batchSize}), "Tensor reshape failed");
    CUDA_CHECK(cudaMemcpyAsync(mDeviceKVCacheLengths.rawPointer(), executionLengths.rawPointer(),
        static_cast<size_t>(batchSize) * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
}

bool HybridCacheManager::getKVCacheAllEmpty() const noexcept
{
    return mKVCacheAllEmpty;
}

// ------------------------------------------------------------------
// Compaction
// ------------------------------------------------------------------

void HybridCacheManager::compactKVCacheLengths(
    rt::Tensor const& batchMapping, int32_t oldBatch, int32_t newBatch, cudaStream_t stream)
{
    check::check(mActiveBatchSize == oldBatch, "KV length compaction old batch does not match the active batch size");
    check::check(mDeviceKVCacheLengths.reshape({oldBatch}), "Tensor reshape failed");
    kernel::compactTensorBatch(mDeviceKVCacheLengths, batchMapping, mDeviceKVCacheLengths, oldBatch, newBatch, stream);
    check::check(mDeviceKVCacheLengths.reshape({newBatch}), "Tensor reshape failed");
    mActiveBatchSize = newBatch;
}

void HybridCacheManager::clearResidentSlot(int32_t slot, cudaStream_t stream)
{
    check::check(slot >= 0 && slot < mConfig.maxBatchSize, "Resident cache slot is out of range.");
    mFixedStates.clearSlot(slot, stream);
}

// ------------------------------------------------------------------
// System prompt cache
// ------------------------------------------------------------------

std::vector<rt::Tensor> HybridCacheManager::captureKVCache(
    int32_t batchIdx, int32_t sequenceLength, cudaStream_t stream)
{
    check::check(
        !mKVCache.hasReducedKVCache(), "HybridCacheManager::captureKVCache does not support sparse SWA page mappings.");
    // The batched save/restore kernels only instantiate the `half` template today — match main's
    // contract of throwing loudly on unsupported dtypes instead of silently corrupting.
    check::check(mConfig.kvConfig.kvCacheType == trt_edgellm::DataType::kHALF,
        "HybridCacheManager::captureKVCache currently only supports kHALF KV cache; "
        "FP8 system-prompt cache is not implemented.");

    // Allocate all per-layer destination tensors first.
    std::vector<rt::Tensor> result;
    result.reserve(mKVCache.numLayers());
    for (int32_t i = 0; i < mKVCache.numLayers(); ++i)
    {
        KVLayerConfig const& lc = mKVCache.getLayerConfig(i);
        // NHD saved layout: [2, sequenceLength, H, D] (K plane then V plane), each plane a
        // contiguous sequenceLength*H*D span — matches batchedKVCacheCopyKernel's NHD addressing.
        result.emplace_back(rt::Tensor({2, sequenceLength, lc.numKVHeads, lc.headDim}, DeviceType::kGPU,
            mConfig.kvConfig.kvCacheType, "HybridCacheManager::capturedKVCache_" + std::to_string(i)));
    }

    // Batch the copies per headDim group (non-const ref: scratch buffer is overwritten).
    for (auto& group : mHeadDimGroups)
    {
        // Build destination KVLayerInfo array on host, then upload to pre-allocated device scratch.
        // The vector is pageable; cudaMemcpyAsync stages it through the runtime's internal pinned
        // buffer (blocking briefly for the staging), which is what makes it safe to reuse the
        // vector immediately on return. For KB-sized uploads the staging cost is in the microseconds.
        std::vector<kernel::KVLayerInfo> dstInfos(group.numLayers);
        for (int32_t g = 0; g < group.numLayers; ++g)
        {
            int32_t const kvIdx = group.localKVIndices[g];
            KVLayerConfig const& lc = mKVCache.getLayerConfig(kvIdx);
            dstInfos[g].data = result[kvIdx].rawPointer();
            dstInfos[g].numKVHeads = lc.numKVHeads;
            dstInfos[g].maxSeqLen = sequenceLength; // destination tensor's "maxSeqLen" == sequenceLength
        }

        size_t const infoBytes = dstInfos.size() * sizeof(kernel::KVLayerInfo);
        CUDA_CHECK(cudaMemcpyAsync(
            group.deviceScratchInfos.rawPointer(), dstInfos.data(), infoBytes, cudaMemcpyHostToDevice, stream));

        auto const* srcLayerInfos = static_cast<kernel::KVLayerInfo const*>(group.deviceLayerInfos.rawPointer());
        auto const* dstLayerInfos = static_cast<kernel::KVLayerInfo const*>(group.deviceScratchInfos.rawPointer());

        kernel::saveKVCacheBatched(srcLayerInfos, dstLayerInfos, group.numLayers, group.headDim, mKVCache.numPages(),
            batchIdx, sequenceLength, stream);
    }

    return result;
}

void HybridCacheManager::restoreKVCache(std::vector<rt::Tensor> const& saved, int32_t batchIdx, cudaStream_t stream)
{
    check::check(
        !mKVCache.hasReducedKVCache(), "HybridCacheManager::restoreKVCache does not support sparse SWA page mappings.");
    // See captureKVCache for the dtype contract.
    check::check(mConfig.kvConfig.kvCacheType == trt_edgellm::DataType::kHALF,
        "HybridCacheManager::restoreKVCache currently only supports kHALF KV cache; "
        "FP8 system-prompt cache is not implemented.");

    // Batch the copies per headDim group (non-const ref: scratch buffer is overwritten).
    for (auto& group : mHeadDimGroups)
    {
        // Pageable staging (see captureKVCache for rationale).
        std::vector<kernel::KVLayerInfo> srcInfos(group.numLayers);
        for (int32_t g = 0; g < group.numLayers; ++g)
        {
            int32_t const kvIdx = group.localKVIndices[g];
            KVLayerConfig const& lc = mKVCache.getLayerConfig(kvIdx);
            auto const& srcShape = saved[kvIdx].getShape();
            srcInfos[g].data = const_cast<void*>(saved[kvIdx].rawPointer());
            srcInfos[g].numKVHeads = lc.numKVHeads;
            srcInfos[g].maxSeqLen = srcShape[1]; // sequenceLength from the saved tensor [2, seqLen, H, D]
        }

        size_t const infoBytes = srcInfos.size() * sizeof(kernel::KVLayerInfo);
        CUDA_CHECK(cudaMemcpyAsync(
            group.deviceScratchInfos.rawPointer(), srcInfos.data(), infoBytes, cudaMemcpyHostToDevice, stream));

        auto const* dstLayerInfos = static_cast<kernel::KVLayerInfo const*>(group.deviceLayerInfos.rawPointer());
        auto const* srcLayerInfos = static_cast<kernel::KVLayerInfo const*>(group.deviceScratchInfos.rawPointer());

        int32_t const sequenceLength = saved[group.localKVIndices[0]].getShape()[1];

        kernel::instantiateKVCacheBatched(dstLayerInfos, srcLayerInfos, group.numLayers, group.headDim,
            mKVCache.numPages(), batchIdx, sequenceLength, stream);
    }
}

} // namespace rt
} // namespace trt_edgellm
