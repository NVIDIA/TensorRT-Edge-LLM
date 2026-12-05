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

#include "runtime/weight/refitWeights.h"

#include "common/checkMacros.h"
#include "common/logger.h"
#include "common/trtInterop.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <unordered_map>

namespace trt_edgellm
{
namespace rt
{

#if defined(ENABLE_EXPERIMENTAL_WEIGHTLESS) && !IS_TRT_RTX
namespace
{
constexpr size_t kWEIGHT_ALIGNMENT = 256;

size_t alignedBytes(RefitWeightSpec const& weight)
{
    size_t const elementBytes = utils::getTypeSize(weight.dtype);
    int64_t const count = weight.shape.volume();
    ELLM_CHECK(count > 0
            && static_cast<uint64_t>(count)
                <= (std::numeric_limits<size_t>::max() - kWEIGHT_ALIGNMENT + 1) / elementBytes,
        "Invalid refit weight size: " + weight.name);
    return (static_cast<size_t>(count) * elementBytes + kWEIGHT_ALIGNMENT - 1) / kWEIGHT_ALIGNMENT * kWEIGHT_ALIGNMENT;
}

struct RefitBatch
{
    std::vector<size_t> indices;
    size_t bytes{0};
};

struct RefitManifest
{
    std::unordered_map<std::string, size_t> indices;
    std::vector<nvinfer1::Weights> prototypes;
};

void validateRefitPrototype(RefitWeightSpec const& weight, nvinfer1::Weights const& prototype)
{
    // Tensor storage is byte-addressable; native FP4 weights retain the
    // checkpoint's packed U8 shape until they reach TensorRT's refitter.
    bool const packedFp4 = fromTrt(prototype.type) == trt_edgellm::DataType::kFP4
        && weight.dtype == trt_edgellm::DataType::kUINT8 && prototype.count > 0 && prototype.count % 2 == 0
        && weight.shape.volume() == prototype.count / 2;
    ELLM_CHECK(packedFp4 || (weight.dtype == fromTrt(prototype.type) && weight.shape.volume() == prototype.count),
        "Refit weight has incompatible storage, dtype or count: " + weight.name);
}

std::vector<char const*> getEngineRefitNames(nvinfer1::IRefitter& refitter, size_t weightCount)
{
    int32_t const count = refitter.getAllWeights(0, nullptr);
    ELLM_CHECK(count > 0 && static_cast<size_t>(count) == weightCount,
        "Engine refittable-weight count differs from checkpoint manifest");
    std::vector<char const*> names(count);
    ELLM_CHECK(refitter.getAllWeights(count, names.data()) == count, "Failed to enumerate refit weights");
    return names;
}

RefitManifest validateRefitManifest(nvinfer1::IRefitter& refitter, std::vector<RefitWeightSpec> const& weights)
{
    auto const names = getEngineRefitNames(refitter, weights.size());
    RefitManifest manifest;
    auto& supplied = manifest.indices;
    auto& prototypes = manifest.prototypes;
    prototypes.resize(weights.size());
    for (size_t index = 0; index < weights.size(); ++index)
    {
        auto const& weight = weights.at(index);
        ELLM_CHECK(supplied.emplace(weight.name, index).second, "Duplicate refit weight: " + weight.name);
    }
    for (char const* name : names)
    {
        ELLM_CHECK(name != nullptr, "Engine returned a null refit weight name");
        auto const entry = supplied.find(name);
        ELLM_CHECK(entry != supplied.end(), "Checkpoint manifest is missing refit weight: " + std::string(name));
        auto const& weight = weights.at(entry->second);
        auto const prototype = refitter.getWeightsPrototype(name);
        validateRefitPrototype(weight, prototype);
        prototypes.at(entry->second) = prototype;
    }
    return manifest;
}

class RefitDependencies
{
public:
    explicit RefitDependencies(std::unordered_map<std::string, size_t> const& indices)
        : mIndices(indices)
        , mParents(indices.size())
    {
        std::iota(mParents.begin(), mParents.end(), 0);
    }

    size_t root(size_t index)
    {
        while (mParents.at(index) != index)
        {
            mParents.at(index) = mParents.at(mParents.at(index));
            index = mParents.at(index);
        }
        return index;
    }

    void unite(size_t index, std::string const& name)
    {
        auto const found = mIndices.find(name);
        ELLM_CHECK(found != mIndices.end(), "Missing refit dependency: " + name);
        mParents.at(root(index)) = root(found->second);
    }

private:
    std::unordered_map<std::string, size_t> const& mIndices;
    std::vector<size_t> mParents;
};

void addCheckpointDependencies(
    std::vector<RefitWeightSpec> const& weights, RefitManifest const& manifest, RefitDependencies& dependencies)
{
    for (size_t index = 0; index < weights.size(); ++index)
    {
        auto const& weight = weights.at(index);
        for (auto const& dependency : weight.dependencies)
        {
            dependencies.unite(index, dependency);
        }
        if (!weight.storageAliasOf.empty())
        {
            dependencies.unite(index, weight.storageAliasOf);
            auto const& owner = weights.at(manifest.indices.at(weight.storageAliasOf));
            ELLM_CHECK(owner.storageAliasOf.empty() && owner.name != weight.name && owner.shape == weight.shape
                    && owner.dtype == weight.dtype,
                "Invalid refit storage alias: " + weight.name);
        }
    }
}

void addEngineDependencies(nvinfer1::IRefitter& refitter, std::vector<RefitWeightSpec> const& weights,
    RefitManifest const& manifest, RefitDependencies& dependencies)
{
    size_t largestWeight = 0;
    for (auto const& weight : weights)
    {
        largestWeight = std::max(largestWeight, alignedBytes(weight));
    }
    // Dependency queries require valid weight storage, but do not execute refit or consume its values.
    ELLM_CHECK(largestWeight <= static_cast<size_t>(std::numeric_limits<int64_t>::max()),
        "Refit dependency probe size overflow");
    Tensor probe(Coords{static_cast<int64_t>(largestWeight)}, DeviceType::kGPU, trt_edgellm::DataType::kUINT8,
        "refitDependencyProbe");
    for (size_t index = 0; index < weights.size(); ++index)
    {
        auto values = manifest.prototypes.at(index);
        values.values = probe.rawPointer();
        ELLM_CHECK(refitter.setNamedWeights(weights.at(index).name.c_str(), values, nvinfer1::TensorLocation::kDEVICE),
            "Failed to query refit dependencies: " + weights.at(index).name);
        int32_t const count = refitter.getMissingWeights(0, nullptr);
        ELLM_CHECK(count >= 0, "Failed to enumerate refit dependencies");
        std::vector<char const*> missing(count);
        ELLM_CHECK(refitter.getMissingWeights(count, missing.data()) == count, "Refit dependency enumeration changed");
        for (char const* name : missing)
        {
            ELLM_CHECK(name != nullptr, "Unnamed refit dependency");
            dependencies.unite(index, name);
        }
        ELLM_CHECK(refitter.unsetNamedWeights(weights.at(index).name.c_str()), "Failed to unset refit probe");
    }
}

std::vector<RefitBatch> collectDependencyGroups(
    std::vector<RefitWeightSpec> const& weights, RefitDependencies& dependencies)
{
    std::map<size_t, RefitBatch> components;
    for (size_t index = 0; index < weights.size(); ++index)
    {
        auto& group = components[dependencies.root(index)];
        group.indices.push_back(index);
        if (weights.at(index).storageAliasOf.empty())
        {
            size_t const bytes = alignedBytes(weights.at(index));
            ELLM_CHECK(bytes <= std::numeric_limits<size_t>::max() - group.bytes, "Refit group size overflow");
            group.bytes += bytes;
        }
    }
    std::vector<RefitBatch> groups;
    for (auto& [index, group] : components)
    {
        groups.push_back(std::move(group));
    }
    return groups;
}

std::vector<RefitBatch> packRefitGroups(std::vector<RefitBatch> groups)
{
    std::stable_sort(groups.begin(), groups.end(), [](auto const& a, auto const& b) { return a.bytes > b.bytes; });
    size_t const capacity = groups.at(0).bytes;
    std::vector<RefitBatch> batches;
    for (auto const& group : groups)
    {
        auto batch = std::find_if(batches.begin(), batches.end(),
            [&](auto const& candidate) { return group.bytes <= capacity - candidate.bytes; });
        if (batch == batches.end())
        {
            batches.push_back(group);
        }
        else
        {
            batch->indices.insert(batch->indices.end(), group.indices.begin(), group.indices.end());
            batch->bytes += group.bytes;
        }
    }
    LOG_INFO("Refit dependency plan: %zu groups, largest group %zu bytes, %zu batches", groups.size(), capacity,
        batches.size());
    return batches;
}

std::vector<RefitBatch> planRefitBatches(
    nvinfer1::IRefitter& refitter, std::vector<RefitWeightSpec> const& weights, RefitManifest const& manifest)
{
    RefitDependencies dependencies(manifest.indices);
    addCheckpointDependencies(weights, manifest, dependencies);
    addEngineDependencies(refitter, weights, manifest, dependencies);
    return packRefitGroups(collectDependencyGroups(weights, dependencies));
}

std::unordered_map<std::string, size_t> assignBatchOffsets(
    RefitBatch const& batch, std::vector<RefitWeightSpec> const& weights)
{
    std::unordered_map<std::string, size_t> offsets;
    size_t offset = 0;
    for (size_t index : batch.indices)
    {
        auto const& weight = weights.at(index);
        if (weight.storageAliasOf.empty())
        {
            offsets.emplace(weight.name, offset);
            offset += alignedBytes(weight);
        }
    }
    return offsets;
}

struct RefitStorageSize
{
    size_t totalBytes{0};
    size_t peakBytes{0};
};

RefitStorageSize computeRefitStorageSize(std::vector<RefitBatch> const& batches)
{
    RefitStorageSize size;
    for (auto const& batch : batches)
    {
        size.peakBytes = std::max(size.peakBytes, batch.bytes);
        ELLM_CHECK(batch.bytes <= std::numeric_limits<size_t>::max() - size.totalBytes, "Refit source size overflow");
        size.totalBytes += batch.bytes;
    }
    ELLM_CHECK(
        size.peakBytes <= static_cast<size_t>(std::numeric_limits<int64_t>::max()), "Refit staging size overflow");
    return size;
}

std::vector<Tensor> makeBatchViews(
    RefitBatch const& batch, std::vector<RefitWeightSpec> const& weights, Tensor& staging)
{
    auto const offsets = assignBatchOffsets(batch, weights);
    std::vector<Tensor> views;
    for (size_t index : batch.indices)
    {
        auto const& weight = weights.at(index);
        auto const& owner = weight.storageAliasOf.empty() ? weight.name : weight.storageAliasOf;
        views.emplace_back(static_cast<uint8_t*>(staging.rawPointer()) + offsets.at(owner), weight.shape,
            DeviceType::kGPU, weight.dtype, weight.name);
    }
    return views;
}

void supplyBatchWeights(nvinfer1::IRefitter& refitter, RefitBatch const& batch,
    std::vector<RefitWeightSpec> const& weights, std::vector<nvinfer1::Weights> const& prototypes,
    std::vector<Tensor> const& views)
{
    for (size_t i = 0; i < batch.indices.size(); ++i)
    {
        size_t const index = batch.indices.at(i);
        auto values = prototypes.at(index);
        values.values = views.at(i).rawPointer();
        ELLM_CHECK(refitter.setNamedWeights(weights.at(index).name.c_str(), values, nvinfer1::TensorLocation::kDEVICE),
            "Failed to supply refit weight: " + weights.at(index).name);
    }
    ELLM_CHECK(refitter.getMissingWeights(0, nullptr) == 0, "Refit batch has missing weight dependencies");
}

void releaseBatchWeights(nvinfer1::IRefitter& refitter, RefitBatch const& batch,
    std::vector<RefitWeightSpec> const& weights, std::vector<bool>& completed)
{
    for (size_t index : batch.indices)
    {
        ELLM_CHECK(!completed.at(index), "Refit weight populated more than once");
        completed.at(index) = true;
        ELLM_CHECK(
            refitter.unsetNamedWeights(weights.at(index).name.c_str()), "Failed to unset completed refit weight");
    }
}

void executeRefitBatches(nvinfer1::IRefitter& refitter, RefitWeightSet const& weights,
    std::vector<nvinfer1::Weights> const& prototypes, std::vector<RefitBatch> const& batches, Tensor& staging,
    cudaStream_t stream)
{
    std::vector<bool> completed(weights.weights.size(), false);
    try
    {
        for (auto const& batch : batches)
        {
            auto views = makeBatchViews(batch, weights.weights, staging);
            weights.materialize(views, stream);
            supplyBatchWeights(refitter, batch, weights.weights, prototypes, views);
            detail::completeRefit(
                [&] { return refitter.refitCudaEngineAsync(stream); }, [&] { return cudaStreamSynchronize(stream); });
            releaseBatchWeights(refitter, batch, weights.weights, completed);
        }
    }
    catch (...)
    {
        // Materialization may have enqueued work before registration or refit failed.
        cudaError_t const status = cudaStreamSynchronize(stream);
        if (status != cudaSuccess)
        {
            LOG_WARNING("Failed to drain batched refit: %s", cudaGetErrorString(status));
        }
        throw;
    }
    ELLM_CHECK(
        std::all_of(completed.begin(), completed.end(), [](bool done) { return done; }), "Incomplete checkpoint refit");
}
} // namespace
#endif

bool validateWeightlessConfig(nlohmann::json const& config)
{
    if (config.contains("weightless_engine"))
    {
        ELLM_CHECK(config.at("weightless_engine").is_boolean(), "weightless_engine must be a boolean");
    }
    bool const enabled = config.value("weightless_engine", false);
    auto const bindings = config.value("checkpoint_weight_bindings", nlohmann::json::array());
    ELLM_CHECK(bindings.is_array(), "checkpoint_weight_bindings must be an array");
    bool hasRefit = false;
    for (auto const& binding : bindings)
    {
        ELLM_CHECK(binding.is_object(), "Checkpoint weight bindings must be objects");
        std::string const destination = binding.value("destination", "input");
        ELLM_CHECK(destination == "input" || destination == "refit", "Unknown checkpoint weight destination");
        if (destination == "refit")
        {
            hasRefit = true;
            ELLM_CHECK(binding.value("role", "") != "embedding" && binding.value("engine_name", "") != "__embedding__"
                    && !binding.contains("plugin_resource_id") && !binding.contains("plugin_resource_kind"),
                "Embedding tables and plugin resources cannot be refit weights");
        }
    }
    ELLM_CHECK(enabled == hasRefit, "weightless_engine metadata and refit bindings must be present together");
#if !defined(ENABLE_EXPERIMENTAL_WEIGHTLESS)
    ELLM_CHECK(!enabled,
        "Weightless engine requires a runtime built with ENABLE_EXPERIMENTAL_WEIGHTLESS=ON and qualified internal TRT");
#endif
    return enabled;
}

void refitEngineIfNeeded(nvinfer1::ICudaEngine& engine, EngineRefitOptions refit)
{
    if (refit.weights != nullptr)
    {
        refitEngine(engine, *refit.weights, refit.stream);
    }
#if defined(ENABLE_EXPERIMENTAL_WEIGHTLESS) && !IS_TRT_RTX
    else
    {
        // Null-placeholder plans can have zero serialized weight bytes; only -1 denotes a non-stripped engine.
        ELLM_CHECK(engine.getEngineStat(nvinfer1::EngineStat::kSTRIPPED_WEIGHTS_SIZE) < 0,
            "Stripped engine requires weightless metadata and checkpoint refit weights");
    }
#endif
}

void refitEngine(nvinfer1::ICudaEngine& engine, RefitWeightSet const& weights, cudaStream_t stream)
{
#if defined(ENABLE_EXPERIMENTAL_WEIGHTLESS) && !IS_TRT_RTX
    auto const start = std::chrono::steady_clock::now();
    ELLM_CHECK(stream != nullptr, "Weightless refit requires an explicit non-default CUDA stream");
    ELLM_CHECK(!weights.weights.empty(), "Weightless engine has no refit weights");
    ELLM_CHECK(static_cast<bool>(weights.materialize), "Missing refit weight materializer");
    auto refitter = std::unique_ptr<nvinfer1::IRefitter>(nvinfer1::createInferRefitter(engine, TrtLogger::instance()));
    ELLM_CHECK(refitter != nullptr, "Failed to create weightless engine refitter");
    auto const manifest = validateRefitManifest(*refitter, weights.weights);
    auto const batches = planRefitBatches(*refitter, weights.weights, manifest);
    auto const storageSize = computeRefitStorageSize(batches);
    Tensor staging(Coords{static_cast<int64_t>(storageSize.peakBytes)}, DeviceType::kGPU, trt_edgellm::DataType::kUINT8,
        "refitStaging");
    executeRefitBatches(*refitter, weights, manifest.prototypes, batches, staging, stream);
    auto const elapsed
        = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start);
    LOG_INFO("Refitted %zu weights in %zu batches: source %zu bytes, peak staging %zu bytes, %lld ms",
        weights.weights.size(), batches.size(), storageSize.totalBytes, storageSize.peakBytes,
        static_cast<long long>(elapsed.count()));
#else
    (void) engine;
    (void) weights;
    (void) stream;
    ELLM_CHECK(false, "Weightless refit is unavailable in this runtime build");
#endif
}

} // namespace rt
} // namespace trt_edgellm
