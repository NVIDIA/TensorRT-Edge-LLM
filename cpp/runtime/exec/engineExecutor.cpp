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

#include "runtime/exec/engineExecutor.h"

#include "backends/builtinBackends.h"
#include "common/bindingNames.h"
#include "common/checkMacros.h"
#include "common/hashUtils.h"
#include "common/logger.h"
#include "runtime/exec/registryBuilder.h"
#include <cstdint>
#include <fstream>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace trt_edgellm
{
namespace rt
{
bool validateRaggedInferenceDims(
    InferenceDims const& dims, int32_t profileIndex, bool allowSelectBeyondPhysicalTokens) noexcept
{
    bool const compact = dims.executionPhaseLen == static_cast<int64_t>(ExecutionPhase::kMixedPrefillDecode);
    if (dims.batch <= 0 || dims.seqLen <= 0 || (!compact && dims.seqLen % dims.batch != 0)
        || dims.queryOffsetLen != dims.batch + 1 || dims.selectLen <= 0
        || (!allowSelectBeyondPhysicalTokens && dims.selectLen > dims.seqLen) || dims.attnMaskSeqLen != dims.seqLen
        || !isExecutionPhaseExtent(dims.executionPhaseLen)
        || !isSpecVerifyLayoutExtentValid(static_cast<ExecutionPhase>(dims.executionPhaseLen), dims.specVerifyLayoutLen)
        || dims.contextSequenceCount < 0 || dims.contextSequenceCount > dims.batch)
    {
        return false;
    }
    if (compact)
    {
        // Every sequence owns at least one row and decode sequences own exactly one, so T >= N is T_p >= Np.
        if (dims.seqLen < dims.batch || dims.selectLen > dims.batch
            || profileIndex != compactStepProfileIndex(dims.contextSequenceCount))
        {
            return false;
        }
        return dims.contextSequenceCount > 0 || dims.seqLen == dims.batch;
    }
    auto const phase = static_cast<ExecutionPhase>(dims.executionPhaseLen);
    bool const contextPhase = phase == ExecutionPhase::kContextPrefill || phase == ExecutionPhase::kContextChunk;
    if (dims.contextSequenceCount != (contextPhase ? dims.batch : 0))
    {
        return false;
    }
    constexpr int32_t kDecodeProfile = 1;
    bool const vanillaDecode = phase == ExecutionPhase::kAutoregressiveDecode;
    return profileIndex != kDecodeProfile || !vanillaDecode || dims.seqLen == dims.batch;
}

bool validateStepDims(TensorRegistry const& registry, int32_t profileIndex, InferenceDims const& dims)
{
    if (registry.contains(binding_names::kExecutionPhaseMarker) && !isExecutionPhaseExtent(dims.executionPhaseLen))
    {
        LOG_ERROR("EngineExecutor::prepare: invalid execution phase extent %lld",
            static_cast<long long>(dims.executionPhaseLen));
        return false;
    }
    if (registry.contains(binding_names::kSpecVerifyLayout)
        && !isSpecVerifyLayoutExtentValid(
            static_cast<ExecutionPhase>(dims.executionPhaseLen), dims.specVerifyLayoutLen))
    {
        LOG_ERROR("EngineExecutor::prepare: invalid spec verify layout extent %lld for execution phase %lld",
            static_cast<long long>(dims.specVerifyLayoutLen), static_cast<long long>(dims.executionPhaseLen));
        return false;
    }
    bool const hasIndependentDeltaPortal = registry.contains(binding_names::kDFlashTargetHiddenConcat);
    if (registry.contains(binding_names::kPositions)
        && !validateRaggedInferenceDims(dims, profileIndex, hasIndependentDeltaPortal))
    {
        LOG_ERROR("EngineExecutor::prepare: inconsistent ragged step dimensions for profile %d", profileIndex);
        return false;
    }
    if (auto bad = firstInvalidMember(dims, registry.referencedMembers()); bad != nullptr)
    {
        auto const name = dimName(bad);
        LOG_ERROR(
            "EngineExecutor::prepare: InferenceDims.%.*s = %lld (must be > 0); "
            "caller likely bypassed an LLMEngineConfig recipe method",
            static_cast<int>(name.size()), name.data(), static_cast<long long>(dims.*bad));
        return false;
    }

    return true;
}

namespace
{
//! The backend an engine directory selects: its backend.json names it, and a directory without one is TensorRT.
std::string selectedBackend(std::filesystem::path const& engineDir)
{
    std::filesystem::path const manifest = engineDir / "backend.json";
    if (!std::filesystem::exists(manifest))
    {
        return backends::kTensorrtBackendName;
    }
    std::ifstream file(manifest);
    nlohmann::json const json = nlohmann::json::parse(file, nullptr, /*allow_exceptions=*/false);
    ELLM_CHECK(json.is_object() && json.contains("backend") && json["backend"].is_string(),
        manifest.string() + " must be a JSON object with a string \"backend\"");
    return json["backend"].get<std::string>();
}

std::unique_ptr<EngineExecutor> makeExecutor(std::filesystem::path const& enginePath, TensorRegistry registry,
    std::shared_ptr<RtxRuntimeCache> runtimeCache, EngineRefitOptions refit)
{
    std::filesystem::path const engineDir = enginePath.parent_path();
    std::string const backendName = selectedBackend(engineDir);
    std::optional<backends::Backend> const backend = backends::findBackend(backendName);
    ELLM_CHECK(backend.has_value(),
        engineDir.string() + "/backend.json selects backend '" + backendName + "', which this build does not have");
    // Refit binds checkpoint weights into a TensorRT engine; another backend loads its own weights.
    ELLM_CHECK(refit.weights == nullptr || backend->takesRefitWeights,
        "backend '" + backendName + "' cannot take refit weights, which only a TensorRT engine accepts");
    std::unique_ptr<EngineExecutor> executor = backend->factory(engineDir, std::move(registry),
        backends::BackendOptions{enginePath, std::move(runtimeCache), std::move(refit)});
    ELLM_CHECK(executor != nullptr, "backend '" + backendName + "' returned no executor for " + engineDir.string());
    return executor;
}
} // namespace

void EngineExecutor::certify(LLMEngineConfig const& config, char const* label) const
{
    validateAgainstEngine(config, *this, label);
}

std::unique_ptr<EngineExecutor> EngineExecutor::createWithRegistry(
    std::filesystem::path const& enginePath, TensorRegistry registry, EngineRefitOptions refit)
{
    return makeExecutor(enginePath, std::move(registry), nullptr, std::move(refit));
}

std::unique_ptr<EngineExecutor> EngineExecutor::createForLLM(std::filesystem::path const& enginePath,
    LLMEngineConfig const& cfg, std::optional<int32_t> specDecodeBaseOutputHiddenDim,
    std::shared_ptr<RtxRuntimeCache> runtimeCache, EngineRefitOptions refit)
{
    auto registry = buildRegistryForLLM(cfg, specDecodeBaseOutputHiddenDim);
    return makeExecutor(enginePath, std::move(registry), std::move(runtimeCache), std::move(refit));
}

std::unique_ptr<EngineExecutor> EngineExecutor::createForDraft(std::filesystem::path const& enginePath,
    DeploymentConfig const& bundle, std::shared_ptr<RtxRuntimeCache> runtimeCache, EngineRefitOptions refit)
{
    switch (bundle.specDecodeMode())
    {
    case SpecDecodeMode::kMTP:
    case SpecDecodeMode::kEAGLE:
    {
        auto registry = buildRegistryForSpecDecodeDraft(bundle);
        return makeExecutor(enginePath, std::move(registry), std::move(runtimeCache), std::move(refit));
    }
    case SpecDecodeMode::kDFlash:
    case SpecDecodeMode::kJetSpec:
    case SpecDecodeMode::kDomino:
    {
        auto registry = buildRegistryForDFlashDraft(bundle);
        return makeExecutor(enginePath, std::move(registry), std::move(runtimeCache), std::move(refit));
    }
    case SpecDecodeMode::kGemma4MTP:
    {
        auto registry = buildRegistryForGemma4MTPDraft(bundle);
        return makeExecutor(enginePath, std::move(registry), std::move(runtimeCache), std::move(refit));
    }
    case SpecDecodeMode::kDSpark:
    {
        auto registry = buildRegistryForDSparkDraft(bundle);
        return makeExecutor(enginePath, std::move(registry), std::move(runtimeCache), std::move(refit));
    }
    case SpecDecodeMode::kNONE:
    default: ELLM_CHECK(false, "createForDraft requires a speculative decoding deployment with a draft engine.");
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// BindingSnapshot
// ---------------------------------------------------------------------------

bool EngineExecutor::BindingSnapshot::operator==(BindingSnapshot const& rhs) const noexcept
{
    return bindings == rhs.bindings;
}

size_t computeExecutionGraphKey(
    uintptr_t engineIdentity, int32_t profileIndex, EngineExecutor::BindingSnapshot const& snapshot)
{
    size_t seed = 0;
    hash_utils::hashCombine(seed, engineIdentity);
    hash_utils::hashCombine(seed, profileIndex);
    for (auto const& [address, shape] : snapshot.bindings)
    {
        hash_utils::hashCombine(seed, address);
        hash_utils::hashCombine(seed, shape.getNumDims());
        for (int32_t d = 0; d < shape.getNumDims(); ++d)
        {
            hash_utils::hashCombine(seed, shape[d]);
        }
    }
    return seed;
}

} // namespace rt
} // namespace trt_edgellm
