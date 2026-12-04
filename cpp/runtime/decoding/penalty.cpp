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

#include "runtime/decoding/penalty.h"

#include "common/checkMacros.h"
#include "common/cudaUtils.h"
#include "common/inputLimits.h"
#include "common/stringUtils.h"
#include "runtime/decoding/specDecodeUtils.h"
#include "runtime/state/decodingInferenceContext.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>

namespace trt_edgellm
{
namespace rt
{
namespace
{

constexpr int64_t kPARAMS_PER_SLOT = 3;
constexpr int64_t kINTS_PER_ENTRY = 2;

//! The logits column of a committed token, or -1 when the output vocabulary has none.
int32_t outputIndexOf(Penalty const& penalty, int32_t token) noexcept
{
    if (penalty.fullToOutputVocabMap.empty())
    {
        return token >= 0 && token < penalty.outputVocabSize ? token : -1;
    }
    return token >= 0 && static_cast<size_t>(token) < penalty.fullToOutputVocabMap.size()
        ? penalty.fullToOutputVocabMap[static_cast<size_t>(token)]
        : -1;
}

//! Shape @p tensor as [elements], reallocating at twice the need when it is too small.
void reserve(Tensor& tensor, int64_t elements, DeviceType device, DataType type, char const* name)
{
    int64_t const bytes = elements * static_cast<int64_t>(utils::getTypeSize(type));
    if (tensor.isEmpty() || tensor.getMemoryCapacity() < bytes)
    {
        tensor = Tensor({std::max<int64_t>(2 * elements, 1)}, device, type, name);
    }
    check::check(tensor.reshape({elements}), "Tensor reshape failed");
}

//! The slots of one application and the context row each penalizes.
struct SlotRows
{
    std::vector<int32_t> const* contextRows{nullptr}; //!< Null: slot i is context row i
    int32_t count{0};

    size_t at(int32_t slot) const noexcept
    {
        return static_cast<size_t>(contextRows == nullptr ? slot : (*contextRows)[static_cast<size_t>(slot)]);
    }
};

//! Build and upload the table of @p slots, then launch. Nothing is uploaded or launched when no slot is penalized.
void penalizeSlots(Penalty& penalty, Tensor& logits, DecodingInferenceContext const& context, SlotRows const& slots,
    int32_t rowsPerSlot, PenaltyPathView const* paths, cudaStream_t stream)
{
    size_t const activeRows = static_cast<size_t>(context.activeBatchSize);
    check::check(context.penaltyParams.size() >= activeRows && context.tokenIds.size() >= activeRows
            && context.currentGenerateLengths.size() >= activeRows && context.rawBatchedInputIds.size() >= activeRows,
        "Penalty slot state does not cover the active batch");
    check::check(penalty.outputVocabSize > 0, "Penalties were applied before the runtime configured them");

    int64_t entryBound = 0;
    bool anyPenalized = false;
    for (int32_t slot = 0; slot < slots.count; ++slot)
    {
        size_t const row = slots.at(slot);
        PenaltyParams const& params = context.penaltyParams[row];
        if (!penaltyIsActive(params))
        {
            continue;
        }
        anyPenalized = true;
        entryBound += std::min(static_cast<int64_t>(context.currentGenerateLengths[row]),
            static_cast<int64_t>(context.tokenIds[row].size()));
        if (params.repetition != 1.0F)
        {
            entryBound += static_cast<int64_t>(context.rawBatchedInputIds[row].size());
        }
    }
    if (!anyPenalized)
    {
        return;
    }

    // The previous upload read these pinned buffers; it must land before they are rewritten.
    penalty.stagingFence.wait();
    int64_t const tableBound = slots.count + 1 + kINTS_PER_ENTRY * entryBound;
    int64_t const paramCount = kPARAMS_PER_SLOT * slots.count;
    reserve(penalty.hostTable, tableBound, DeviceType::kCPU, DataType::kINT32, "Penalty::hostTable");
    reserve(penalty.deviceTable, tableBound, DeviceType::kGPU, DataType::kINT32, "Penalty::deviceTable");
    reserve(penalty.hostParams, paramCount, DeviceType::kCPU, DataType::kFLOAT, "Penalty::hostParams");
    reserve(penalty.deviceParams, paramCount, DeviceType::kGPU, DataType::kFLOAT, "Penalty::deviceParams");
    if (penalty.entryOfToken.size() != static_cast<size_t>(penalty.outputVocabSize))
    {
        penalty.entryOfToken.assign(static_cast<size_t>(penalty.outputVocabSize), -1);
    }

    int32_t* const offsets = penalty.hostTable.dataPointer<int32_t>();
    int32_t* const entries = offsets + slots.count + 1;
    float* const params = penalty.hostParams.dataPointer<float>();
    int32_t entryCount = 0;
    for (int32_t slot = 0; slot < slots.count; ++slot)
    {
        size_t const row = slots.at(slot);
        PenaltyParams const& slotParams = context.penaltyParams[row];
        offsets[slot] = entryCount;
        params[kPARAMS_PER_SLOT * slot] = slotParams.presence;
        params[kPARAMS_PER_SLOT * slot + 1] = slotParams.frequency;
        params[kPARAMS_PER_SLOT * slot + 2] = slotParams.repetition;
        if (!penaltyIsActive(slotParams))
        {
            continue;
        }
        int32_t const slotBegin = entryCount;
        auto const count = [&](int32_t token, int32_t occurrences) {
            int32_t const column = outputIndexOf(penalty, token);
            if (column < 0)
            {
                return;
            }
            int32_t& entry = penalty.entryOfToken[static_cast<size_t>(column)];
            if (entry < 0)
            {
                entry = entryCount++;
                entries[kINTS_PER_ENTRY * entry] = column;
                entries[kINTS_PER_ENTRY * entry + 1] = 0;
            }
            entries[kINTS_PER_ENTRY * entry + 1] += occurrences;
        };
        // The output is the tail of the working history; the prompt has to come from the raw input, since the
        // history starts after a reused prefix.
        std::vector<int32_t> const& tokens = context.tokenIds[row];
        size_t const generated
            = std::min(static_cast<size_t>(std::max(context.currentGenerateLengths[row], 0)), tokens.size());
        for (size_t position = tokens.size() - generated; position < tokens.size(); ++position)
        {
            count(tokens[position], 1);
        }
        if (slotParams.repetition != 1.0F)
        {
            for (int32_t const token : context.rawBatchedInputIds[row])
            {
                count(token, 0);
            }
        }
        for (int32_t entry = slotBegin; entry < entryCount; ++entry)
        {
            penalty.entryOfToken[static_cast<size_t>(entries[kINTS_PER_ENTRY * entry])] = -1;
        }
    }
    offsets[slots.count] = entryCount;

    int64_t const tableInts = slots.count + 1 + kINTS_PER_ENTRY * entryCount;
    CUDA_CHECK(cudaMemcpyAsync(penalty.deviceTable.rawPointer(), penalty.hostTable.rawPointer(),
        static_cast<size_t>(tableInts) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(penalty.deviceParams.rawPointer(), penalty.hostParams.rawPointer(),
        static_cast<size_t>(paramCount) * sizeof(float), cudaMemcpyHostToDevice, stream));
    penalty.stagingFence.record(stream);

    int32_t const* const deviceOffsets = penalty.deviceTable.dataPointer<int32_t>();
    PenaltyTableView const table{
        deviceOffsets, deviceOffsets + slots.count + 1, penalty.deviceParams.dataPointer<float>(), slots.count};
    ::trt_edgellm::applyPenalties(logits, table, rowsPerSlot, paths, stream);
}

} // namespace

void configurePenalty(
    Penalty& penalty, int32_t outputVocabSize, std::vector<int32_t> fullToOutputVocabMap, cudaStream_t stream)
{
    check::check(outputVocabSize > 0, "Penalty output vocabulary size must be positive");
    penalty.outputVocabSize = outputVocabSize;
    penalty.fullToOutputVocabMap = std::move(fullToOutputVocabMap);
    penalty.deviceFullToOutputVocabMap = Tensor{};
    penalty.entryOfToken.clear();
    if (penalty.fullToOutputVocabMap.empty())
    {
        return;
    }
    penalty.deviceFullToOutputVocabMap = Tensor({static_cast<int64_t>(penalty.fullToOutputVocabMap.size())},
        DeviceType::kGPU, DataType::kINT32, "Penalty::deviceFullToOutputVocabMap");
    CUDA_CHECK(cudaMemcpyAsync(penalty.deviceFullToOutputVocabMap.rawPointer(), penalty.fullToOutputVocabMap.data(),
        penalty.fullToOutputVocabMap.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    // Requests may run on other streams, which do not wait for this one.
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

PenaltyParams penaltyParamsOf(LLMGenerationRequest::Request const& request) noexcept
{
    return PenaltyParams{request.presencePenalty, request.frequencyPenalty, request.repetitionPenalty};
}

bool hasPenalties(LLMGenerationRequest const& request) noexcept
{
    return std::any_of(request.requests.begin(), request.requests.end(),
        [](auto const& item) { return penaltyIsActive(penaltyParamsOf(item)); });
}

bool validatePenaltyParams(PenaltyParams const& params, std::string& reason)
{
    auto const additiveInRange = [](float value) {
        return std::isfinite(value) && value >= limits::security::kMinPresenceFrequencyPenalty
            && value <= limits::security::kMaxPresenceFrequencyPenalty;
    };
    if (!additiveInRange(params.presence) || !additiveInRange(params.frequency))
    {
        reason
            = format::fmtstr("presence_penalty and frequency_penalty must be finite and in [%.1f, %.1f], got %f and %f",
                limits::security::kMinPresenceFrequencyPenalty, limits::security::kMaxPresenceFrequencyPenalty,
                static_cast<double>(params.presence), static_cast<double>(params.frequency));
        return false;
    }
    if (!std::isfinite(params.repetition) || params.repetition <= 0.0F)
    {
        reason = format::fmtstr(
            "repetition_penalty must be finite and positive, got %f", static_cast<double>(params.repetition));
        return false;
    }
    return true;
}

void preparePenalties(LLMGenerationRequest const& request, DecodingInferenceContext& context)
{
    check::check(request.requests.size() >= static_cast<size_t>(context.activeBatchSize),
        "Penalties need one request item per slot");
    context.penaltyParams.assign(static_cast<size_t>(context.activeBatchSize), PenaltyParams{});
    context.hasPenalty = false;
    for (int32_t slot = 0; slot < context.activeBatchSize; ++slot)
    {
        PenaltyParams const params = penaltyParamsOf(request.requests[static_cast<size_t>(slot)]);
        context.penaltyParams[static_cast<size_t>(slot)] = params;
        context.hasPenalty = context.hasPenalty || penaltyIsActive(params);
    }
}

void applyPenalties(Penalty& penalty, Tensor& logits, DecodingInferenceContext const& context, cudaStream_t stream)
{
    auto const shape = logits.getShape();
    check::check(shape.getNumDims() == 2 && shape[0] == context.activeBatchSize,
        "Penalties expect one [vocab] logits row per active slot");
    penalizeSlots(penalty, logits, context, SlotRows{nullptr, context.activeBatchSize}, 1, nullptr, stream);
}

void applyPenaltiesForRows(Penalty& penalty, Tensor& logits, DecodingInferenceContext const& context,
    std::vector<int32_t> const& contextRows, cudaStream_t stream)
{
    auto const shape = logits.getShape();
    check::check(shape.getNumDims() == 2 && shape[0] == static_cast<int64_t>(contextRows.size()),
        "Row-set penalties expect one [vocab] logits row per selected context row");
    context.checkRowSet(contextRows);
    penalizeSlots(
        penalty, logits, context, SlotRows{&contextRows, static_cast<int32_t>(contextRows.size())}, 1, nullptr, stream);
}

void applyPenaltiesVerify(Penalty& penalty, Tensor& logits, DecodingInferenceContext const& context,
    SpecVerifyInputs const& verify, cudaStream_t stream)
{
    int32_t const slots = verify.requestCount;
    int32_t const width = verify.tokensPerRequest;
    check::check(slots == context.activeBatchSize && width > 0, "Verify penalties expect one slot per active row");
    int64_t const rows = static_cast<int64_t>(slots) * width;
    check::check(verify.tokenIds.getDeviceType() == DeviceType::kGPU
            && verify.tokenIds.getDataType() == DataType::kINT32 && verify.tokenIds.getShape().volume() == rows,
        "Verify penalties need one GPU INT32 token per verify row");
    bool const tree = verify.layout == SpecVerifyLayout::kTree;
    check::check(!tree || verify.parentIds != nullptr, "Tree verify penalties need parent IDs");
    check::check(!tree || verify.parentIds->getShape().volume() == rows, "Verify parents must cover every row");
    check::check(
        verify.executionValidTokenCounts == nullptr || verify.executionValidTokenCounts->getShape().volume() >= slots,
        "Verify valid counts must cover every slot");

    PenaltyPathView paths{verify.tokenIds.dataPointer<int32_t>(),
        tree ? verify.parentIds->dataPointer<int32_t>() : nullptr,
        verify.executionValidTokenCounts == nullptr ? nullptr
                                                    : verify.executionValidTokenCounts->dataPointer<int32_t>(),
        nullptr, 0};
    bool anyPenalized = false;
    for (int32_t slot = 0; slot < slots; ++slot)
    {
        anyPenalized = anyPenalized || penaltyIsActive(context.penaltyParams[static_cast<size_t>(slot)]);
    }
    // The deepest node of a slot is width - 1, so this bounds every draft path the kernel walks.
    check::check(!anyPenalized || width - 1 <= kMaxPenaltyPathTokens,
        "Penalized verification is " + std::to_string(width) + " rows wide; draft paths beyond "
            + std::to_string(kMaxPenaltyPathTokens) + " tokens are not supported");
    if (!penalty.fullToOutputVocabMap.empty())
    {
        // Draft tokens are full-vocabulary ids, so the kernel needs the map a reduced output vocabulary implies.
        paths.fullToOutputVocab = penalty.deviceFullToOutputVocabMap.dataPointer<int32_t>();
        paths.fullVocabSize = static_cast<int32_t>(penalty.fullToOutputVocabMap.size());
    }

    auto const shape = logits.getShape();
    check::check((shape.getNumDims() == 2 && shape[0] == rows)
            || (shape.getNumDims() == 3 && shape[0] == slots && shape[1] == width),
        "Verify penalties expect [slots * width, vocab] or [slots, width, vocab] logits");
    if (shape.getNumDims() == 3)
    {
        check::check(logits.reshape({rows, shape[2]}), "Tensor reshape failed");
    }
    penalizeSlots(penalty, logits, context, SlotRows{nullptr, slots}, width, &paths, stream);
    if (shape.getNumDims() == 3)
    {
        check::check(logits.reshape(shape), "Tensor reshape failed");
    }
}

} // namespace rt
} // namespace trt_edgellm
