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

#pragma once

#include "common/tensor.h"
#include "runtime/llmRuntimeUtils.h"
#include "runtime/state/pipelineIO.h"
#include "sampler/penaltyKernels.h"

#include <cstdint>
#include <string>
#include <vector>

namespace trt_edgellm
{
namespace rt
{

struct DecodingInferenceContext;
struct SpecVerifyInputs;

/*!
 * @brief Runtime-owned buffers for presence, frequency and repetition penalties.
 *
 * Nothing persists across steps on the GPU: each application rebuilds the table of the rows it penalizes from the
 * context's committed tokens. The table buffers are allocated the first time a penalized row is seen and grow by
 * doubling.
 */
struct Penalty
{
    int32_t outputVocabSize{0};
    std::vector<int32_t> fullToOutputVocabMap; //!< Full token ID to output index, -1 when absent; empty: identity
    Tensor deviceFullToOutputVocabMap;         //!< Device copy for draft paths; empty when fullToOutputVocabMap is
    Tensor deviceTable;                        //!< INT32 [slots + 1 offsets | 2 * entries]
    Tensor hostTable;                          //!< Pinned staging of deviceTable
    Tensor deviceParams;                       //!< FP32 [3 * slots]
    Tensor hostParams;                         //!< Pinned staging of deviceParams
    std::vector<int32_t> entryOfToken;         //!< [outputVocabSize] scratch; -1 outside the slot being built
    AsyncHostStagingFence stagingFence;        //!< The last upload out of hostTable and hostParams
};

/*!
 * @brief Record the logits width and the vocabulary map, uploading a reduced vocabulary's map for draft paths.
 * @param penalty Storage to configure
 * @param outputVocabSize Width of the logits rows penalties apply to
 * @param fullToOutputVocabMap Full token ID to output index, -1 when absent; empty when the output vocabulary is full
 * @param stream CUDA stream of the upload, which has completed when this returns
 */
void configurePenalty(
    Penalty& penalty, int32_t outputVocabSize, std::vector<int32_t> fullToOutputVocabMap, cudaStream_t stream);

//! A request item's penalties.
PenaltyParams penaltyParamsOf(LLMGenerationRequest::Request const& request) noexcept;

//! True when any item of @p request changes a logit.
bool hasPenalties(LLMGenerationRequest const& request) noexcept;

/*!
 * @brief Check @p params against the accepted ranges.
 * @param params Parameters to check
 * @param reason Set to the violation when the check fails
 * @return True when presence and frequency are finite and in [-2, 2] and repetition is finite and positive
 */
bool validatePenaltyParams(PenaltyParams const& params, std::string& reason);

//! Give every slot of a batch built at request start its item's penalties.
void preparePenalties(LLMGenerationRequest const& request, DecodingInferenceContext& context);

/*!
 * @brief Penalize one logits row per active slot: row i belongs to context row i.
 * @param penalty Runtime-owned buffers
 * @param logits [activeBatchSize, vocab] FP32 GPU logits, updated in place
 * @param context Penalties, prompts and committed tokens of the batch
 * @param stream CUDA stream of @p logits
 */
void applyPenalties(Penalty& penalty, Tensor& logits, DecodingInferenceContext const& context, cudaStream_t stream);

/*!
 * @brief Penalize logits rows that sample a selected set of context rows: row i belongs to contextRows[i].
 * @param contextRows Distinct rows in [0, context.activeBatchSize), one per logits row
 */
void applyPenaltiesForRows(Penalty& penalty, Tensor& logits, DecodingInferenceContext const& context,
    std::vector<int32_t> const& contextRows, cudaStream_t stream);

/*!
 * @brief Penalize the rows of a speculative verification: row r belongs to slot r / tokensPerRequest and also counts
 *        the draft tokens on its path, walked the way acceptance walks the verify layout.
 * @param logits [requestCount * tokensPerRequest, vocab] or [requestCount, tokensPerRequest, vocab]
 * @param verify The verification inputs acceptance reads
 */
void applyPenaltiesVerify(Penalty& penalty, Tensor& logits, DecodingInferenceContext const& context,
    SpecVerifyInputs const& verify, cudaStream_t stream);

} // namespace rt
} // namespace trt_edgellm
