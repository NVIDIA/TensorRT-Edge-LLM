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

#include <cstdint>
#include <cuda_runtime_api.h>

namespace trt_edgellm
{

/*!
 * @brief One sequence's presence, frequency and repetition penalties.
 *
 * A token generated c times, and h when it occurs in the prompt or the output, has its logit x replaced by
 *     x = (repetition != 1 && h) ? (x > 0 ? x / repetition : x * repetition) : x
 *     x -= frequency * c + presence * (c > 0)
 * clamped to the finite float range. The defaults leave every logit unchanged.
 */
struct PenaltyParams
{
    float presence{0.0F};
    float frequency{0.0F};
    float repetition{1.0F};
};

bool operator==(PenaltyParams const& lhs, PenaltyParams const& rhs) noexcept;
bool operator!=(PenaltyParams const& lhs, PenaltyParams const& rhs) noexcept;

//! True when @p params changes some logit.
bool penaltyIsActive(PenaltyParams const& params) noexcept;

//! Draft tokens a verification row can be penalized along. applyPenaltiesVerify refuses a verification wider than
//! this plus its root, so only malformed ancestry walks further, and such a row is left as it is.
inline constexpr int32_t kMaxPenaltyPathTokens = 256;

//! Penalized logits saturate at this magnitude under an extreme repetition. The sampler's softmax subtracts its rounded
//! row max from an unrounded logit / temperature, and 1 / temperature reaches 1000; past about 2e9 that rounding error
//! overflows exp. The bound also keeps a guided mask (kMaskedLogitValue) below every allowed token.
inline constexpr float kMaxPenalizedLogitMagnitude = 1e6F;

/*!
 * @brief One step's penalty table in device memory.
 *
 * Per slot, a CSR range of distinct output-vocabulary tokens with their occurrence counts among the slot's committed
 * output tokens. A prompt token that was never generated has count 0.
 */
struct PenaltyTableView
{
    int32_t const* offsets{nullptr}; //!< [slotCount + 1]
    int32_t const* entries{nullptr}; //!< [2 * offsets[slotCount]]: (token, count) pairs
    float const* params{nullptr};    //!< [3 * slotCount]: presence, frequency, repetition
    int32_t slotCount{0};
};

/*!
 * @brief The draft paths of a speculative verification step, as acceptance walks them.
 *
 * Row r of a slot predicts the token after the committed output and the tokens on its path from node 0, excluding
 * node 0, which is the last committed token and already in the table.
 */
struct PenaltyPathView
{
    int32_t const* nodeTokenIds{nullptr};      //!< [slotCount * rowsPerSlot] full-vocabulary token per node
    int32_t const* parentIds{nullptr};         //!< Same layout; null for a chain, where node r follows node r - 1
    int32_t const* validCounts{nullptr};       //!< [slotCount]; nodes at or past it are left alone; null: all valid
    int32_t const* fullToOutputVocab{nullptr}; //!< [fullVocabSize], -1 when absent; null: identity
    int32_t fullVocabSize{0};
};

/*!
 * @brief Apply each slot's penalties in place to its logits rows.
 *
 * Row r belongs to slot r / rowsPerSlot. Without @p paths every row of a slot sees only its table; with them, a row
 * also counts the tokens on its draft path.
 *
 * @param logits [GPU, Float] [slotCount * rowsPerSlot, vocabSize]
 * @param table Device table of the same step
 * @param rowsPerSlot Logits rows each slot owns
 * @param paths Draft paths of a verification step, or null
 * @param stream CUDA stream
 * @throws std::runtime_error If the shapes disagree or the launch fails
 */
void applyPenalties(rt::Tensor& logits, PenaltyTableView const& table, int32_t rowsPerSlot,
    PenaltyPathView const* paths, cudaStream_t stream);

} // namespace trt_edgellm
