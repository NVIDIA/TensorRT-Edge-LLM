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

// Which committed tokens each application of the penalties counts, read off the logits it changes. Every row starts
// at the same value, so a changed entry names a counted token and its new value says how often it was counted. The
// last case pins the ranges request penalties are validated against.

#include "common/checkMacros.h"
#include "runtime/decoding/penalty.h"
#include "runtime/decoding/specDecodeUtils.h"
#include "runtime/state/decodingInferenceContext.h"
#include "testUtils.h"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

using namespace trt_edgellm;

namespace
{

constexpr int32_t kVocab{12};
constexpr float kLogit{1.0F};

class PenaltyTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        CUDA_CHECK(cudaStreamCreate(&mStream));
        rt::configurePenalty(mPenalty, kVocab, {}, mStream);
    }

    void TearDown() override
    {
        CUDA_CHECK(cudaStreamDestroy(mStream));
    }

    //! A batch whose slot i has prompt prompts[i] and working history histories[i], the last generated[i] tokens of
    //! which were generated.
    rt::DecodingInferenceContext makeContext(std::vector<std::vector<int32_t>> const& prompts,
        std::vector<std::vector<int32_t>> const& histories, std::vector<int32_t> const& generated,
        std::vector<PenaltyParams> const& params)
    {
        rt::DecodingInferenceContext context;
        auto const slots = static_cast<int32_t>(prompts.size());
        context.initialize(slots, 8, std::nullopt, rt::OptionalInputTensors{}, "", mStream);
        context.rawBatchedInputIds = prompts;
        context.tokenIds = histories;
        context.currentGenerateLengths = generated;
        context.penaltyParams = params;
        context.hasPenalty = true;
        return context;
    }

    //! Rows of kLogit, penalized through @p apply, read back.
    template <typename Apply>
    std::vector<float> penalized(int64_t rows, Apply&& apply)
    {
        rt::Tensor logits({rows, kVocab}, rt::DeviceType::kGPU, DataType::kFLOAT, "logits");
        copyHostToDevice(logits, std::vector<float>(static_cast<size_t>(rows * kVocab), kLogit));
        apply(logits);
        CUDA_CHECK(cudaStreamSynchronize(mStream));
        return copyDeviceToHost<float>(logits);
    }

    //! Row @p row of kLogit with @p changes applied.
    static std::vector<float> expectedRow(std::vector<std::pair<int32_t, float>> const& changes)
    {
        std::vector<float> row(kVocab, kLogit);
        for (auto const& [token, value] : changes)
        {
            row[static_cast<size_t>(token)] = value;
        }
        return row;
    }

    static std::vector<float> rowOf(std::vector<float> const& logits, int32_t row)
    {
        return {logits.begin() + row * kVocab, logits.begin() + (row + 1) * kVocab};
    }

    cudaStream_t mStream{};
    rt::Penalty mPenalty;
};

// Given a slot whose working history starts after a reused prompt prefix and ends in three generated tokens
// When presence and frequency penalties are applied, and then repetition alone
// Then the first counts only the generated tail, with multiplicity, and leaves prompt tokens alone even where they
//      sit in the working history; the second scales every prompt token, the reused prefix included, and the output
TEST_F(PenaltyTest, CountsTheGeneratedTailAndThePromptOnlyUnderRepetition)
{
    std::vector<std::vector<int32_t>> const prompts{{4, 5, 6}};
    std::vector<std::vector<int32_t>> const histories{{5, 6, 8, 8, 9}};
    auto context = makeContext(prompts, histories, {3}, {PenaltyParams{0.5F, 0.25F, 1.0F}});
    auto const additive
        = penalized(1, [&](rt::Tensor& logits) { rt::applyPenalties(mPenalty, logits, context, mStream); });
    EXPECT_EQ(additive, expectedRow({{8, kLogit - 0.5F - 2 * 0.25F}, {9, kLogit - 0.5F - 0.25F}}));

    context.penaltyParams = {PenaltyParams{0.0F, 0.0F, 2.0F}};
    auto const repetition
        = penalized(1, [&](rt::Tensor& logits) { rt::applyPenalties(mPenalty, logits, context, mStream); });
    float const scaled = kLogit / 2.0F;
    EXPECT_EQ(repetition, expectedRow({{4, scaled}, {5, scaled}, {6, scaled}, {8, scaled}, {9, scaled}}));
}

// Given a reduced output vocabulary that keeps full ids 20 and 30 at columns 2 and 3 and drops full id 25
// When a slot that generated 30, 25, 30 and prompted with 20 and 25 is penalized
// Then the kept tokens are counted at their columns and the dropped one changes nothing
TEST_F(PenaltyTest, CountsAtOutputColumnsAndDropsTokensTheReducedVocabularyLacks)
{
    std::vector<int32_t> fullToOutput(40, -1);
    fullToOutput[20] = 2;
    fullToOutput[30] = 3;
    rt::configurePenalty(mPenalty, kVocab, fullToOutput, mStream);
    auto context = makeContext({{20, 25}}, {{20, 25, 30, 25, 30}}, {3}, {PenaltyParams{0.0F, 1.0F, 4.0F}});
    auto const logits
        = penalized(1, [&](rt::Tensor& tensor) { rt::applyPenalties(mPenalty, tensor, context, mStream); });
    EXPECT_EQ(logits, expectedRow({{2, kLogit / 4.0F}, {3, kLogit / 4.0F - 2.0F}}));
}

// Given a slot penalized after generating 8 then 9
// When its last token is rolled back and replaced by 10, as a jump-forward re-encoding does, and it is penalized again
// Then the second application counts 8 and 10 and no longer 9
TEST_F(PenaltyTest, RebuildsFromTheHistoryAfterARollback)
{
    auto context = makeContext({{4}}, {{4, 8, 9}}, {2}, {PenaltyParams{1.0F, 0.0F, 1.0F}});
    auto const before
        = penalized(1, [&](rt::Tensor& logits) { rt::applyPenalties(mPenalty, logits, context, mStream); });
    EXPECT_EQ(before, expectedRow({{8, kLogit - 1.0F}, {9, kLogit - 1.0F}}));

    context.tokenIds[0].pop_back();
    context.tokenIds[0].push_back(10);
    auto const after
        = penalized(1, [&](rt::Tensor& logits) { rt::applyPenalties(mPenalty, logits, context, mStream); });
    EXPECT_EQ(after, expectedRow({{8, kLogit - 1.0F}, {10, kLogit - 1.0F}}));
}

// Given two slots penalized in one application that share tokens: both generated 5, the first twice, and both
//       prompted with 3 under repetition
// When their rows are penalized
// Then each row counts only its own slot's occurrences
TEST_F(PenaltyTest, SlotsSharingATokenEachCountTheirOwn)
{
    auto context = makeContext(
        {{3}, {3}}, {{3, 5, 5}, {3, 5}}, {2, 1}, {PenaltyParams{0.0F, 1.0F, 2.0F}, PenaltyParams{0.0F, 1.0F, 2.0F}});
    auto const logits
        = penalized(2, [&](rt::Tensor& tensor) { rt::applyPenalties(mPenalty, tensor, context, mStream); });
    EXPECT_EQ(rowOf(logits, 0), expectedRow({{3, kLogit / 2.0F}, {5, kLogit / 2.0F - 2.0F}}));
    EXPECT_EQ(rowOf(logits, 1), expectedRow({{3, kLogit / 2.0F}, {5, kLogit / 2.0F - 1.0F}}));
}

// Given a chain verification whose ancestry tensor holds a tree that is not the chain, as on a deployment that builds
// tree metadata but accepts by position, and [slots, width, vocab] logits
// When it is penalized
// Then row r counts the drafts at positions 1..r, nodes past the slot's valid count are untouched, and the logits
//      keep their shape
TEST_F(PenaltyTest, VerifyRowsOfAChainFollowPositionsNotTheAncestryTensor)
{
    constexpr int32_t kWidth{3};
    auto context = makeContext({{1}}, {{1, 2}}, {1}, {PenaltyParams{0.0F, 1.0F, 1.0F}});
    rt::Tensor tokens({1, kWidth}, rt::DeviceType::kGPU, DataType::kINT32, "tokens");
    copyHostToDevice<int32_t>(tokens, {2, 6, 7});
    rt::Tensor parents({kWidth}, rt::DeviceType::kGPU, DataType::kINT32, "parents");
    copyHostToDevice<int32_t>(parents, {-1, 0, 0});
    rt::Tensor depths({kWidth}, rt::DeviceType::kGPU, DataType::kINT32, "depths");
    copyHostToDevice<int32_t>(depths, {0, 1, 1});
    rt::Tensor validCounts({1}, rt::DeviceType::kGPU, DataType::kINT32, "validCounts");
    copyHostToDevice<int32_t>(validCounts, {kWidth});
    rt::SpecVerifyInputs const verify{
        tokens, &validCounts, &parents, &depths, 1, kWidth, kWidth, rt::SpecVerifyLayout::kChain, true};

    rt::Tensor logits({1, kWidth, kVocab}, rt::DeviceType::kGPU, DataType::kFLOAT, "logits");
    copyHostToDevice(logits, std::vector<float>(static_cast<size_t>(kWidth * kVocab), kLogit));
    rt::applyPenaltiesVerify(mPenalty, logits, context, verify, mStream);
    CUDA_CHECK(cudaStreamSynchronize(mStream));
    EXPECT_EQ(logits.getShape().getNumDims(), 3);
    auto const values = copyDeviceToHost<float>(logits);
    EXPECT_EQ(rowOf(values, 0), expectedRow({{2, kLogit - 1.0F}}));
    EXPECT_EQ(rowOf(values, 1), expectedRow({{2, kLogit - 1.0F}, {6, kLogit - 1.0F}}));
    EXPECT_EQ(rowOf(values, 2), expectedRow({{2, kLogit - 1.0F}, {6, kLogit - 1.0F}, {7, kLogit - 1.0F}}));

    copyHostToDevice<int32_t>(validCounts, {2});
    copyHostToDevice(logits, std::vector<float>(static_cast<size_t>(kWidth * kVocab), kLogit));
    rt::applyPenaltiesVerify(mPenalty, logits, context, verify, mStream);
    CUDA_CHECK(cudaStreamSynchronize(mStream));
    EXPECT_EQ(rowOf(copyDeviceToHost<float>(logits), 2), expectedRow({}));
}

// Given a reduced output vocabulary that keeps full ids 30, 31, 33 and 34 at columns 3 to 6 and drops full id 9, a slot
//       that generated 30, and a verification tree in full ids whose node 3 hangs off node 1 rather than off node 2
//       before it, and whose node 4 is the dropped 9 under node 2, with node 5 a 31 under it
// When it is penalized
// Then every row counts its own ancestry at output columns: row 2 only draft 33, row 3 drafts 34 and 31; the dropped
//      draft changes nothing, so row 4 matches row 2 and row 5 counts 33 and 31 past it
TEST_F(PenaltyTest, VerifyRowsOfATreeFollowTheirAncestryAtOutputColumns)
{
    constexpr int32_t kWidth{6};
    std::vector<int32_t> fullToOutput(40, -1);
    fullToOutput[30] = 3;
    fullToOutput[31] = 4;
    fullToOutput[33] = 5;
    fullToOutput[34] = 6;
    rt::configurePenalty(mPenalty, kVocab, fullToOutput, mStream);
    auto context = makeContext({{20}}, {{20, 30}}, {1}, {PenaltyParams{0.0F, 1.0F, 1.0F}});
    rt::Tensor tokens({1, kWidth}, rt::DeviceType::kGPU, DataType::kINT32, "tokens");
    copyHostToDevice<int32_t>(tokens, {30, 31, 33, 34, 9, 31});
    rt::Tensor parents({kWidth}, rt::DeviceType::kGPU, DataType::kINT32, "parents");
    copyHostToDevice<int32_t>(parents, {-1, 0, 0, 1, 2, 4});
    rt::SpecVerifyInputs const verify{
        tokens, nullptr, &parents, nullptr, 1, kWidth, 4, rt::SpecVerifyLayout::kTree, true};

    auto const values = penalized(
        kWidth, [&](rt::Tensor& logits) { rt::applyPenaltiesVerify(mPenalty, logits, context, verify, mStream); });
    float const once = kLogit - 1.0F;
    EXPECT_EQ(rowOf(values, 0), expectedRow({{3, once}}));
    EXPECT_EQ(rowOf(values, 1), expectedRow({{3, once}, {4, once}}));
    EXPECT_EQ(rowOf(values, 2), expectedRow({{3, once}, {5, once}}));
    EXPECT_EQ(rowOf(values, 3), expectedRow({{3, once}, {4, once}, {6, once}}));
    EXPECT_EQ(rowOf(values, 4), expectedRow({{3, once}, {5, once}}));
    EXPECT_EQ(rowOf(values, 5), expectedRow({{3, once}, {4, once}, {5, once}}));
}

// Given penalties at the ends of their ranges, repetition at 1e-37 and 1e37, and values past the ends, one field at a
//       time
// When each is validated
// Then the ends pass, and anything past them, not finite, or a repetition that is not positive fails with a reason
TEST(PenaltyValidationTest, AcceptsTheEndsOfEachRangeAndNothingPastThem)
{
    for (PenaltyParams const& params : {PenaltyParams{2.0F, -2.0F, 1e-37F}, PenaltyParams{-2.0F, 2.0F, 1e37F}})
    {
        std::string reason;
        EXPECT_TRUE(rt::validatePenaltyParams(params, reason)) << reason;
    }
    float const nan = std::numeric_limits<float>::quiet_NaN();
    float const inf = std::numeric_limits<float>::infinity();
    for (PenaltyParams const& params : {PenaltyParams{2.01F, 0.0F, 1.0F}, PenaltyParams{-2.01F, 0.0F, 1.0F},
             PenaltyParams{nan, 0.0F, 1.0F}, PenaltyParams{0.0F, 2.01F, 1.0F}, PenaltyParams{0.0F, -2.01F, 1.0F},
             PenaltyParams{0.0F, inf, 1.0F}, PenaltyParams{0.0F, 0.0F, 0.0F}, PenaltyParams{0.0F, 0.0F, -1.0F},
             PenaltyParams{0.0F, 0.0F, nan}, PenaltyParams{0.0F, 0.0F, inf}})
    {
        SCOPED_TRACE(::testing::Message() << params.presence << ", " << params.frequency << ", " << params.repetition);
        std::string reason;
        EXPECT_FALSE(rt::validatePenaltyParams(params, reason));
        EXPECT_FALSE(reason.empty());
    }
}

} // namespace
