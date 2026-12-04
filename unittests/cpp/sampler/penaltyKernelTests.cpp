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

// The penalty kernel against a host reference that applies the formula to every vocabulary entry from the raw
// histories: the table the kernel reads is only a compressed form of them.

#include "common/checkMacros.h"
#include "common/tensor.h"
#include "sampler/penaltyKernels.h"
#include "sampler/sampling.h"
#include "testUtils.h"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <random>
#include <vector>

using namespace trt_edgellm;

namespace
{

constexpr int32_t kVocab{16};

//! One sequence: its parameters and its history in output-vocabulary ids.
struct Slot
{
    PenaltyParams params;
    std::vector<int32_t> prompt;
    std::vector<int32_t> output;
};

//! Draft tokens, laid out as acceptance reads them.
struct Paths
{
    std::vector<int32_t> nodeTokens;  //!< [slots * rowsPerSlot]
    std::vector<int32_t> parents;     //!< Same layout; empty for a chain
    std::vector<int32_t> validCounts; //!< [slots]; empty: every node valid
};

std::vector<float> randomLogits(size_t count, uint32_t seed)
{
    std::mt19937 generator(seed);
    std::uniform_real_distribution<float> distribution(-3.0F, 3.0F);
    std::vector<float> logits(count);
    for (float& logit : logits)
    {
        logit = distribution(generator);
        if (logit == 0.0F)
        {
            logit = 0.5F;
        }
    }
    return logits;
}

//! Draft tokens on the path from node 0 to @p node, node 0 excluded.
std::vector<int32_t> pathOf(Paths const& paths, int32_t slot, int32_t node, int32_t rowsPerSlot)
{
    std::vector<int32_t> tokens;
    int32_t const base = slot * rowsPerSlot;
    for (int32_t current = node; current > 0;
        current = paths.parents.empty() ? current - 1 : paths.parents[static_cast<size_t>(base + current)])
    {
        tokens.push_back(paths.nodeTokens[static_cast<size_t>(base + current)]);
    }
    return tokens;
}

//! The formula applied entry by entry: c counts the output and the row's path, h is membership in either or the prompt;
//! the result is clamped to the finite float range.
std::vector<float> reference(
    std::vector<float> logits, std::vector<Slot> const& slots, int32_t rowsPerSlot, Paths const* paths)
{
    for (int32_t slot = 0; slot < static_cast<int32_t>(slots.size()); ++slot)
    {
        Slot const& s = slots[static_cast<size_t>(slot)];
        for (int32_t node = 0; node < rowsPerSlot; ++node)
        {
            if (paths != nullptr && !paths->validCounts.empty()
                && node >= paths->validCounts[static_cast<size_t>(slot)])
            {
                continue;
            }
            std::vector<int32_t> const path
                = paths == nullptr ? std::vector<int32_t>{} : pathOf(*paths, slot, node, rowsPerSlot);
            float* row = logits.data() + static_cast<size_t>(slot * rowsPerSlot + node) * kVocab;
            for (int32_t token = 0; token < kVocab; ++token)
            {
                auto const occurrences = [token](std::vector<int32_t> const& tokens) {
                    return static_cast<int32_t>(std::count(tokens.begin(), tokens.end(), token));
                };
                int32_t const count = occurrences(s.output) + occurrences(path);
                bool const seen = count > 0 || occurrences(s.prompt) > 0;
                float x = row[token];
                if (s.params.repetition != 1.0F && seen)
                {
                    x = x > 0.0F ? x / s.params.repetition : x * s.params.repetition;
                }
                row[token] = std::clamp(
                    x - s.params.frequency * static_cast<float>(count) - (count > 0 ? s.params.presence : 0.0F),
                    -kMaxPenalizedLogitMagnitude, kMaxPenalizedLogitMagnitude);
            }
        }
    }
    return logits;
}

//! The table the runtime would upload for @p slots: distinct output tokens with their counts, then prompt-only tokens
//! when repetition is on.
void buildTable(std::vector<Slot> const& slots, std::vector<int32_t>& offsets, std::vector<int32_t>& entries,
    std::vector<float>& params)
{
    offsets.clear();
    entries.clear();
    params.clear();
    for (Slot const& slot : slots)
    {
        offsets.push_back(static_cast<int32_t>(entries.size() / 2));
        params.insert(params.end(), {slot.params.presence, slot.params.frequency, slot.params.repetition});
        std::map<int32_t, int32_t> counts;
        for (int32_t const token : slot.output)
        {
            ++counts[token];
        }
        if (slot.params.repetition != 1.0F)
        {
            for (int32_t const token : slot.prompt)
            {
                counts.emplace(token, 0);
            }
        }
        for (auto const& [token, count] : counts)
        {
            entries.insert(entries.end(), {token, count});
        }
    }
    offsets.push_back(static_cast<int32_t>(entries.size() / 2));
}

class PenaltyKernelTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        CUDA_CHECK(cudaStreamCreate(&mStream));
    }

    void TearDown() override
    {
        CUDA_CHECK(cudaStreamDestroy(mStream));
    }

    //! Run the kernel on @p logits and return the result.
    std::vector<float> run(
        std::vector<float> const& logits, std::vector<Slot> const& slots, int32_t rowsPerSlot, Paths const* paths)
    {
        std::vector<int32_t> offsets;
        std::vector<int32_t> entries;
        std::vector<float> params;
        buildTable(slots, offsets, entries, params);
        auto const rows = static_cast<int64_t>(slots.size()) * rowsPerSlot;

        rt::Tensor deviceLogits({rows, kVocab}, rt::DeviceType::kGPU, DataType::kFLOAT, "logits");
        copyHostToDevice(deviceLogits, logits);
        rt::Tensor deviceOffsets = upload(offsets, "offsets");
        // A table without entries still needs a valid pointer.
        rt::Tensor deviceEntries = upload(entries.empty() ? std::vector<int32_t>{0} : entries, "entries");
        rt::Tensor deviceParams(
            {static_cast<int64_t>(params.size())}, rt::DeviceType::kGPU, DataType::kFLOAT, "params");
        copyHostToDevice(deviceParams, params);
        PenaltyTableView const table{deviceOffsets.dataPointer<int32_t>(), deviceEntries.dataPointer<int32_t>(),
            deviceParams.dataPointer<float>(), static_cast<int32_t>(slots.size())};

        rt::Tensor nodeTokens;
        rt::Tensor parents;
        rt::Tensor validCounts;
        PenaltyPathView view;
        if (paths != nullptr)
        {
            nodeTokens = upload(paths->nodeTokens, "nodeTokens");
            view.nodeTokenIds = nodeTokens.dataPointer<int32_t>();
            if (!paths->parents.empty())
            {
                parents = upload(paths->parents, "parents");
                view.parentIds = parents.dataPointer<int32_t>();
            }
            if (!paths->validCounts.empty())
            {
                validCounts = upload(paths->validCounts, "validCounts");
                view.validCounts = validCounts.dataPointer<int32_t>();
            }
        }
        applyPenalties(deviceLogits, table, rowsPerSlot, paths == nullptr ? nullptr : &view, mStream);
        CUDA_CHECK(cudaStreamSynchronize(mStream));
        return copyDeviceToHost<float>(deviceLogits);
    }

    static rt::Tensor upload(std::vector<int32_t> const& values, char const* name)
    {
        rt::Tensor tensor({static_cast<int64_t>(values.size())}, rt::DeviceType::kGPU, DataType::kINT32, name);
        copyHostToDevice(tensor, values);
        return tensor;
    }

    static void expectNear(std::vector<float> const& actual, std::vector<float> const& expected)
    {
        ASSERT_EQ(actual.size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i)
        {
            EXPECT_NEAR(actual[i], expected[i], 1e-5F) << "row " << i / kVocab << " token " << i % kVocab;
        }
    }

    cudaStream_t mStream{};
};

//! Two slots with different parameters and histories, the second penalizing only through repetition on its prompt,
//! plus a slot left at the defaults.
std::vector<Slot> mixedSlots()
{
    return {Slot{PenaltyParams{0.5F, 0.25F, 1.5F}, {9, 2, 5, 2}, {7, 3, 3}},
        Slot{PenaltyParams{-0.5F, 1.0F, 0.8F}, {7, 7, 11}, {8}}, Slot{PenaltyParams{}, {1, 2}, {1, 1}}};
}

// Given three slots with mixed parameters, positive and negative logits, and one logits row per slot
// When the kernel runs without draft paths
// Then every entry matches the formula over the slot's prompt and output, and the default slot is untouched
TEST_F(PenaltyKernelTest, MatchesTheReferenceForOneRowPerSlot)
{
    auto const slots = mixedSlots();
    auto const logits = randomLogits(slots.size() * kVocab, 1U);
    auto const expected = reference(logits, slots, 1, nullptr);
    ASSERT_NE(expected, logits) << "the fixture must penalize something";
    expectNear(run(logits, slots, 1, nullptr), expected);
}

// Given a verify tree whose sibling branches carry the same token (tokens {0,7,8,7,9,9}, parents {-1,0,1,0,3,2}),
// the same tree for a second slot whose last two nodes are padding, and a default third slot
// When the kernel runs over every verify row
// Then each row counts exactly the tokens on its own root path, never a sibling branch's, padding rows are untouched
TEST_F(PenaltyKernelTest, CountsEachTreeRowAlongItsOwnPath)
{
    constexpr int32_t kWidth{6};
    auto const slots = mixedSlots();
    std::vector<int32_t> const tokens{0, 7, 8, 7, 9, 9};
    std::vector<int32_t> const parents{-1, 0, 1, 0, 3, 2};
    Paths paths;
    for (size_t slot = 0; slot < slots.size(); ++slot)
    {
        paths.nodeTokens.insert(paths.nodeTokens.end(), tokens.begin(), tokens.end());
        paths.parents.insert(paths.parents.end(), parents.begin(), parents.end());
    }
    paths.validCounts = {kWidth, 4, kWidth};
    auto const logits = randomLogits(slots.size() * kWidth * kVocab, 2U);
    auto const expected = reference(logits, slots, kWidth, &paths);
    expectNear(run(logits, slots, kWidth, &paths), expected);
}

// Given a chain whose draft repeats a token (positions {0,5,5,6,5,2}) for two penalized slots, the second of which
//       already generated that token
// When the kernel runs over every verify row
// Then row r counts positions 1..r, so a token repeated on the path is counted once per occurrence and penalized once
TEST_F(PenaltyKernelTest, CountsEachChainRowAlongItsPrefix)
{
    constexpr int32_t kWidth{6};
    std::vector<Slot> const slots{
        Slot{PenaltyParams{1.0F, 0.5F, 1.25F}, {4}, {6}}, Slot{PenaltyParams{0.25F, -0.75F, 1.0F}, {}, {5}}};
    std::vector<int32_t> const tokens{0, 5, 5, 6, 5, 2};
    Paths paths;
    paths.nodeTokens = tokens;
    paths.nodeTokens.insert(paths.nodeTokens.end(), tokens.begin(), tokens.end());
    auto const logits = randomLogits(slots.size() * kWidth * kVocab, 3U);
    auto const expected = reference(logits, slots, kWidth, &paths);
    expectNear(run(logits, slots, kWidth, &paths), expected);
}

// Given repetition penalties of 1e-37 and 1e37, both admitted by validation, on prompt tokens with logits +100 and -100
// When the kernel runs
// Then +100 / 1e-37 and -100 * 1e37 saturate at kMaxPenalizedLogitMagnitude of their sign, which the sampler's softmax
// handles at any temperature and which stays above the guided mask value
TEST_F(PenaltyKernelTest, SaturatesInsteadOfOverflowingUnderExtremeRepetition)
{
    std::vector<Slot> const slots{
        Slot{PenaltyParams{0.0F, 0.0F, 1e-37F}, {1, 2}, {}}, Slot{PenaltyParams{0.0F, 0.0F, 1e37F}, {1, 2}, {}}};
    std::vector<float> logits(slots.size() * kVocab, 0.5F);
    for (size_t slot = 0; slot < slots.size(); ++slot)
    {
        logits[slot * kVocab + 1] = 100.0F;
        logits[slot * kVocab + 2] = -100.0F;
    }
    auto const actual = run(logits, slots, 1, nullptr);
    EXPECT_EQ(actual[1], kMaxPenalizedLogitMagnitude);
    EXPECT_EQ(actual[kVocab + 2], -kMaxPenalizedLogitMagnitude);
    EXPECT_GT(actual[kVocab + 2], kMaskedLogitValue);
    expectNear(actual, reference(logits, slots, 1, nullptr));
}

} // namespace
