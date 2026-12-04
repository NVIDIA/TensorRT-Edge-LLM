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

// What greedy decoding with presence, frequency and repetition penalties must produce over a substitute engine,
// computed on the host one token at a time: the vanilla semantics every decoding path is held to.

#include "sampler/penaltyKernels.h"
#include "substituteEngine.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace substitute_engine
{

//! The row fakeLogit() describes for @p winner.
inline std::vector<float> fakeLogitRow(int32_t winner)
{
    std::vector<float> row(static_cast<size_t>(kVocabSize));
    for (int64_t token = 0; token < kVocabSize; ++token)
    {
        row[static_cast<size_t>(token)] = fakeLogit(token, winner);
    }
    return row;
}

//! The token greedy decoding takes from @p row for a sequence with @p prompt that has generated @p output.
inline int32_t penalizedArgmax(std::vector<float> const& row, std::vector<int32_t> const& prompt,
    std::vector<int32_t> const& output, trt_edgellm::PenaltyParams const& params)
{
    int32_t best = -1;
    float bestValue = -std::numeric_limits<float>::infinity();
    for (int32_t token = 0; token < static_cast<int32_t>(row.size()); ++token)
    {
        auto const count = static_cast<int32_t>(std::count(output.begin(), output.end(), token));
        bool const seen = count > 0 || std::find(prompt.begin(), prompt.end(), token) != prompt.end();
        float value = row[static_cast<size_t>(token)];
        if (params.repetition != 1.0F && seen)
        {
            value = value > 0.0F ? value / params.repetition : value * params.repetition;
        }
        value -= params.frequency * static_cast<float>(count) + (count > 0 ? params.presence : 0.0F);
        if (value > bestValue)
        {
            best = token;
            bestValue = value;
        }
    }
    return best;
}

//! Greedy decoding of @p length tokens after @p prompt, where the row predicting the token after the one at position
//! p is @p rowAfter(token, p). Stops after EOS (id 1), as the runtime does.
template <typename RowAfter>
std::vector<int32_t> penalizedGreedy(
    std::vector<int32_t> const& prompt, int64_t length, trt_edgellm::PenaltyParams const& params, RowAfter&& rowAfter)
{
    std::vector<int32_t> output;
    int32_t token = prompt.back();
    auto position = static_cast<int32_t>(prompt.size()) - 1;
    for (int64_t step = 0; step < length && token != 1; ++step)
    {
        token = penalizedArgmax(rowAfter(token, position++), prompt, output, params);
        output.push_back(token);
    }
    return output;
}

} // namespace substitute_engine
