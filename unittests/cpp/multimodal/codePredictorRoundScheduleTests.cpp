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

#include "multimodal/qwen3_omni/codePredictor.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

using trt_edgellm::rt::qwen3_omni::cpSpecDecidedDrafts;

// Given frames whose rows each commit a random 1..window codes per round, for cohorts of 1..4 rows, verify windows of
//       2..8, and 15- and 31-code frames
// When the rounds are scheduled as the code predictor schedules them: a round goes out ahead of the readbacks in
//      flight whenever cpSpecDecidedDrafts decides its width, else after the oldest readback, else after all of them
// Then every round drafts what the frame's exact state before it calls for, some rounds go out ahead of a readback,
//      and the frame stops exactly when every row holds all its codes
TEST(CodePredictorRoundSchedule, RoundsIssuedAheadDraftWhatTheExactStateCallsFor)
{
    int32_t aheadRounds = 0;
    for (int32_t numCodes : {15, 31})
    {
        for (int32_t window = 2; window <= 8; ++window)
        {
            for (int32_t batch = 1; batch <= 4; ++batch)
            {
                for (uint32_t trial = 0; trial < 20; ++trial)
                {
                    std::mt19937 rng(static_cast<uint32_t>(numCodes * 100000 + window * 1000 + batch * 100) + trial);
                    std::vector<int32_t> committed(static_cast<size_t>(batch), 1);
                    std::vector<std::vector<int32_t>> stateAfter;
                    std::vector<int32_t> widths;
                    int32_t exactMaxRemaining = numCodes - 1;
                    int32_t issued = 0;
                    int32_t read = 0;
                    int32_t inFlightWidth = 0;
                    auto readOldest = [&]() {
                        exactMaxRemaining = 0;
                        for (int32_t m : stateAfter[static_cast<size_t>(read)])
                        {
                            exactMaxRemaining = std::max(exactMaxRemaining, numCodes - m);
                        }
                        inFlightWidth -= widths[static_cast<size_t>(read)];
                        ++read;
                    };

                    while (true)
                    {
                        int32_t n = cpSpecDecidedDrafts(exactMaxRemaining, inFlightWidth, window);
                        if (n < 0 && read < issued)
                        {
                            readOldest();
                            n = cpSpecDecidedDrafts(exactMaxRemaining, inFlightWidth, window);
                        }
                        bool const ahead = n >= 0 && read < issued;
                        if (n < 0)
                        {
                            while (read < issued)
                            {
                                readOldest();
                            }
                            if (exactMaxRemaining == 0)
                            {
                                break;
                            }
                            n = std::max(0, std::min(window - 1, exactMaxRemaining - 1));
                        }

                        int32_t trueMaxRemaining = 0;
                        for (int32_t m : committed)
                        {
                            trueMaxRemaining = std::max(trueMaxRemaining, numCodes - m);
                        }
                        ASSERT_EQ(n, std::max(0, std::min(window - 1, trueMaxRemaining - 1)))
                            << "codes=" << numCodes << " window=" << window << " batch=" << batch << " trial=" << trial
                            << " round=" << issued;
                        aheadRounds += ahead;

                        std::uniform_int_distribution<int32_t> acceptDist(1, n + 1);
                        for (int32_t& m : committed)
                        {
                            m += std::min(acceptDist(rng), numCodes - m);
                        }
                        stateAfter.push_back(committed);
                        widths.push_back(n + 1);
                        inFlightWidth += n + 1;
                        ++issued;
                    }
                    EXPECT_TRUE(
                        std::all_of(committed.begin(), committed.end(), [&](int32_t m) { return m == numCodes; }))
                        << "codes=" << numCodes << " window=" << window << " batch=" << batch << " trial=" << trial;
                }
            }
        }
    }
    // Without rounds issued ahead the bound would never be put to the test.
    EXPECT_GT(aheadRounds, 0);
}
