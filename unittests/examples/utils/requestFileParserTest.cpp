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

#include "requestFileParser.h"
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <string>

using namespace trt_edgellm;
using namespace trt_edgellm::exampleUtils;

namespace
{

class RequestFileParserTest : public ::testing::Test
{
protected:
    void TearDown() override
    {
        std::filesystem::remove(mPath);
    }

    //! Writes a one-request file whose `guided_decoding` is @p guidedDecoding, plus @p extraRequests.
    std::filesystem::path writeRequests(std::string const& guidedDecoding, std::string const& extraRequests = "")
    {
        return writeFile(R"({"requests": [{"messages": [{"role": "user", "content": "hi"}], "guided_decoding": )"
            + guidedDecoding + "}" + extraRequests + "]}");
    }

    //! Writes @p contents as this test's request file.
    std::filesystem::path writeFile(std::string const& contents)
    {
        std::string const testName = ::testing::UnitTest::GetInstance()->current_test_info()->name();
        mPath = std::filesystem::temp_directory_path() / ("requestFileParserTest_" + testName + ".json");
        std::ofstream file(mPath);
        file << contents;
        return mPath;
    }

    std::filesystem::path mPath;
};

TEST_F(RequestFileParserTest, JumpForwardRidesOnTheSelectedMode)
{
    // Given a request whose guided_decoding sets a mode and jump_forward, and one that sets the mode alone,
    // when parsed, then the first carries that mode with jump-forward on and the second has it off.
    auto const [loraMap, batches] = parseRequestFile(writeRequests(R"({"regex": "[a-z]+", "jump_forward": true})"));
    ASSERT_EQ(batches.size(), 1U);
    auto const& guided = batches.front().requests.front().guidedDecoding;
    ASSERT_TRUE(guided.has_value());
    EXPECT_EQ(guided->type, rt::GuideType::kRegex);
    EXPECT_TRUE(guided->jumpForward);

    auto const [unusedLoraMap, withoutFlag] = parseRequestFile(writeRequests(R"({"regex": "[a-z]+"})"));
    ASSERT_EQ(withoutFlag.size(), 1U);
    EXPECT_FALSE(withoutFlag.front().requests.front().guidedDecoding->jumpForward);
}

TEST_F(RequestFileParserTest, OverrideTurnsJumpForwardOnForGuidedRequestsOnly)
{
    // Given a guided and an unguided request, when parsed with the jump-forward override, then only
    // the guided request gets the flag and the unguided one stays unconstrained.
    auto const path = writeRequests(
        R"({"choice": ["yes", "no"]})", R"(, {"messages": [{"role": "user", "content": "free text"}]})");
    auto const [loraMap, batches] = parseRequestFile(path, /*batchSizeOverride=*/-1,
        /*maxGenerateLengthOverride=*/-1, /*numLogprobsOverride=*/-1, /*jumpForwardOverride=*/true);
    ASSERT_EQ(batches.size(), 2U);
    EXPECT_TRUE(batches[0].requests.front().guidedDecoding->jumpForward);
    EXPECT_FALSE(batches[1].requests.front().guidedDecoding.has_value());
}

// Given top-level penalties and three requests that set none, only repetition_penalty, and all three of their own
// When parsed
// Then each request keeps the top-level value of every key it leaves out and its own value of every key it sets
TEST_F(RequestFileParserTest, PenaltiesOverrideTheTopLevelKeyByKey)
{
    auto const path = writeFile(R"({"presence_penalty": 0.5, "frequency_penalty": -0.25, "repetition_penalty": 1.2,
        "batch_size": 3, "requests": [
        {"messages": [{"role": "user", "content": "a"}]},
        {"messages": [{"role": "user", "content": "b"}], "repetition_penalty": 1.5},
        {"messages": [{"role": "user", "content": "c"}], "presence_penalty": 0, "frequency_penalty": 2,
         "repetition_penalty": 1}]})");
    auto const [loraMap, batches] = parseRequestFile(path);
    ASSERT_EQ(batches.size(), 1U);
    auto const& requests = batches.front().requests;
    ASSERT_EQ(requests.size(), 3U);
    auto const penalties = [](rt::LLMGenerationRequest::Request const& request) {
        return std::vector<float>{request.presencePenalty, request.frequencyPenalty, request.repetitionPenalty};
    };
    EXPECT_EQ(penalties(requests[0]), (std::vector<float>{0.5F, -0.25F, 1.2F}));
    EXPECT_EQ(penalties(requests[1]), (std::vector<float>{0.5F, -0.25F, 1.5F}));
    EXPECT_EQ(penalties(requests[2]), (std::vector<float>{0.0F, 2.0F, 1.0F}));
}

} // namespace
