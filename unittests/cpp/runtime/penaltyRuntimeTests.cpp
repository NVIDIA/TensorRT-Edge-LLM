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

// Presence, frequency and repetition penalties on the vanilla decode loop, against the host's penalized greedy decode
// of the same substitute engine.

#include "penaltyReference.h"
#include "substituteEngine.h"

#include "runtime/llmInferenceRuntime.h"

#include <cstdint>
#include <vector>

using namespace trt_edgellm;
using namespace substitute_engine;

namespace
{

//! Strong enough to move the substitute's argmax off any token already generated: its peak is about three above the
//! best of the rest, and one occurrence takes four off.
PenaltyParams const kSteering{2.0F, 2.0F, 1.0F};

void setPenalties(rt::LLMGenerationRequest::Request& request, PenaltyParams const& params)
{
    request.presencePenalty = params.presence;
    request.frequencyPenalty = params.frequency;
    request.repetitionPenalty = params.repetition;
}

class PenaltyRuntimeTest : public ModelDirTest
{
protected:
    std::filesystem::path stageModelDir() override
    {
        return writeModelDir("penaltyRuntimeTests", makeTinyVanillaConfig());
    }

    //! An execute() action writing @p row into every logits row.
    auto emitRow(std::vector<float> row)
    {
        return [this, row = std::move(row)](cudaStream_t stream) {
            int64_t const rows = mLogits->getShape().volume() / kVocabSize;
            std::vector<float> host;
            for (int64_t index = 0; index < rows; ++index)
            {
                host.insert(host.end(), row.begin(), row.end());
            }
            CUDA_CHECK(cudaMemcpyAsync(
                mLogits->rawPointer(), host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            return true;
        };
    }

    std::vector<int32_t> decode(rt::LLMInferenceRuntime& runtime, PenaltyParams const& params, int64_t length)
    {
        auto request = makeGreedyRequest("a", length);
        setPenalties(request.requests[0], params);
        rt::LLMGenerationResponse response;
        EXPECT_TRUE(runtime.handleRequest(request, response, mStream));
        return response.outputIds.empty() ? std::vector<int32_t>{} : response.outputIds.front();
    }
};

// Given a substitute whose every row peaks at one token, and greedy requests
// When one keeps the default penalties and another sets presence 2 and frequency 2
// Then the first repeats the peak at every step, and the second moves off every token it generated, step for step
//      the host's penalized greedy decode
TEST_F(PenaltyRuntimeTest, PresenceAndFrequencySteerDecodingAndDefaultsChangeNothing)
{
    constexpr int64_t kLength{5};
    auto engine = makeEngine();
    ON_CALL(*engine, execute(::testing::_)).WillByDefault(emit(agreedLogitsRows(kAgreedToken)));
    auto runtime = makeRuntime(makeVanillaArtifacts(mModelDir, std::move(engine), mStream));

    EXPECT_EQ(decode(runtime, PenaltyParams{}, kLength), std::vector<int32_t>(kLength, kAgreedToken));
    auto const expected = penalizedGreedy(
        promptTokenIds("a"), kLength, kSteering, [](int32_t, int32_t) { return fakeLogitRow(kAgreedToken); });
    ASSERT_NE(expected, std::vector<int32_t>(kLength, kAgreedToken)) << "the fixture must let the penalty steer";
    EXPECT_EQ(decode(runtime, kSteering, kLength), expected);
}

// Given a substitute whose rows are all negative and peak at the prompt's only token, a close runner-up behind it
// When a request with a repetition penalty generates
// Then its first token, sampled from the prefill logits, is already the runner-up, and the rest follow the host's
//      penalized greedy decode
TEST_F(PenaltyRuntimeTest, RepetitionCountsThePromptFromTheFirstToken)
{
    constexpr int64_t kLength{4};
    constexpr int32_t kRunnerUp{9};
    std::vector<int32_t> const prompt = promptTokenIds("a");
    std::vector<float> row(static_cast<size_t>(kVocabSize));
    for (int32_t token = 0; token < static_cast<int32_t>(kVocabSize); ++token)
    {
        row[static_cast<size_t>(token)] = -4.0F - 0.01F * static_cast<float>(token);
    }
    row[static_cast<size_t>(prompt.back())] = -0.5F;
    row[static_cast<size_t>(kRunnerUp)] = -0.6F;
    auto engine = makeEngine();
    ON_CALL(*engine, execute(::testing::_)).WillByDefault(emitRow(row));
    auto runtime = makeRuntime(makeVanillaArtifacts(mModelDir, std::move(engine), mStream));

    PenaltyParams const repetition{0.0F, 0.0F, 2.0F};
    auto const expected = penalizedGreedy(prompt, kLength, repetition, [&](int32_t, int32_t) { return row; });
    ASSERT_EQ(expected.front(), kRunnerUp) << "the fixture must move the first token";
    EXPECT_EQ(decode(runtime, repetition, kLength), expected);
}

// Given a batch of two whose unpenalized first slot ends at its second token while the penalized second goes on
// When the batch is compacted around the survivor
// Then the survivor still decodes the host's penalized greedy continuation: its penalties moved with it
TEST_F(PenaltyRuntimeTest, PenaltiesFollowTheSurvivorOfACompaction)
{
    constexpr int64_t kLength{5};
    auto engine = makeEngine();
    auto& base = *engine;
    auto artifacts = makeVanillaArtifacts(mModelDir, std::move(engine), mStream);
    auto const eosId = static_cast<int32_t>(artifacts.tokenizer->getEosId());
    EXPECT_CALL(base, execute(::testing::_))
        .WillOnce(emit({kAgreedToken, kAgreedToken}))
        .WillOnce(emit({eosId, kAgreedToken}))
        .WillRepeatedly(emit(agreedLogitsRows(kAgreedToken)));
    auto runtime = makeRuntime(std::move(artifacts));

    auto request = makeGreedyBatch({"a", "b"}, kLength);
    setPenalties(request.requests[1], kSteering);
    rt::LLMGenerationResponse response;
    ASSERT_TRUE(runtime.handleRequest(request, response, mStream));
    ASSERT_EQ(response.outputIds.size(), 2U);
    EXPECT_EQ(response.outputIds[0], (std::vector<int32_t>{kAgreedToken, eosId}));
    EXPECT_EQ(response.outputIds[1], penalizedGreedy(promptTokenIds("b"), kLength, kSteering, [](int32_t, int32_t) {
        return fakeLogitRow(kAgreedToken);
    }));
}

} // namespace
