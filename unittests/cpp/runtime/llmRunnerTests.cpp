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

// An llm.backbone in the one-stage text graph, driven by MultiStageRuntime over a fake engine the way
// multistage_inference drives it.

#include "fakeEngineExecutor.h"
#include "substituteEngine.h"

#include "runtime/llmRunner.h"
#include "runtime/multiStage/multiStageRuntime.h"
#include "runtime/state/sharedResources.h"

#include <cstdint>
#include <deque>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace trt_edgellm;
using namespace substitute_engine;
namespace ms = rt::multiStage;

namespace
{

constexpr int64_t kMaxGenerateLength{24};
//! The tiny deployment's KV capacity, which the backbone stage is sized to.
constexpr int64_t kMaxSeq{64};

//! A request as multistage_inference submits a parsed one: its prompt on the messages input, and the request itself.
using Ask = std::pair<std::string, rt::LLMGenerationRequest>;

std::unique_ptr<rt::LLMInferenceRuntime> makeFakeRuntime(rt::DeploymentOptions const& deployment, cudaStream_t stream)
{
    return std::make_unique<rt::LLMInferenceRuntime>(
        makeVanillaArtifacts(deployment.engineDir, makeFakeEngine(), stream), deployment, stream);
}

//! The shipped llm.backbone declaration, built over the fake engine.
ms::StageRegistry const& testRunners()
{
    static ms::StageRegistry const sRunners{
        {rt::llmRunnerDeclaration(), [](ms::StageInitContext const& init) -> std::unique_ptr<ms::IStage> {
             return std::make_unique<rt::LlmRunner>(init, &makeFakeRuntime);
         }}};
    return sRunners;
}

class LlmRunnerTest : public ModelDirTest
{
protected:
    std::filesystem::path stageModelDir() override
    {
        return writeModelDir("llmRunnerTests", makeTinyVanillaConfig());
    }

    //! The graph tensorrt-edgellm-build writes for a text-only build, with the backbone's `incremental` as given.
    void load(ms::MultiStageRuntime& runtime, bool incremental = false)
    {
        auto const input = [](char const* name, char const* from, char const* onMissing) {
            return Json{{"name", name}, {"from", from}, {"on_missing", onMissing}};
        };
        Json const text{{"id", "text"}, {"kind", "text"}, {"transport", "chunk_stream"}, {"terminal", true}};
        Json const config{{"schema_version", ms::MultiStageConfig::kSchemaVersion}, {"label", "backbone"},
            {"stages",
                Json::array({{{"id", "llm"}, {"runner", "llm.backbone"}, {"artifact", "."}, {"kind", "autoregressive"},
                    {"max_batch", kMaxBatchSize}, {"max_seq", kMaxSeq},
                    {"config", {{"max_generate_length", kMaxGenerateLength}, {"incremental", incremental}}},
                    {"inputs",
                        Json::array(
                            {input("prompt", "request:messages", "fail"), input("sampling", "request:sampling", "skip"),
                                input("request", "request:llm_request", "skip")})},
                    {"emits", Json::array({text})}}})},
            {"terminals", Json::array({"llm:text"})}};
        std::ofstream(mModelDir / "multistage_config.json") << config.dump(2);
        runtime.load(mModelDir.string(), mShared, &testRunners());
    }

    //! @p ask bound as multistage_inference binds a parsed request, borrowed by the runtime until take().
    ms::PortBindings payload(Ask const& ask)
    {
        mPrompts.push_back(ask.first);
        mRequests.push_back(ask.second);
        ms::PortBindings bindings;
        bindings.bind("request:llm_request",
            ms::PortValue{&mRequests.back(), {1}, ms::PortKind::kRequest,
                static_cast<int32_t>(sizeof(rt::LLMGenerationRequest)), /*complete=*/true});
        bindings.bind("request:messages",
            ms::PortValue{mPrompts.back().data(), {static_cast<int64_t>(mPrompts.back().size())}, ms::PortKind::kText,
                /*elementBytes=*/1, /*complete=*/true});
        return bindings;
    }

    //! A greedy request with its own generate budget, bound as payload(Ask) binds it.
    ms::PortBindings payload(std::string const& prompt, int64_t maxGenerateLength)
    {
        return payload({prompt, makeGreedyRequest(prompt, maxGenerateLength)});
    }

    //! The tokens each request's text channel receives when the requests are served as multistage_inference serves
    //! a request file: as many as one cohort seats, and each one it refuses in a later cohort.
    std::vector<std::vector<int32_t>> serve(std::vector<std::pair<std::string, int64_t>> const& asks)
    {
        ms::MultiStageRuntime runtime;
        load(runtime);
        std::vector<std::vector<int32_t>> replies(asks.size());
        std::deque<size_t> pending;
        for (size_t index = 0; index < asks.size(); ++index)
        {
            pending.push_back(index);
        }
        while (!pending.empty())
        {
            std::vector<size_t> seated;
            std::vector<std::shared_ptr<rt::StreamChannel>> channels;
            std::deque<size_t> refused;
            for (auto const index : pending)
            {
                ms::Sinks sinks;
                sinks.text = rt::StreamChannel::create();
                std::string error;
                if (runtime.submit(payload(asks[index].first, asks[index].second), sinks, error) != nullptr)
                {
                    seated.push_back(index);
                    channels.push_back(sinks.text);
                }
                else
                {
                    refused.push_back(index);
                }
            }
            if (seated.empty())
            {
                ADD_FAILURE() << "a cohort of its own refused request " << pending.front();
                break;
            }
            auto const responses = runtime.run();
            EXPECT_EQ(responses.size(), seated.size());
            for (size_t member = 0; member < seated.size(); ++member)
            {
                EXPECT_TRUE(member < responses.size() && responses[member].ok);
                auto& reply = replies[seated[member]];
                while (auto chunk = channels[member]->tryPop())
                {
                    reply.insert(reply.end(), chunk->tokenIds.begin(), chunk->tokenIds.end());
                }
            }
            runtime.take();
            pending = std::move(refused);
        }
        return replies;
    }

    //! What one cohort did with each request submitted to it.
    struct Cohort
    {
        std::vector<std::vector<int32_t>> replies; //!< The tokens its text channel received; empty when refused.
        std::vector<std::string> refusals;         //!< Why it was refused; empty when it was seated.
    };

    //! Submits @p asks in order and runs the ones seated as one cohort.
    Cohort runCohort(ms::MultiStageRuntime& runtime, std::vector<Ask> const& asks)
    {
        Cohort cohort{std::vector<std::vector<int32_t>>(asks.size()), std::vector<std::string>(asks.size())};
        std::vector<std::shared_ptr<rt::StreamChannel>> channels(asks.size());
        for (size_t index = 0; index < asks.size(); ++index)
        {
            ms::Sinks sinks;
            sinks.text = rt::StreamChannel::create();
            if (runtime.submit(payload(asks[index]), sinks, cohort.refusals[index]) != nullptr)
            {
                channels[index] = sinks.text;
            }
        }
        for (auto const& response : runtime.run())
        {
            EXPECT_TRUE(response.ok) << response.error;
        }
        for (size_t index = 0; index < asks.size(); ++index)
        {
            if (channels[index] == nullptr)
            {
                continue;
            }
            auto& reply = cohort.replies[index];
            while (auto chunk = channels[index]->tryPop())
            {
                reply.insert(reply.end(), chunk->tokenIds.begin(), chunk->tokenIds.end());
            }
        }
        runtime.take();
        return cohort;
    }

    //! The reply @p ask decodes in a cohort of its own on a fresh runtime.
    std::vector<int32_t> alone(Ask const& ask, bool incremental)
    {
        ms::MultiStageRuntime runtime;
        load(runtime, incremental);
        return runCohort(runtime, {ask}).replies.front();
    }

    rt::SharedResources mShared;
    std::deque<std::string> mPrompts;
    std::deque<rt::LLMGenerationRequest> mRequests;
};

} // namespace

// Given the one-stage text graph over a fake engine that never decodes EOS, and two greedy requests with different
//       prompts and different max_generate_length
// When they are served as multistage_inference serves a request file
// Then each reply holds exactly as many tokens as its own max_generate_length
TEST_F(LlmRunnerTest, EachRequestStopsAtItsOwnGenerateLength)
{
    auto const replies = serve({{makePrompt(6, 0), 3}, {makePrompt(7, 1), 8}});
    ASSERT_EQ(replies.size(), 2U);
    EXPECT_EQ(replies[0].size(), 3U);
    EXPECT_EQ(replies[1].size(), 8U);
}

// Given the one-stage text graph over a fake engine that never decodes EOS, a greedy request, and a request with
//       another prompt sampled at temperature 2 from the top 40 with a seed of its own
// When the greedy request and then the sampled one are submitted to a backbone that runs a cohort as one decode loop,
//      and to one that runs it incrementally
// Then the whole-batch backbone refuses the sampled request beside the greedy one and serves it in a cohort of its
//      own; the incremental one seats both in one cohort; and each reply is the one its request decodes alone on a
//      backbone of the same kind
TEST_F(LlmRunnerTest, RequestsWithDifferentSamplingShareOnlyAnIncrementalCohort)
{
    constexpr int64_t kReplyLength{8};
    Ask const greedy{makePrompt(6, 0), makeGreedyRequest(makePrompt(6, 0), kReplyLength)};
    Ask const greedyTwin{makePrompt(7, 1), makeGreedyRequest(makePrompt(7, 1), kReplyLength)};
    Ask sampled = greedyTwin;
    sampled.second.temperature = 2.0F;
    sampled.second.topK = 40;
    sampled.second.requests.front().samplingSeed = 5U;

    for (bool const incremental : {false, true})
    {
        SCOPED_TRACE(incremental ? "incremental" : "whole batch");
        auto const greedyAlone = alone(greedy, incremental);
        auto const sampledAlone = alone(sampled, incremental);
        // The fixture has to tell a sampled reply from a greedy one.
        ASSERT_NE(sampledAlone, alone(greedyTwin, incremental));

        ms::MultiStageRuntime runtime;
        load(runtime, incremental);
        auto const cohort = runCohort(runtime, {greedy, sampled});
        EXPECT_EQ(cohort.replies[0], greedyAlone);
        if (incremental)
        {
            EXPECT_TRUE(cohort.refusals[1].empty()) << cohort.refusals[1];
            EXPECT_EQ(cohort.replies[1], sampledAlone);
        }
        else
        {
            EXPECT_FALSE(cohort.refusals[1].empty());
            EXPECT_EQ(runCohort(runtime, {sampled}).replies.front(), sampledAlone);
        }
    }
}
