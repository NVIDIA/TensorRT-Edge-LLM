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

// An incremental llm.backbone, driven by MultiStageRuntime over a fake engine, with a reader on another lane: what
// the reader receives, how a cancel ends the reply, and what the stage refuses before any step.

#include "fakeEngineExecutor.h"
#include "substituteEngine.h"

#include "runtime/llmRunner.h"
#include "runtime/multiStage/multiStageRuntime.h"
#include "runtime/multiStage/stageRegistry.h"
#include "runtime/state/sharedResources.h"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

using namespace trt_edgellm;
using namespace substitute_engine;
namespace ms = rt::multiStage;

namespace
{

constexpr char const* kReaderRunner = "unittest.backbone.reader";
constexpr int64_t kMaxGenerateLength{24};
//! The tiny deployment's KV capacity and batch, which the backbone stage is sized to.
constexpr int64_t kMaxSeq{64};

//! What the reader received, per batch slot, and when it cancels.
struct ReaderProbe
{
    std::mutex mutex;
    std::vector<std::vector<int32_t>> text;
    std::vector<std::vector<uint16_t>> hidden;
    std::vector<bool> sawHidden;
    //! Per batch slot, how often the reader was finished for it, and how many tokens each slot had read the last time.
    std::vector<int32_t> finishes;
    std::vector<std::vector<size_t>> readAtFinish;
    //! Tokens read before the reader cancels the request; -1 never.
    int64_t cancelAfter{-1};
    bool cancelled{false};
    //! Signalled when the reader cancels and when it is finished for a slot.
    std::condition_variable changed;

    void reset(int64_t cancelAt)
    {
        std::lock_guard<std::mutex> const guard(mutex);
        text.assign(kMaxBatchSize, {});
        hidden.assign(kMaxBatchSize, {});
        sawHidden.assign(kMaxBatchSize, false);
        finishes.assign(kMaxBatchSize, 0);
        readAtFinish.assign(kMaxBatchSize, {});
        cancelAfter = cancelAt;
        cancelled = false;
    }

    //! Blocks the calling thread until @p reached holds, or 30 s pass so that a run it never reaches still ends.
    template <typename Predicate>
    void await(Predicate reached)
    {
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait_for(lock, std::chrono::seconds{30}, [&]() { return reached(*this); });
    }
};

ReaderProbe& readerProbe()
{
    static ReaderProbe sInstance;
    return sInstance;
}

//! The engine behind the backbone the last test built, for counting its forwards.
FakeEngineExecutor* sEngine{nullptr};

std::unique_ptr<rt::LLMInferenceRuntime> makeFakeRuntime(rt::DeploymentOptions const& deployment, cudaStream_t stream)
{
    auto engine = makeFakeEngine();
    // The accept-layer output under the name a non-speculative thinker gives it.
    engine->exposeAcceptHiddenStates(binding_names::kOutputHiddenStates);
    sEngine = engine.get();
    return std::make_unique<rt::LLMInferenceRuntime>(
        makeVanillaArtifacts(deployment.engineDir, std::move(engine), stream), deployment, stream);
}

//! Reads the backbone's reply as it grows, saying it needs the next token, and its hidden-state window once.
class Reader final : public ms::IStage
{
public:
    explicit Reader(ms::StageInitContext const& init)
        : mMaxBatch(init.maxBatch)
    {
    }

    void preallocate() override
    {
        mCursors.assign(static_cast<size_t>(mMaxBatch), 0);
    }

    bool admit(ms::StageExecContext const&, std::string&) override
    {
        return true;
    }

    void prepare(ms::StageExecContext& ctx) override
    {
        mCursors[static_cast<size_t>(ctx.slot->batchSlot)] = 0;
    }

    ms::StageStatus step(ms::StageExecContext& ctx) override
    {
        if (ctx.slot->abandon.requested())
        {
            return ms::StageStatus::kDone;
        }
        auto const member = static_cast<size_t>(ctx.slot->batchSlot);
        auto& probe = readerProbe();
        std::lock_guard<std::mutex> const guard(probe.mutex);
        auto const* hidden = ctx.in->find("hidden");
        if (hidden != nullptr && hidden->data != nullptr && !probe.sawHidden[member])
        {
            probe.sawHidden[member] = true;
            probe.hidden[member].resize(static_cast<size_t>(hidden->shape[0] * hidden->shape[1]));
            CUDA_CHECK(cudaMemcpyAsync(probe.hidden[member].data(), hidden->data,
                probe.hidden[member].size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, ctx.stream));
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
        }
        auto const* text = ctx.in->find("text");
        auto& cursor = mCursors[member];
        auto const count = text->shape.empty() ? 0 : text->shape.front();
        auto const* values = static_cast<int32_t const*>(text->data);
        for (; cursor < count; ++cursor)
        {
            probe.text[member].push_back(values[cursor]);
        }
        if (probe.cancelAfter >= 0 && cursor >= probe.cancelAfter)
        {
            ctx.slot->abandon.request();
            probe.cancelled = true;
            probe.changed.notify_all();
            return ms::StageStatus::kDone;
        }
        if (text->complete)
        {
            bindDone(ctx);
            return ms::StageStatus::kDone;
        }
        return ms::StageStatus::kBlocked;
    }

    void stepCohort(std::vector<ms::StageExecContext*> const& members, std::vector<ms::StageStatus>& statuses) override
    {
        for (size_t i = 0; i < members.size(); ++i)
        {
            statuses[i] = step(*members[i]);
        }
    }

    int64_t inputDemand(ms::RequestSlot const& slot, std::string const& input) const override
    {
        return input == "text" ? mCursors[static_cast<size_t>(slot.batchSlot)] + 1 : -1;
    }

    void finish(ms::StageExecContext& ctx, ms::FinishReason) override
    {
        bindDone(ctx);
        auto& probe = readerProbe();
        std::lock_guard<std::mutex> const guard(probe.mutex);
        auto const member = static_cast<size_t>(ctx.slot->batchSlot);
        ++probe.finishes[member];
        probe.readAtFinish[member].clear();
        for (auto const& read : probe.text)
        {
            probe.readAtFinish[member].push_back(read.size());
        }
        probe.changed.notify_all();
    }

    void reset() override {}

private:
    void bindDone(ms::StageExecContext& ctx)
    {
        ms::PortValue done{mNothing.data(), {0}, ms::PortKind::kText, static_cast<int32_t>(sizeof(int32_t))};
        done.complete = true;
        ctx.out->bind("done", done);
    }

    int32_t mMaxBatch;
    std::vector<int64_t> mCursors;
    std::vector<int32_t> mNothing{0};
};

ms::RunnerDecl readerDeclaration()
{
    ms::RunnerDecl decl;
    decl.name = kReaderRunner;
    decl.kind = ms::StageKind::kHost;
    decl.ports = {{"done", ms::PortKind::kText}};
    decl.inputs = {"text", "hidden"};
    decl.batches = true;
    return decl;
}

//! The shipped llm.backbone declaration, built over the fake engine, and the reader.
ms::StageRegistry const& testRunners()
{
    static ms::StageRegistry const sRunners{
        {rt::llmRunnerDeclaration(),
            [](ms::StageInitContext const& init) -> std::unique_ptr<ms::IStage> {
                return std::make_unique<rt::LlmRunner>(init, &makeFakeRuntime);
            }},
        {readerDeclaration(),
            [](ms::StageInitContext const& init) -> std::unique_ptr<ms::IStage> {
                return std::make_unique<Reader>(init);
            }},
    };
    return sRunners;
}

class LlmRunnerIncrementalTest : public ModelDirTest
{
protected:
    std::filesystem::path stageModelDir() override
    {
        return writeModelDir("llmRunnerIncrementalTests", makeTinyVanillaConfig());
    }

    //! The backbone on lane 0, held one token ahead of the reader on lane 1.
    void load(ms::MultiStageRuntime& runtime)
    {
        auto const port = [](char const* id, char const* kind, bool terminal) {
            Json value{{"id", id}, {"kind", kind}, {"transport", "chunk_stream"}};
            if (terminal)
            {
                value["terminal"] = true;
            }
            return value;
        };
        Json const config{{"schema_version", ms::MultiStageConfig::kSchemaVersion}, {"label", "backbone-reader"},
            {"stages",
                Json::array({
                    {{"id", "llm"}, {"runner", "llm.backbone"}, {"artifact", "."}, {"kind", "autoregressive"},
                        {"stream_lane", 0}, {"max_batch", kMaxBatchSize}, {"max_seq", kMaxSeq}, {"max_lead", 1},
                        {"config",
                            {{"incremental", true}, {"max_generate_length", kMaxGenerateLength}, {"temperature", 0.0},
                                {"top_k", 1}, {"top_p", 1.0}}},
                        {"inputs",
                            Json::array({{{"name", "prompt"}, {"from", "request:messages"}, {"on_missing", "fail"}},
                                {{"name", "request"}, {"from", "request:llm_request"}, {"on_missing", "skip"}}})},
                        {"emits",
                            Json::array({port("text", "text", true), port("prompt_ids", "text", false),
                                port("accept_hidden", "hidden", false)})}},
                    {{"id", "reader"}, {"runner", kReaderRunner}, {"kind", "host"}, {"stream_lane", 1},
                        {"max_batch", kMaxBatchSize},
                        {"inputs",
                            Json::array({{{"name", "text"}, {"from", "llm:text"}, {"on_missing", "fail"}},
                                {{"name", "hidden"}, {"from", "llm:accept_hidden"}, {"on_missing", "fail"}}})},
                        {"emits", Json::array({port("done", "text", true)})}},
                })},
            {"terminals", Json::array({"llm:text", "reader:done"})}};
        std::ofstream(mModelDir / "multistage_config.json") << config.dump(2);
        runtime.load(mModelDir.string(), mShared, &testRunners());
    }

    //! The request's prompt, borrowed by the runtime until take().
    ms::PortBindings prompt(std::string const& text)
    {
        mPrompts.push_back(text);
        ms::PortBindings payload;
        payload.bind("request:messages",
            ms::PortValue{mPrompts.back().data(), {static_cast<int64_t>(mPrompts.back().size())}, ms::PortKind::kText,
                /*elementBytes=*/1, /*complete=*/true});
        return payload;
    }

    //! One request per prompt, each with a text channel of its own.
    std::vector<std::shared_ptr<rt::StreamChannel>> submit(
        ms::MultiStageRuntime& runtime, std::vector<std::string> const& prompts)
    {
        std::vector<std::shared_ptr<rt::StreamChannel>> channels;
        for (auto const& text : prompts)
        {
            ms::Sinks sinks;
            sinks.text = rt::StreamChannel::create();
            std::string error;
            EXPECT_NE(runtime.submit(prompt(text), sinks, error), nullptr) << error;
            channels.push_back(sinks.text);
        }
        return channels;
    }

    //! What the reader receives for @p text run as a cohort of its own on a fresh runtime.
    std::pair<std::vector<int32_t>, std::vector<uint16_t>> alone(std::string const& text)
    {
        ms::MultiStageRuntime runtime;
        load(runtime);
        readerProbe().reset(-1);
        submit(runtime, {text});
        auto const responses = runtime.run();
        EXPECT_TRUE(responses.size() == 1 && responses.front().ok);
        auto result = std::make_pair(readerProbe().text.front(), readerProbe().hidden.front());
        runtime.take();
        return result;
    }

    //! One greedy request per prompt, each with the max_generate_length paired with it and a text channel of its own.
    std::vector<std::shared_ptr<rt::StreamChannel>> submitBudgeted(
        ms::MultiStageRuntime& runtime, std::vector<std::pair<std::string, int64_t>> const& asks)
    {
        std::vector<std::shared_ptr<rt::StreamChannel>> channels;
        for (auto const& [text, budget] : asks)
        {
            mBudgeted.push_back(makeGreedyRequest(text, budget));
            ms::PortBindings payload = prompt(text);
            payload.bind("request:llm_request",
                ms::PortValue{&mBudgeted.back(), {1}, ms::PortKind::kRequest,
                    static_cast<int32_t>(sizeof(rt::LLMGenerationRequest)), /*complete=*/true});
            ms::Sinks sinks;
            sinks.text = rt::StreamChannel::create();
            std::string error;
            EXPECT_NE(runtime.submit(payload, sinks, error), nullptr) << error;
            channels.push_back(sinks.text);
        }
        return channels;
    }

    //! What the reader receives for @p text with a max_generate_length of @p budget, run as a cohort of its own on a
    //! fresh runtime.
    std::vector<int32_t> aloneWithin(std::string const& text, int64_t budget)
    {
        ms::MultiStageRuntime runtime;
        load(runtime);
        readerProbe().reset(-1);
        submitBudgeted(runtime, {{text, budget}});
        auto const responses = runtime.run();
        EXPECT_TRUE(responses.size() == 1 && responses.front().ok);
        auto reply = readerProbe().text.front();
        runtime.take();
        return reply;
    }

    rt::SharedResources mShared;
    std::deque<std::string> mPrompts;
    //! Borrowed by the runtime until take().
    std::deque<rt::LLMGenerationRequest> mBudgeted;
};

//! The chat-template settings a parsed request carries.
struct TemplateSettings
{
    bool applyChatTemplate;
    bool addGenerationPrompt;
    char const* reasoningEffort;
};

//! The suite over a chat template that renders the generation prompt and the reasoning effort, so that the
//! chat-template settings of a request show in its prompt.
class LlmRunnerIncrementalTemplateTest : public LlmRunnerIncrementalTest
{
protected:
    std::filesystem::path stageModelDir() override
    {
        auto const dir = writeModelDir("llmRunnerIncrementalTemplateTests", makeTinyVanillaConfig());
        std::ofstream(dir / "chat_template.jinja")
            << "{% for message in messages %}{{ message.content }}{% endfor %}"
               "{% if add_generation_prompt %}z{% endif %}"
               "{% if reasoning_effort is defined %}{{ reasoning_effort }}{% endif %}";
        return dir;
    }

    //! Submits @p text as a greedy request with @p settings; false, with @p error set, when it is refused.
    bool submit(
        ms::MultiStageRuntime& runtime, TemplateSettings const& settings, std::string const& text, std::string& error)
    {
        auto request = makeGreedyRequest(text, kMaxGenerateLength);
        request.applyChatTemplate = settings.applyChatTemplate;
        request.addGenerationPrompt = settings.addGenerationPrompt;
        request.reasoningEffort = settings.reasoningEffort;
        mParsed.push_back(std::move(request));
        ms::PortBindings payload = prompt(text);
        payload.bind("request:llm_request",
            ms::PortValue{&mParsed.back(), {1}, ms::PortKind::kRequest,
                static_cast<int32_t>(sizeof(rt::LLMGenerationRequest)), /*complete=*/true});
        ms::Sinks sinks;
        sinks.text = rt::StreamChannel::create();
        return runtime.submit(payload, sinks, error) != nullptr;
    }

    //! What the reader receives for @p text with @p settings, run as a cohort of its own on a fresh runtime.
    std::pair<std::vector<int32_t>, std::vector<uint16_t>> alone(
        TemplateSettings const& settings, std::string const& text)
    {
        ms::MultiStageRuntime runtime;
        load(runtime);
        readerProbe().reset(-1);
        std::string error;
        EXPECT_TRUE(submit(runtime, settings, text, error)) << error;
        auto const responses = runtime.run();
        EXPECT_TRUE(responses.size() == 1 && responses.front().ok);
        auto result = std::make_pair(readerProbe().text.front(), readerProbe().hidden.front());
        runtime.take();
        return result;
    }

    //! Borrowed by the runtime until take().
    std::deque<rt::LLMGenerationRequest> mParsed;
};

} // namespace

// Given a streaming graph whose incremental backbone decodes a long greedy reply over a fake engine, and a reader on
//       another lane that cancels the request once it has read three reply tokens
// When the cohort runs, and another runs after it on the same runtime
// Then the backbone's text channel ends cancelled within run(), not in error at take(), its report files the tokens it
//      streamed as a cancelled reply, and the next cohort decodes what a fresh runtime decodes
TEST_F(LlmRunnerIncrementalTest, ACancelledReplyEndsCancelledAndTheNextCohortRuns)
{
    ms::MultiStageRuntime runtime;
    load(runtime);
    readerProbe().reset(/*cancelAt=*/3);
    auto const channels = submit(runtime, {makePrompt(6, 0)});
    // Not paced until the reader's first step, the backbone could otherwise decode the whole reply before the reader
    // reads three tokens.
    auto* const engine = sEngine;
    auto const forwardsBefore = engine->forwardsRun();
    engine->beforeForward([engine, forwardsBefore, held = false]() mutable {
        if (!held && engine->forwardsRun() - forwardsBefore > 3)
        {
            held = true;
            readerProbe().await([](ReaderProbe const& probe) { return probe.cancelled; });
        }
    });
    auto const responses = runtime.run();
    engine->beforeForward({});
    ASSERT_EQ(responses.size(), 1U);
    EXPECT_TRUE(channels.front()->isFinished());
    EXPECT_EQ(channels.front()->getReason(), rt::FinishReason::kCancelled);
    auto const& report = responses.front().stageDiagnostics.at("llm");
    EXPECT_EQ(report.at("finish_reason"), "cancelled");
    auto const streamed = report.at("generated_tokens").get<int64_t>();
    EXPECT_GE(streamed, 3);
    EXPECT_LT(streamed, kMaxGenerateLength);
    runtime.take();

    readerProbe().reset(-1);
    submit(runtime, {makePrompt(6, 1)});
    auto const next = runtime.run();
    EXPECT_TRUE(next.size() == 1 && next.front().ok);
    std::vector<int32_t> const nextReply = readerProbe().text.front();
    runtime.take();
    EXPECT_FALSE(nextReply.empty());
    EXPECT_EQ(nextReply, alone(makePrompt(6, 1)).first);
}

// Given a request whose consumer cancelled its text channel before the backbone's first step
// When the cohort runs
// Then the engine runs no forward for it, the reader never receives a hidden-state window, and every terminal reports
//      the request cancelled
TEST_F(LlmRunnerIncrementalTest, ARequestCancelledBeforeItsPrefillPublishesNoWindow)
{
    ms::MultiStageRuntime runtime;
    load(runtime);
    readerProbe().reset(-1);
    auto const channels = submit(runtime, {makePrompt(6, 0)});
    channels.front()->cancel();
    auto const forwardsBefore = sEngine->forwardsRun();
    auto const responses = runtime.run();
    ASSERT_EQ(responses.size(), 1U);
    EXPECT_EQ(sEngine->forwardsRun(), forwardsBefore);
    EXPECT_FALSE(readerProbe().sawHidden.front());
    ASSERT_FALSE(responses.front().terminalReasons.empty());
    for (auto const& [terminal, reason] : responses.front().terminalReasons)
    {
        EXPECT_EQ(reason, ms::FinishReason::kCancelled) << terminal;
    }
    runtime.take();
}

// Given an incremental backbone whose route reads its hidden-state window, over the tiny deployment that takes 32
//       input tokens and holds 64 in its KV cache
// When a pre-tokenized request as long as the engine's input runs
// Then it is served, and the reader receives a window row for each of its tokens
TEST_F(LlmRunnerIncrementalTest, TheWindowHoldsAPromptAsLongAsTheEngineInput)
{
    constexpr int64_t kInputLength{32};
    constexpr int64_t kHiddenWidth{64};
    ms::MultiStageRuntime runtime;
    load(runtime);
    readerProbe().reset(-1);
    auto const text = makePrompt(kInputLength, 0);
    mBudgeted.push_back(makeGreedyRequest(text, kMaxGenerateLength));
    mBudgeted.back().preTokenizedInputIds = {promptTokenIds(text)};
    ms::PortBindings payload = prompt(text);
    payload.bind("request:llm_request",
        ms::PortValue{&mBudgeted.back(), {1}, ms::PortKind::kRequest,
            static_cast<int32_t>(sizeof(rt::LLMGenerationRequest)), /*complete=*/true});
    ms::Sinks sinks;
    sinks.text = rt::StreamChannel::create();
    std::string error;
    ASSERT_NE(runtime.submit(payload, sinks, error), nullptr) << error;
    auto const responses = runtime.run();
    ASSERT_EQ(responses.size(), 1U);
    EXPECT_TRUE(responses.front().ok) << responses.front().error;
    EXPECT_EQ(readerProbe().hidden.front().size(), static_cast<size_t>(kInputLength * kHiddenWidth));
    runtime.take();
}

// Given a cohort of two greedy requests with different prompts
// When it runs, and each prompt then runs as a cohort of its own
// Then each member's reply and hidden-state window, as the reader on the other lane receives them, are the ones it
//      receives alone
TEST_F(LlmRunnerIncrementalTest, EachCohortMemberGetsItsOwnReplyAndWindow)
{
    std::vector<std::string> const prompts{makePrompt(6, 0), makePrompt(7, 1)};
    ms::MultiStageRuntime runtime;
    load(runtime);
    readerProbe().reset(-1);
    submit(runtime, prompts);
    auto const responses = runtime.run();
    ASSERT_EQ(responses.size(), 2U);
    EXPECT_TRUE(responses[0].ok && responses[1].ok);
    auto const replies = readerProbe().text;
    auto const windows = readerProbe().hidden;
    runtime.take();

    auto const first = alone(prompts[0]);
    auto const second = alone(prompts[1]);
    // The fixture has to tell the members apart.
    ASSERT_NE(first.second, second.second);
    EXPECT_EQ(replies[0], first.first);
    EXPECT_EQ(windows[0], first.second);
    EXPECT_EQ(replies[1], second.first);
    EXPECT_EQ(windows[1], second.second);
}

// Given an incremental backbone over a fake engine that never decodes EOS, and two greedy requests with different
//       prompts whose max_generate_length is 3 and 8
// When both are submitted and the cohort runs
// Then both are seated in one cohort, the first member's reply holds its three tokens and its text channel ends with
//      kLength, the reader on the other lane is finished for it once, before it has read the second member's eighth
//      token, and the second member's reply is the one it decodes alone: a member finished while its cohort-mate
//      decodes takes nothing from the cohort-mate
TEST_F(LlmRunnerIncrementalTest, AMemberIsFinishedWhileItsCohortMateDecodes)
{
    std::vector<std::pair<std::string, int64_t>> const asks{{makePrompt(6, 0), 3}, {makePrompt(7, 1), 8}};
    ms::MultiStageRuntime runtime;
    load(runtime);
    readerProbe().reset(-1);
    auto const channels = submitBudgeted(runtime, asks);
    // Until the reader's first step the backbone is not paced, so without this hold it could finish the second
    // reply before the reader runs at all.
    sEngine->beforeForward([first = channels[0], held = false]() mutable {
        if (!held && first->isFinished())
        {
            held = true;
            readerProbe().await([](ReaderProbe const& probe) { return probe.finishes[0] > 0; });
        }
    });
    auto const responses = runtime.run();
    ASSERT_EQ(responses.size(), 2U);
    EXPECT_TRUE(responses[0].ok && responses[1].ok);
    EXPECT_TRUE(channels[0]->isFinished());
    EXPECT_EQ(channels[0]->getReason(), rt::FinishReason::kLength);
    EXPECT_EQ(readerProbe().finishes, (std::vector<int32_t>{1, 1}));
    ASSERT_EQ(readerProbe().readAtFinish[0].size(), 2U);
    EXPECT_LT(readerProbe().readAtFinish[0][1], 8U);
    EXPECT_EQ(readerProbe().text[0].size(), 3U);
    auto const reply = readerProbe().text[1];
    runtime.take();
    EXPECT_EQ(reply.size(), 8U);
    EXPECT_EQ(reply, aloneWithin(asks[1].first, asks[1].second));
}

// Given an incremental backbone over a chat template that renders the generation prompt and the reasoning effort,
//       and three pairs of greedy requests with different prompts, the requests of each pair differing in one
//       chat-template setting: whether the template applies, whether it adds the generation prompt, and the
//       reasoning effort
// When each pair is submitted and run, and each request then runs alone
// Then each pair is seated as one cohort, and each member's reply and hidden-state window, as the reader receives
//      them, are the ones it receives alone
TEST_F(LlmRunnerIncrementalTemplateTest, RequestsWithDifferentChatTemplateSettingsShareACohort)
{
    std::vector<std::pair<TemplateSettings, TemplateSettings>> const pairs{
        {{true, true, ""}, {false, true, ""}},
        {{true, true, ""}, {true, false, ""}},
        {{true, false, "high"}, {true, false, "low"}},
    };
    std::vector<std::string> const prompts{makePrompt(6, 0), makePrompt(7, 1)};
    for (auto const& [founder, joiner] : pairs)
    {
        ms::MultiStageRuntime runtime;
        load(runtime);
        readerProbe().reset(-1);
        std::string error;
        ASSERT_TRUE(submit(runtime, founder, prompts[0], error)) << error;
        ASSERT_TRUE(submit(runtime, joiner, prompts[1], error)) << error;
        auto const responses = runtime.run();
        ASSERT_EQ(responses.size(), 2U);
        EXPECT_TRUE(responses[0].ok && responses[1].ok);
        auto const replies = readerProbe().text;
        auto const windows = readerProbe().hidden;
        runtime.take();

        auto const first = alone(founder, prompts[0]);
        auto const second = alone(joiner, prompts[1]);
        EXPECT_EQ(replies[0], first.first);
        EXPECT_EQ(windows[0], first.second);
        EXPECT_EQ(replies[1], second.first);
        EXPECT_EQ(windows[1], second.second);
    }
}

// Given an incremental backbone
// When a request that selects a LoRA adapter is submitted
// Then it is refused at submission, with a reason that names the LoRA selection
TEST_F(LlmRunnerIncrementalTest, ALoraSelectionIsRefusedAtSubmission)
{
    ms::MultiStageRuntime runtime;
    load(runtime);
    rt::LLMGenerationRequest parsed = makeGreedyRequest(makePrompt(6, 0), kMaxGenerateLength);
    parsed.loraWeightsName = "adapter";
    ms::PortBindings payload = prompt(makePrompt(6, 0));
    payload.bind("request:llm_request",
        ms::PortValue{&parsed, {1}, ms::PortKind::kRequest, static_cast<int32_t>(sizeof(rt::LLMGenerationRequest)),
            /*complete=*/true});
    ms::Sinks sinks;
    sinks.text = rt::StreamChannel::create();
    std::string error;
    EXPECT_EQ(runtime.submit(payload, sinks, error), nullptr);
    EXPECT_NE(error.find("LoRA"), std::string::npos) << error;
}
