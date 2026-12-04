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

// An llm.backbone over an MTP deployment of fake engines, read on its hidden-state port the way a talker reads a
// thinker: what the reader receives, one-shot and incremental, against the same base model served without a draft,
// and what the stage refuses when the base engine has no accept-layer output.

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
#include <vector>

using namespace trt_edgellm;
using namespace substitute_engine;
namespace ms = rt::multiStage;

namespace
{

constexpr char const* kReaderRunner = "unittest.speculative.reader";
constexpr int64_t kMaxGenerateLength{12};
//! The deployment's KV capacity, which the backbone stage is sized to.
constexpr int64_t kMaxSeq{kMtpKvCacheCapacity};

//! Whether the next speculative base engine exposes accept_hidden_states.
bool sBaseWritesAcceptHidden{true};
//! Whether the next engines decode every row to one token, so that the base accepts every draft.
bool sEnginesAgree{false};
//! Whether the next runtime drafts whatever its stage's spec_decode says, as a thinker a server shares does.
bool sDraftAlways{false};
//! Whether the next speculative base starts each verification round only once the reader has read the last one.
bool sHoldEachRound{false};

//! Guards what the reader records while the reply grows, which a held base waits on.
std::mutex sReadMutex;
std::condition_variable sRead;

//! A request that samples at @p temperature from the top @p topK, otherwise the one makeGreedyRequest builds.
rt::LLMGenerationRequest makeSampledRequest(std::string const& prompt, float temperature, int64_t topK)
{
    auto request = makeGreedyRequest(prompt, kMaxGenerateLength);
    request.temperature = temperature;
    request.topK = topK;
    return request;
}

Json makeMtpDraftConfig()
{
    Json config = makeSpecDraftConfig("mtp", kVerifySize);
    // MTP's draft consumes the base hidden state unchanged, so this equals the base hidden size.
    config["base_model_hidden_size"] = config["hidden_size"];
    return config;
}

//! The MTP base model's config, as a deployment with no draft loads it.
Json makeUndraftedBaseConfig()
{
    Json config = makeSpecBaseConfig("mtp", kVerifySize);
    config["spec_decode_type"] = "none";
    config["engine_role"] = "llm";
    config["builder_config"]["spec_base"] = false;
    config["builder_config"].erase("max_spec_verify_tokens");
    return config;
}

//! What the reader received for one request.
struct Received
{
    std::vector<int32_t> reply;
    std::vector<int32_t> promptIds;
    //! The hidden-state window, as fp16 bits, and its rows.
    std::vector<uint16_t> window;
    int64_t windowRows{0};
    //! The reply's length at each read that found it longer but not yet complete.
    std::vector<int64_t> lengths;
};

std::vector<Received>& received()
{
    static std::vector<Received> sInstance;
    return sInstance;
}

//! The base model behind both deployments. A speculative base names the accept layer accept_hidden_states, beside the
//! draft's feed; one with no draft names it hidden_states.
std::unique_ptr<rt::LLMInferenceRuntime> makeFakeRuntime(rt::DeploymentOptions const& deployment, cudaStream_t stream)
{
    auto base = makeFakeEngine(makeSpecBaseConfig("mtp", kVerifySize));
    if (sEnginesAgree)
    {
        base->forceOutputTokens(agreedLogitsRows(kAgreedToken));
    }
    if (!deployment.draftingConfig.has_value() && !sDraftAlways)
    {
        base->exposeAcceptHiddenStates(binding_names::kOutputHiddenStates);
        return std::make_unique<rt::LLMInferenceRuntime>(
            makeVanillaArtifacts(deployment.engineDir, std::move(base), stream), deployment, stream);
    }
    if (sBaseWritesAcceptHidden)
    {
        base->exposeAcceptHiddenStates();
    }
    if (sHoldEachRound)
    {
        // The first forward is the prefill; each later one verifies a round, and waits until the reader has read the
        // reply the round before left, so that each read shows one round.
        base->beforeForward([forwards = 0, seen = size_t{0}]() mutable {
            std::unique_lock<std::mutex> lock(sReadMutex);
            auto const& lengths = received().front().lengths;
            if (forwards++ > 0)
            {
                sRead.wait_for(lock, std::chrono::seconds{30}, [&]() { return lengths.size() > seen; });
            }
            seen = lengths.size();
        });
    }
    auto draft = makeFakeEngine(makeSpecBaseConfig("mtp", kVerifySize));
    draft->actAsDraftEngine();
    if (sEnginesAgree)
    {
        draft->forceOutputTokens(agreedLogitsRows(kAgreedToken));
    }
    auto drafted = deployment;
    if (!drafted.draftingConfig.has_value())
    {
        drafted.draftingConfig = makeMtpDrafting();
    }
    return std::make_unique<rt::LLMInferenceRuntime>(
        makeSpecArtifacts(deployment.engineDir, makeMtpDrafting(), std::move(base), std::move(draft), stream),
        std::move(drafted), stream);
}

//! Reads the backbone's whole reply, its prompt ids and its hidden-state window, the inputs a talker reads.
class Reader final : public ms::IStage
{
public:
    explicit Reader(ms::StageInitContext const&) {}

    void preallocate() override {}

    bool admit(ms::StageExecContext const&, std::string&) override
    {
        return true;
    }

    void prepare(ms::StageExecContext&) override {}

    ms::StageStatus step(ms::StageExecContext& ctx) override
    {
        auto const* text = ctx.in->find("text");
        auto& slot = received().at(static_cast<size_t>(ctx.slot->batchSlot));
        if (!text->complete)
        {
            auto const length = text->shape.empty() ? int64_t{0} : text->shape.front();
            {
                std::lock_guard<std::mutex> const guard(sReadMutex);
                if (length > 0 && (slot.lengths.empty() || slot.lengths.back() != length))
                {
                    slot.lengths.push_back(length);
                }
            }
            sRead.notify_all();
            return ms::StageStatus::kBlocked;
        }
        auto const* values = static_cast<int32_t const*>(text->data);
        slot.reply.assign(values, values + (text->shape.empty() ? 0 : text->shape.front()));
        auto const* prompt = ctx.in->find("prompt_ids");
        if (prompt != nullptr && prompt->data != nullptr)
        {
            auto const* ids = static_cast<int32_t const*>(prompt->data);
            slot.promptIds.assign(ids, ids + prompt->shape.front());
        }
        auto const* hidden = ctx.in->find("hidden");
        if (hidden != nullptr && hidden->data != nullptr)
        {
            slot.windowRows = hidden->shape[0];
            slot.window.resize(static_cast<size_t>(hidden->shape[0] * hidden->shape[1]));
            CUDA_CHECK(cudaMemcpyAsync(slot.window.data(), hidden->data, slot.window.size() * sizeof(uint16_t),
                cudaMemcpyDeviceToHost, ctx.stream));
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
        }
        ms::PortValue done{mNothing.data(), {0}, ms::PortKind::kText, static_cast<int32_t>(sizeof(int32_t))};
        done.complete = true;
        ctx.out->bind("done", done);
        return ms::StageStatus::kDone;
    }

    void stepCohort(std::vector<ms::StageExecContext*> const& members, std::vector<ms::StageStatus>& statuses) override
    {
        for (size_t i = 0; i < members.size(); ++i)
        {
            statuses[i] = step(*members[i]);
        }
    }

    void finish(ms::StageExecContext&, ms::FinishReason) override {}

    void reset() override {}

private:
    std::vector<int32_t> mNothing{0};
};

ms::RunnerDecl readerDeclaration()
{
    ms::RunnerDecl decl;
    decl.name = kReaderRunner;
    decl.kind = ms::StageKind::kHost;
    decl.ports = {{"done", ms::PortKind::kText}};
    decl.inputs = {"text", "prompt_ids", "hidden"};
    decl.batches = true;
    return decl;
}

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

class LlmRunnerSpeculativeTest : public ModelDirTest
{
protected:
    std::filesystem::path stageModelDir() override
    {
        mUndraftedDir = writeModelDir("llmRunnerUndraftedTests", makeUndraftedBaseConfig());
        return writeSpecModelDir(
            "llmRunnerSpeculativeTests", makeSpecBaseConfig("mtp", kVerifySize), makeMtpDraftConfig());
    }

    void TearDown() override
    {
        sBaseWritesAcceptHidden = true;
        sEnginesAgree = false;
        sDraftAlways = false;
        sHoldEachRound = false;
        std::filesystem::remove_all(mUndraftedDir);
        ModelDirTest::TearDown();
    }

    //! The graph the builder writes for a thinker and what reads it: the backbone drafts when @p speculative, steps
    //! through a runtime session on a lane of its own when @p incremental, and emits the prompt-id and hidden-state
    //! ports the reader reads when @p withReader; otherwise it is the backbone alone with its text terminal. Without
    //! @p withSpecDecode a speculative deployment's stage carries no spec_decode.
    void load(ms::MultiStageRuntime& runtime, bool speculative, bool incremental, bool withReader = true,
        bool withSpecDecode = true)
    {
        auto const port = [](char const* id, char const* kind, bool terminal) {
            Json value{{"id", id}, {"kind", kind}, {"transport", "chunk_stream"}};
            if (terminal)
            {
                value["terminal"] = true;
            }
            return value;
        };
        auto const input = [](char const* name, char const* from, char const* onMissing) {
            return Json{{"name", name}, {"from", from}, {"on_missing", onMissing}};
        };
        Json config{{"max_generate_length", kMaxGenerateLength}, {"temperature", 0.0}, {"top_k", 1}, {"top_p", 1.0},
            {"accept_hidden_layer", 1}, {"incremental", incremental}};
        if (speculative && withSpecDecode)
        {
            config["spec_decode"]
                = {{"draft_top_k", kDraftingTopK}, {"draft_step", kDraftingStep}, {"verify_tokens", kVerifySize}};
        }
        Json emits = Json::array({port("text", "text", true)});
        if (withReader)
        {
            emits.push_back(port("prompt_ids", "text", false));
            emits.push_back(port("accept_hidden", "hidden", false));
        }
        Json backbone{{"id", "llm"}, {"runner", "llm.backbone"}, {"artifact", "."}, {"kind", "autoregressive"},
            {"max_batch", kMaxBatchSize}, {"max_seq", kMaxSeq}, {"config", config},
            {"inputs",
                Json::array(
                    {input("prompt", "request:messages", "fail"), input("request", "request:llm_request", "skip")})},
            {"emits", emits}};
        Json stages = Json::array({backbone});
        Json terminals = Json::array({"llm:text"});
        if (withReader)
        {
            Json reader{{"id", "reader"}, {"runner", kReaderRunner}, {"kind", "host"}, {"max_batch", kMaxBatchSize},
                {"inputs",
                    Json::array({input("text", "llm:text", "fail"), input("prompt_ids", "llm:prompt_ids", "skip"),
                        input("hidden", "llm:accept_hidden", "fail")})},
                {"emits", Json::array({port("done", "text", true)})}};
            if (incremental)
            {
                stages[0]["stream_lane"] = 0;
                reader["stream_lane"] = 1;
            }
            stages.push_back(reader);
            terminals.push_back("reader:done");
        }
        auto const dir = speculative ? mModelDir : mUndraftedDir;
        std::ofstream(dir / "multistage_config.json") << Json{{"schema_version", ms::MultiStageConfig::kSchemaVersion},
            {"label", "speculative-reader"}, {"stages", stages},
            {"terminals", terminals}}.dump(2);
        runtime.load(dir.string(), mShared, &testRunners());
    }

    //! What the reader receives for a greedy request with @p prompt on a fresh runtime, and the backbone's report.
    std::pair<Received, Json> serve(std::string const& prompt, bool speculative, bool incremental)
    {
        ms::MultiStageRuntime runtime;
        load(runtime, speculative, incremental);
        received().assign(kMaxBatchSize, Received{});
        mPrompts.push_back(prompt);
        mRequests.push_back(makeGreedyRequest(prompt, kMaxGenerateLength));
        ms::PortBindings payload;
        payload.bind("request:messages",
            ms::PortValue{mPrompts.back().data(), {static_cast<int64_t>(mPrompts.back().size())}, ms::PortKind::kText,
                /*elementBytes=*/1, /*complete=*/true});
        payload.bind("request:llm_request",
            ms::PortValue{&mRequests.back(), {1}, ms::PortKind::kRequest,
                static_cast<int32_t>(sizeof(rt::LLMGenerationRequest)), /*complete=*/true});
        ms::Sinks sinks;
        sinks.text = rt::StreamChannel::create();
        std::string error;
        EXPECT_NE(runtime.submit(payload, sinks, error), nullptr) << error;
        auto const responses = runtime.run();
        EXPECT_TRUE(responses.size() == 1 && responses.front().ok)
            << (responses.empty() ? std::string{"no response"} : responses.front().error);
        Json report = responses.empty() ? Json{} : responses.front().stageDiagnostics.at("llm");
        runtime.take();
        return {received().front(), report};
    }

    //! Submits @p request for @p prompt, bound as serve() binds it; null, with @p error set, when it is refused.
    ms::RequestSlot* submit(
        ms::MultiStageRuntime& runtime, std::string const& prompt, rt::LLMGenerationRequest request, std::string& error)
    {
        mPrompts.push_back(prompt);
        mRequests.push_back(std::move(request));
        ms::PortBindings payload;
        payload.bind("request:messages",
            ms::PortValue{mPrompts.back().data(), {static_cast<int64_t>(mPrompts.back().size())}, ms::PortKind::kText,
                /*elementBytes=*/1, /*complete=*/true});
        payload.bind("request:llm_request",
            ms::PortValue{&mRequests.back(), {1}, ms::PortKind::kRequest,
                static_cast<int32_t>(sizeof(rt::LLMGenerationRequest)), /*complete=*/true});
        ms::Sinks sinks;
        sinks.text = rt::StreamChannel::create();
        return runtime.submit(payload, sinks, error);
    }

    std::filesystem::path mUndraftedDir;
    rt::SharedResources mShared;
    std::deque<std::string> mPrompts;
    //! Borrowed by the runtime until take().
    std::deque<rt::LLMGenerationRequest> mRequests;
};

} // namespace

// Given a backbone over an MTP deployment whose base engine writes accept_hidden_states, and a reader of its reply,
//       prompt ids and hidden-state port, the way a talker reads a thinker
// When a greedy request runs on it, one-shot and incremental, and on a backbone of the same kind over the same base
//      model with no draft
// Then the speculative backbone verified drafts, and the reader receives from it the reply, the prompt ids and the
//      hidden-state window, one row per prompt token, that it receives from the backbone with no draft
TEST_F(LlmRunnerSpeculativeTest, ASpeculativeBackboneFeedsWhatAnUndraftedOneFeeds)
{
    auto const prompt = makePrompt(9, 1);
    for (bool const incremental : {false, true})
    {
        SCOPED_TRACE(incremental ? "incremental" : "one-shot");
        auto const undrafted = serve(prompt, /*speculative=*/false, incremental).first;
        auto const [drafted, report] = serve(prompt, /*speculative=*/true, incremental);
        ASSERT_GT(report.at("spec_verify_count").get<int32_t>(), 0)
            << "the backbone verified no draft, so this proves nothing";
        ASSERT_EQ(undrafted.reply.size(), static_cast<size_t>(kMaxGenerateLength));
        ASSERT_EQ(undrafted.promptIds.size(), prompt.size());
        ASSERT_EQ(undrafted.windowRows, static_cast<int64_t>(prompt.size()));
        EXPECT_EQ(drafted.reply, undrafted.reply);
        EXPECT_EQ(drafted.promptIds, undrafted.promptIds);
        EXPECT_EQ(drafted.window, undrafted.window);
    }
}

// Given an incremental backbone over an MTP deployment whose base accepts every draft token and starts each
//       verification round only once a reader of its reply, on another lane, has read the last one
// When a greedy request runs on it, and on an incremental backbone over the same base model with no draft
// Then the speculative backbone took more than one token per verification step, the reader saw a round lengthen the
//      reply by more than one token before the reply was complete, and it receives from it the whole reply,
//      max_generate_length tokens, that it receives from the backbone with no draft
TEST_F(LlmRunnerSpeculativeTest, AnIncrementalSpeculativeBackboneCommitsEveryAcceptedToken)
{
    sEnginesAgree = true;
    auto const prompt = makePrompt(9, 1);
    auto const undrafted = serve(prompt, /*speculative=*/false, /*incremental=*/true).first;
    sHoldEachRound = true;
    auto const [drafted, report] = serve(prompt, /*speculative=*/true, /*incremental=*/true);
    ASSERT_GT(report.at("spec_acceptance_length").get<float>(), 1.0F)
        << "no verification step accepted a draft, so this proves nothing";
    ASSERT_EQ(undrafted.reply.size(), static_cast<size_t>(kMaxGenerateLength));
    EXPECT_EQ(drafted.reply, undrafted.reply);
    bool roundShown = false;
    for (size_t read = 1; read < drafted.lengths.size(); ++read)
    {
        roundShown = roundShown || drafted.lengths[read] - drafted.lengths[read - 1] > 1;
    }
    EXPECT_TRUE(roundShown) << ::testing::PrintToString(drafted.lengths);
}

// Given an MTP deployment whose base engine has no accept_hidden_states output
// When a graph whose backbone emits a hidden-state port loads it, and a graph whose backbone emits only its text
// Then the first fails to load, naming the missing output, and the second loads and serves a reply
TEST_F(LlmRunnerSpeculativeTest, ASpeculativeBaseWithoutTheAcceptOutputFeedsNoHiddenPort)
{
    sBaseWritesAcceptHidden = false;
    for (bool const incremental : {false, true})
    {
        SCOPED_TRACE(incremental ? "incremental" : "one-shot");
        ms::MultiStageRuntime refused;
        try
        {
            load(refused, /*speculative=*/true, incremental);
            ADD_FAILURE() << "a hidden-state port loaded over a base engine that cannot write it";
        }
        catch (std::exception const& error)
        {
            EXPECT_NE(std::string(error.what()).find("accept_hidden_states"), std::string::npos) << error.what();
        }

        ms::MultiStageRuntime textOnly;
        load(textOnly, /*speculative=*/true, incremental, /*withReader=*/false);
        mPrompts.push_back(makePrompt(9, 1));
        ms::PortBindings payload;
        payload.bind("request:messages",
            ms::PortValue{mPrompts.back().data(), {static_cast<int64_t>(mPrompts.back().size())}, ms::PortKind::kText,
                /*elementBytes=*/1, /*complete=*/true});
        ms::Sinks sinks;
        sinks.text = rt::StreamChannel::create();
        std::string error;
        ASSERT_NE(textOnly.submit(payload, sinks, error), nullptr) << error;
        auto const responses = textOnly.run();
        ASSERT_EQ(responses.size(), 1U);
        EXPECT_TRUE(responses.front().ok) << responses.front().error;
        EXPECT_EQ(
            responses.front().stageDiagnostics.at("llm").at("generated_tokens").get<int64_t>(), kMaxGenerateLength);
        textOnly.take();
    }
}

// Given an MTP runtime whose base engine has no accept_hidden_states output, handed to a backbone by a factory the way
//       a server shares its thinker, and a graph whose backbone carries no spec_decode but emits a hidden-state port
// When the graph loads
// Then it fails to load, naming the missing output
TEST_F(LlmRunnerSpeculativeTest, AHiddenPortIsRefusedOverADraftingRuntimeTheGraphDoesNotMark)
{
    sBaseWritesAcceptHidden = false;
    sDraftAlways = true;
    ms::MultiStageRuntime refused;
    try
    {
        load(refused, /*speculative=*/true, /*incremental=*/false, /*withReader=*/true, /*withSpecDecode=*/false);
        ADD_FAILURE() << "a hidden-state port loaded over a base engine that cannot write it";
    }
    catch (std::exception const& error)
    {
        EXPECT_NE(std::string(error.what()).find("accept_hidden_states"), std::string::npos) << error.what();
    }
}

// Given an incremental backbone over an MTP deployment, whose speculative decoder takes one set of sampling
//       parameters per batch, and a greedy request submitted to its cohort
// When a request that samples is submitted to the same cohort, and again once the cohort has run
// Then the first submission is refused with a reason that names the sampling, the greedy request verifies drafts,
//      and the request that samples is served in a cohort of its own
TEST_F(LlmRunnerSpeculativeTest, AnIncrementalSpeculativeCohortRefusesARequestThatSamplesOtherwise)
{
    auto const greedyPrompt = makePrompt(9, 1);
    auto const sampledPrompt = makePrompt(7, 0);
    ms::MultiStageRuntime runtime;
    load(runtime, /*speculative=*/true, /*incremental=*/true, /*withReader=*/false);
    std::string error;
    ASSERT_NE(submit(runtime, greedyPrompt, makeGreedyRequest(greedyPrompt, kMaxGenerateLength), error), nullptr)
        << error;
    EXPECT_EQ(submit(runtime, sampledPrompt, makeSampledRequest(sampledPrompt, 0.8F, 4), error), nullptr);
    EXPECT_NE(error.find("sampling"), std::string::npos) << error;
    auto responses = runtime.run();
    ASSERT_EQ(responses.size(), 1U);
    EXPECT_TRUE(responses.front().ok) << responses.front().error;
    ASSERT_GT(responses.front().stageDiagnostics.at("llm").at("spec_verify_count").get<int32_t>(), 0)
        << "the backbone verified no draft, so this proves nothing";
    runtime.take();

    ASSERT_NE(submit(runtime, sampledPrompt, makeSampledRequest(sampledPrompt, 0.8F, 4), error), nullptr) << error;
    responses = runtime.run();
    ASSERT_EQ(responses.size(), 1U);
    EXPECT_TRUE(responses.front().ok) << responses.front().error;
    runtime.take();
}

// Given an incremental backbone over an MTP deployment
// When two requests that opt out of speculative decoding and sample differently are submitted to one cohort
// Then both are seated and served as one cohort and neither verifies a draft: the default decoder samples each row
//      with its own parameters
TEST_F(LlmRunnerSpeculativeTest, OptOutsShareAnIncrementalSpeculativeCohortWhateverTheySample)
{
    std::vector<std::pair<std::string, std::pair<float, int64_t>>> const asks{
        {makePrompt(9, 1), {0.5F, 2}}, {makePrompt(7, 0), {0.8F, 4}}};
    ms::MultiStageRuntime runtime;
    load(runtime, /*speculative=*/true, /*incremental=*/true, /*withReader=*/false);
    for (auto const& [prompt, sampling] : asks)
    {
        auto request = makeSampledRequest(prompt, sampling.first, sampling.second);
        request.disableSpecDecode = true;
        std::string error;
        ASSERT_NE(submit(runtime, prompt, std::move(request), error), nullptr) << error;
    }
    auto const responses = runtime.run();
    ASSERT_EQ(responses.size(), 2U);
    for (auto const& response : responses)
    {
        EXPECT_TRUE(response.ok) << response.error;
        EXPECT_EQ(response.stageDiagnostics.at("llm").at("spec_verify_count").get<int32_t>(), 0);
    }
    runtime.take();
}
