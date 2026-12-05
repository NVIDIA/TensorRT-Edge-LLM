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

// A sequence admitted into a runtime session with a capture window has its prompt's hidden states written there by
// its context step, for a consumer that reads them while the sequence decodes. The fake engine writes a distinct
// hidden row per token, and what the blocking path captures on the same engine is the reference.

#include "fakeEngineExecutor.h"
#include "substituteEngine.h"

#include "common/pagedKvTypes.h"
#include "runtime/llmInferenceRuntime.h"
#include "runtime/runtimeSession.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace trt_edgellm;
using namespace substitute_engine;

namespace
{

//! Any layer but 0, which is the input-embeddings slot.
constexpr int32_t kAcceptLayer{1};
constexpr int64_t kMaxGenerateLength{3};
//! The tiny deployments' hidden width.
constexpr int64_t kHiddenSize{64};
//! The byte a window is filled with before a context step, so a row it did not write is recognisable.
constexpr int32_t kUnwrittenByte{0xFF};
constexpr uint16_t kUnwrittenHalf{0xFFFF};

rt::HiddenCaptureTarget makeTarget(rt::Tensor* window, int32_t acceptLayer = kAcceptLayer, bool restorePrefix = false)
{
    rt::HiddenCaptureTarget target;
    target.window = window;
    target.acceptLayer = acceptLayer;
    target.restorePrefix = restorePrefix;
    return target;
}

rt::ScheduledSequenceDescriptor contextStep(rt::RequestId requestId, rt::AdmissionResult const& admitted)
{
    return rt::ScheduledSequenceDescriptor{rt::SequenceIdentity{requestId, admitted.ref}, rt::SequenceWork::kContext,
        admitted.promptLength - admitted.prefillStart, admitted.prefillStart, true};
}

//! Decode the one resident until it leaves; false if a step failed or it outlived its budget.
bool decodeToEnd(rt::RuntimeSession& session, rt::RequestId requestId, rt::AdmissionResult const& admitted)
{
    int32_t committed = admitted.promptLength;
    for (int64_t step = 0; step < kMaxGenerateLength && !session.idle(); ++step)
    {
        rt::StepResult const result = session.execute({rt::ScheduledSequenceDescriptor{
            rt::SequenceIdentity{requestId, admitted.ref}, rt::SequenceWork::kDecode, 1, committed, true}});
        if (!result.ok)
        {
            return false;
        }
        ++committed;
    }
    return session.idle();
}

rt::LLMGenerationRequest makeTokenizedRequest(std::vector<int32_t> tokenIds, int64_t maxGenerateLength)
{
    rt::LLMGenerationRequest request = makeGreedyRequest("x", maxGenerateLength);
    request.preTokenizedInputIds = {std::move(tokenIds)};
    return request;
}

class CaptureFixture : public ModelDirTest
{
protected:
    //! A {rows, width} FP16 window with every byte kUnwrittenByte.
    rt::Tensor makeWindow(int64_t rows, int64_t width = kHiddenSize)
    {
        rt::Tensor window({rows, width}, rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF, "captureWindow");
        CUDA_CHECK(cudaMemsetAsync(window.rawPointer(), kUnwrittenByte, window.getMemoryCapacity(), mStream));
        return window;
    }

    //! The first @p rows rows of a row-major tensor @p width wide, as raw FP16 bits.
    std::vector<uint16_t> readRows(rt::Tensor const& tensor, int64_t rows, int64_t width = kHiddenSize)
    {
        std::vector<uint16_t> host(static_cast<size_t>(rows * width));
        CUDA_CHECK(cudaMemcpyAsync(
            host.data(), tensor.rawPointer(), host.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, mStream));
        CUDA_CHECK(cudaStreamSynchronize(mStream));
        return host;
    }
};

class RuntimeSessionCaptureTest : public CaptureFixture
{
protected:
    std::filesystem::path stageModelDir() override
    {
        return writeModelDir("runtimeSessionCaptureTests", makeTinyVanillaConfig());
    }

    //! @param hiddenBinding What the engine calls its accept-layer output; empty for an engine without one.
    rt::LLMInferenceRuntime makeCapturingRuntime(std::string const& hiddenBinding = binding_names::kAcceptHiddenStates)
    {
        auto engine = makeFakeEngine();
        if (!hiddenBinding.empty())
        {
            engine->exposeAcceptHiddenStates(hiddenBinding);
        }
        return makeRuntime(makeVanillaArtifacts(mModelDir, std::move(engine), mStream));
    }
};

//! Parameterized on the binding name a non-speculative thinker gives its accept-layer output.
class RuntimeSessionCaptureBindingTest : public RuntimeSessionCaptureTest,
                                         public ::testing::WithParamInterface<char const*>
{
};

//! Large enough for one page and a little to be published and then reused.
Json makeCaptureReuseConfig()
{
    Json config = makeTinyVanillaConfig();
    config["builder_config"]["max_input_len"] = 256;
    config["builder_config"]["max_kv_cache_capacity"] = 256;
    config["builder_config"]["max_kv_pool_pages"] = rt::computeMinimumKvPoolPages(kMaxBatchSize, 256);
    return config;
}

class RuntimeSessionCaptureReuseTest : public CaptureFixture
{
protected:
    std::filesystem::path stageModelDir() override
    {
        return writeModelDir("runtimeSessionCaptureReuseTests", makeCaptureReuseConfig());
    }

    static rt::ContextCacheConfig makeCacheConfig()
    {
        rt::ContextCacheConfig cacheConfig;
        cacheConfig.enabled = true;
        cacheConfig.maxRecords = 16;
        cacheConfig.maxSnapshots = 64;
        cacheConfig.encoderEmbeddingCacheBudgetBytes = 0;
        return cacheConfig;
    }
};

} // namespace

// Given two runtimes over a fake engine that writes a distinct hidden row per prompt token, under either binding name
//       a non-speculative thinker gives its accept-layer output
// When one runs a request through handleRequest with hidden capture, and the other admits the same request into a
//      session with a capture window and runs its context step
// Then the window's first promptLength rows hold the bytes the blocking path captured, the session reports the prompt
//      ids the blocking path captured, the request carries the prompt the template rendered as the blocking path's
//      does, and the rows are unchanged once the sequence has decoded to its end
TEST_P(RuntimeSessionCaptureBindingTest, AContextStepFillsTheWindowAsTheBlockingPathCaptures)
{
    constexpr rt::RequestId kRequestId{7};
    auto request = makeGreedyRequest(makePrompt(5), kMaxGenerateLength);
    request.acceptHiddenLayer = kAcceptLayer;

    auto blocking = makeCapturingRuntime(GetParam());
    rt::LLMGenerationResponse response;
    ASSERT_TRUE(blocking.handleRequest(request, response, mStream, /*outputThinkerEmbeddings=*/true));
    rt::Tensor const* const captured = blocking.getBaseModelHiddenStates(kAcceptLayer);
    ASSERT_NE(captured, nullptr);
    ASSERT_EQ(blocking.getBaseModelInputTokenIds().size(), 1U);
    std::vector<int32_t> const expectedPrompt = blocking.getBaseModelInputTokenIds().front();
    auto const promptLength = static_cast<int64_t>(expectedPrompt.size());
    ASSERT_GE(promptLength, 2);
    std::vector<uint16_t> const expectedRows = readRows(*captured, promptLength);
    // The reference has to tell positions apart, or a row written to the wrong place would match.
    ASSERT_FALSE(
        std::equal(expectedRows.begin(), expectedRows.begin() + kHiddenSize, expectedRows.begin() + kHiddenSize))
        << "the fake engine wrote the same hidden row for two prompt tokens";
    ASSERT_EQ(request.formattedRequests.size(), 1U);

    auto sessionRuntime = makeCapturingRuntime(GetParam());
    std::unique_ptr<rt::RuntimeSession> session = sessionRuntime.openSession(mStream);
    ASSERT_NE(session, nullptr);
    rt::Tensor window = makeWindow(promptLength + 4);
    auto sessionRequest = makeGreedyRequest(makePrompt(5), kMaxGenerateLength);
    sessionRequest.acceptHiddenLayer = kAcceptLayer;
    rt::AdmissionResult const admitted
        = session->admitWithCapture(sessionRequest, kRequestId, nullptr, makeTarget(&window));
    ASSERT_EQ(admitted.status, rt::AdmissionResult::Status::kAdmitted);
    ASSERT_EQ(admitted.promptLength, promptLength);
    ASSERT_EQ(admitted.prefillStart, 0);

    rt::StepResult const context = session->execute({contextStep(kRequestId, admitted)});
    ASSERT_TRUE(context.ok);
    ASSERT_TRUE(context.finished.empty()) << "the sequence must still be resident to be asked for its prompt";
    EXPECT_EQ(readRows(window, promptLength), expectedRows);
    EXPECT_EQ(session->promptIds(admitted.ref), expectedPrompt);
    ASSERT_EQ(sessionRequest.formattedRequests.size(), 1U);
    EXPECT_EQ(sessionRequest.formattedRequests.front().formattedCompleteRequest,
        request.formattedRequests.front().formattedCompleteRequest);

    ASSERT_TRUE(decodeToEnd(*session, kRequestId, admitted));
    EXPECT_EQ(readRows(window, promptLength), expectedRows) << "a decode step wrote into the window";
}

INSTANTIATE_TEST_SUITE_P(EitherBindingName, RuntimeSessionCaptureBindingTest,
    ::testing::Values(binding_names::kAcceptHiddenStates, binding_names::kOutputHiddenStates));

// Given a runtime over a fake engine without an accept-layer output, which serves a request that captures nothing
// When the same request runs through handleRequest with hidden capture
// Then the request fails and no hidden states are registered, rather than the capture handing out a window the engine
//      never wrote
TEST_F(RuntimeSessionCaptureTest, TheBlockingPathRefusesACaptureTheEngineCannotWrite)
{
    auto request = makeGreedyRequest(makePrompt(5), kMaxGenerateLength);
    request.acceptHiddenLayer = kAcceptLayer;

    auto blocking = makeCapturingRuntime(/*hiddenBinding=*/"");
    rt::LLMGenerationResponse response;
    ASSERT_TRUE(blocking.handleRequest(request, response, mStream, /*outputThinkerEmbeddings=*/false));

    EXPECT_FALSE(blocking.handleRequest(request, response, mStream, /*outputThinkerEmbeddings=*/true));
    EXPECT_EQ(blocking.getBaseModelHiddenStates(kAcceptLayer), nullptr);
}

// Given an open session over an engine with an accept-layer output, and one over an engine without it
// When a request is admitted with a capture target the session cannot honour -- a window with fewer rows than the
//      prompt, a window of another width, the input-embedding slot as the accept layer, a request to restore a reused
//      prefix, or any target on the engine without the output
// Then each admission is refused with std::invalid_argument and leaves its session idle, and the same request with a
//      valid target is then admitted
TEST_F(RuntimeSessionCaptureTest, AnUnhonourableTargetIsRefusedAtAdmission)
{
    constexpr rt::RequestId kRequestId{9};
    auto const request = makeGreedyRequest(makePrompt(5), kMaxGenerateLength);
    constexpr int64_t kRows{64};

    auto runtime = makeCapturingRuntime();
    std::unique_ptr<rt::RuntimeSession> session = runtime.openSession(mStream);
    ASSERT_NE(session, nullptr);
    rt::Tensor shortWindow = makeWindow(2);
    rt::Tensor narrowWindow = makeWindow(kRows, kHiddenSize + 1);
    rt::Tensor window = makeWindow(kRows);

    EXPECT_THROW(
        session->admitWithCapture(request, kRequestId, nullptr, makeTarget(&shortWindow)), std::invalid_argument);
    EXPECT_THROW(
        session->admitWithCapture(request, kRequestId, nullptr, makeTarget(&narrowWindow)), std::invalid_argument);
    EXPECT_THROW(session->admitWithCapture(request, kRequestId, nullptr, makeTarget(&window, /*acceptLayer=*/0)),
        std::invalid_argument);
    EXPECT_THROW(session->admitWithCapture(
                     request, kRequestId, nullptr, makeTarget(&window, kAcceptLayer, /*restorePrefix=*/true)),
        std::invalid_argument);
    EXPECT_TRUE(session->idle());

    rt::AdmissionResult const admitted = session->admitWithCapture(request, kRequestId, nullptr, makeTarget(&window));
    ASSERT_EQ(admitted.status, rt::AdmissionResult::Status::kAdmitted);
    ASSERT_TRUE(session->execute({contextStep(kRequestId, admitted)}).ok);
    ASSERT_TRUE(decodeToEnd(*session, kRequestId, admitted));

    auto plainRuntime = makeCapturingRuntime(/*hiddenBinding=*/"");
    std::unique_ptr<rt::RuntimeSession> plainSession = plainRuntime.openSession(mStream);
    ASSERT_NE(plainSession, nullptr);
    EXPECT_THROW(
        plainSession->admitWithCapture(request, kRequestId, nullptr, makeTarget(&window)), std::invalid_argument);
    EXPECT_TRUE(plainSession->idle());
}

// Given a session over a context-reuse deployment in which a finished sequence has published its prompt's first page
// When the same prompt is admitted once with a capture window and once without
// Then the capturing sequence reuses nothing and its context step writes a window row for every prompt position,
//      while the sequence admitted without one starts past the published page
TEST_F(RuntimeSessionCaptureReuseTest, ACapturingSequenceComputesItsWholePrompt)
{
    constexpr int32_t kPrefix = rt::kTOKENS_PER_PAGE;
    auto engine = makeFakeEngine(makeCaptureReuseConfig());
    engine->exposeAcceptHiddenStates();
    rt::LLMInferenceRuntime runtime{makeVanillaArtifacts(mModelDir, std::move(engine), mStream), mModelDir.string(),
        /*multimodalEngineDir=*/"", {}, std::nullopt, mStream, makeCacheConfig()};
    ASSERT_TRUE(runtime.supportsSeatedAdmission());
    std::unique_ptr<rt::RuntimeSession> session = runtime.openSession(mStream);
    ASSERT_NE(session, nullptr);

    std::vector<int32_t> prompt(static_cast<size_t>(kPrefix + 2));
    std::iota(prompt.begin(), prompt.end(), 1);
    auto const promptLength = static_cast<int64_t>(prompt.size());

    rt::AdmissionResult const publisher = session->admit(makeTokenizedRequest(prompt, kMaxGenerateLength), 1);
    ASSERT_EQ(publisher.status, rt::AdmissionResult::Status::kAdmitted);
    rt::StepResult const published = session->execute({contextStep(1, publisher)});
    ASSERT_TRUE(published.ok);
    ASSERT_TRUE(published.publishedPrefix);
    ASSERT_TRUE(decodeToEnd(*session, 1, publisher));

    rt::Tensor window = makeWindow(promptLength);
    rt::AdmissionResult const capturing
        = session->admitWithCapture(makeTokenizedRequest(prompt, kMaxGenerateLength), 2, nullptr, makeTarget(&window));
    ASSERT_EQ(capturing.status, rt::AdmissionResult::Status::kAdmitted);
    EXPECT_EQ(capturing.prefillStart, 0) << "a capturing sequence must not reuse a prefix it has no rows for";
    ASSERT_TRUE(session->execute({contextStep(2, capturing)}).ok);
    std::vector<uint16_t> const rows = readRows(window, promptLength);
    int64_t unwrittenRows = 0;
    for (int64_t row = 0; row < promptLength; ++row)
    {
        auto const first = rows.begin() + row * kHiddenSize;
        unwrittenRows += std::all_of(first, first + kHiddenSize, [](uint16_t bits) { return bits == kUnwrittenHalf; });
    }
    EXPECT_EQ(unwrittenRows, 0);
    ASSERT_TRUE(decodeToEnd(*session, 2, capturing));

    rt::AdmissionResult const reusing = session->admit(makeTokenizedRequest(prompt, kMaxGenerateLength), 3);
    ASSERT_EQ(reusing.status, rt::AdmissionResult::Status::kAdmitted);
    EXPECT_EQ(reusing.prefillStart, kPrefix) << "the fixture must reuse the page for a sequence that does not capture";
    ASSERT_TRUE(session->execute({contextStep(3, reusing)}).ok);
    ASSERT_TRUE(decodeToEnd(*session, 3, reusing));
}

// Given an open session over an engine with an accept-layer output, and a capture window as tall as the KV capacity
// When a prompt longer than the KV capacity is admitted with that window
// Then it is refused as too long for the engine, with the marker a server maps to HTTP 413, and nothing is resident
TEST_F(RuntimeSessionCaptureTest, APromptPastTheKvCapacityIsRefusedAsTooLong)
{
    constexpr int64_t kKvCapacity{64};
    auto runtime = makeCapturingRuntime();
    std::unique_ptr<rt::RuntimeSession> session = runtime.openSession(mStream);
    ASSERT_NE(session, nullptr);
    rt::Tensor window = makeWindow(kKvCapacity);

    std::string refusal;
    try
    {
        static_cast<void>(session->admitWithCapture(
            makeGreedyRequest(makePrompt(kKvCapacity + 16), kMaxGenerateLength), 11, nullptr, makeTarget(&window)));
    }
    catch (std::invalid_argument const& error)
    {
        refusal = std::string("invalid_argument: ") + error.what();
    }
    catch (std::runtime_error const& error)
    {
        refusal = error.what();
    }
    EXPECT_NE(refusal.find("EDGELLM_INPUT_TOO_LONG"), std::string::npos) << refusal;
    EXPECT_TRUE(session->idle());
}

// Given an open session over an engine with an accept-layer output, and a capture window as tall as the engine's
//       32-token input length
// When a prompt one token longer than the input length is admitted with that window
// Then it is refused as too long for the engine, with the marker a server maps to HTTP 413, and nothing is resident
TEST_F(RuntimeSessionCaptureTest, APromptPastTheInputLengthIsRefusedAsTooLong)
{
    constexpr int64_t kInputLength{32};
    auto runtime = makeCapturingRuntime();
    std::unique_ptr<rt::RuntimeSession> session = runtime.openSession(mStream);
    ASSERT_NE(session, nullptr);
    rt::Tensor window = makeWindow(kInputLength);

    std::string refusal;
    try
    {
        static_cast<void>(session->admitWithCapture(
            makeTokenizedRequest(promptTokenIds(makePrompt(kInputLength + 1)), kMaxGenerateLength), 12, nullptr,
            makeTarget(&window)));
    }
    catch (std::invalid_argument const& error)
    {
        refusal = std::string("invalid_argument: ") + error.what();
    }
    catch (std::runtime_error const& error)
    {
        refusal = error.what();
    }
    EXPECT_NE(refusal.find("EDGELLM_INPUT_TOO_LONG"), std::string::npos) << refusal;
    EXPECT_TRUE(session->idle());
}

// Given a capture admission whose cancel lands before its context step
// When the context step runs
// Then the step executes nothing, writes no row of the window, and files the sequence as cancelled
TEST_F(RuntimeSessionCaptureTest, ACancelBeforeTheContextStepWritesNoRow)
{
    constexpr rt::RequestId kRequestId{13};
    auto runtime = makeCapturingRuntime();
    std::unique_ptr<rt::RuntimeSession> session = runtime.openSession(mStream);
    ASSERT_NE(session, nullptr);
    rt::Tensor window = makeWindow(64);
    auto const cancel = std::make_shared<std::atomic<bool>>(false);
    rt::AdmissionResult const admitted = session->admitWithCapture(
        makeGreedyRequest(makePrompt(5), kMaxGenerateLength), kRequestId, cancel, makeTarget(&window));
    ASSERT_EQ(admitted.status, rt::AdmissionResult::Status::kAdmitted);

    cancel->store(true);
    rt::StepResult const result = session->execute({contextStep(kRequestId, admitted)});
    ASSERT_TRUE(result.ok);
    EXPECT_TRUE(result.execution.empty());
    ASSERT_EQ(result.finished.size(), 1U);
    EXPECT_EQ(result.finished.front().second.terminalReason, rt::FinishReason::kCancelled);
    std::vector<uint16_t> const rows = readRows(window, admitted.promptLength);
    EXPECT_TRUE(std::all_of(rows.begin(), rows.end(), [](uint16_t bits) { return bits == kUnwrittenHalf; }));
    EXPECT_TRUE(session->idle());
}
