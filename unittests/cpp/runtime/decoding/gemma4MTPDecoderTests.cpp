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

// Gemma4 MTP speculative decoding assembled around two substitute engines.

#include "penaltyReference.h"
#include "specSessionSupport.h"
#include "substituteEngine.h"

using namespace trt_edgellm;
using namespace substitute_engine;

namespace
{
// --------------------------------------------------------------------------
// Gemma4 MTP speculative decoding.
//
// The assistant shares the target's KV cache instead of owning one, which is
// why createDeploymentConfig checks far more here than for the other decoders:
// the two engines' paged-KV geometry has to be identical, since the assistant's
// profiles fix the pool shape and the runtime binds the target's pool to them.
// --------------------------------------------------------------------------

Json makeGemma4MtpBaseConfig()
{
    Json config = makeSpecBaseConfig("gemma4_mtp", kVerifySize);
    config["model"] = "gemma4_text";
    return config;
}

Json makeGemma4MtpDraftConfig(Json const& baseConfig)
{
    Json config = makeSpecDraftConfig("gemma4_mtp", kVerifySize);
    config["model"] = "gemma4_assistant";

    // The assistant reads the base hidden state unchanged and decodes the base vocabulary.
    config["base_model_hidden_size"] = baseConfig["hidden_size"];
    config["vocab_size"] = baseConfig["vocab_size"];
    // Not tuning knobs: createDeploymentConfig rejects an assistant that does not declare all four.
    config["shares_target_kv"] = true;
    config["has_own_kv_cache"] = false;
    config["returns_feedback_hidden"] = true;
    config["constant_draft_positions"] = true;
    // One entry per assistant attention layer, naming the target layer whose KV it reads.
    config["kv_sharing_map"] = Json::array({Json::object({{"assistant_layer", 0}, {"target_attention_layer", 0}})});
    return config;
}

class Gemma4MtpAssemblyTest : public SpecSessionAssemblyTest
{
protected:
    std::filesystem::path stageModelDir() override
    {
        auto const base = makeGemma4MtpBaseConfig();
        return writeSpecModelDir("gemma4MtpAssemblyTests", base, makeGemma4MtpDraftConfig(base));
    }

    rt::SpecDecodeDraftingConfig drafting() const override
    {
        return makeMtpDrafting();
    }
};

// Given an assistant declaring that it shares the target's KV cache and owns none
// When the pair is assembled
// Then the deployment carries that sharing forward instead of allocating the assistant a pool
TEST_F(Gemma4MtpAssemblyTest, AssemblesAnAssistantThatSharesTheTargetKvCache)
{
    auto artifacts = makeArtifacts();

    // The property the whole deployment is built around, and the reason its config validation is the strictest of
    // the speculative modes.
    ASSERT_TRUE(artifacts.deployment.draft.has_value());
    EXPECT_TRUE(artifacts.deployment.draft->sharesTargetKV);
    EXPECT_FALSE(artifacts.deployment.draft->hasOwnKVCache);

    auto runtime = makeRuntime(std::move(artifacts));

    ASSERT_FALSE(std::filesystem::exists(mModelDir / "spec_base.engine"));
    EXPECT_TRUE(runtime.hasDraftModel());
    EXPECT_STREQ(runtime.getSpeculativeDecodingStrategyName(), "gemma4_mtp");
}

// Given an assistant whose KV pool geometry disagrees with the target it shares
// When the pair is assembled
// Then assembly refuses it, naming the mismatch
TEST_F(Gemma4MtpAssemblyTest, RejectsAnAssistantWhoseKvPoolGeometryDiffersFromTheTarget)
{
    // The assistant's engine profiles fix the pool page count and page-table width, and the runtime binds the
    // target's pool to those bindings. There is no min() escape hatch as there is for batch size, so a mismatch
    // cannot be reconciled at run time -- it has to be refused here rather than deep inside a TensorRT shape check.
    auto const base = makeGemma4MtpBaseConfig();
    Json draft = makeGemma4MtpDraftConfig(base);
    // Kept internally consistent -- capacity and pool pages moved together -- so this reaches the cross-engine
    // check rather than tripping the per-engine sizing rule first.
    int64_t const draftCapacity = 2 * base["builder_config"]["max_kv_cache_capacity"].get<int64_t>();
    draft["builder_config"]["max_kv_cache_capacity"] = draftCapacity;
    draft["builder_config"]["max_kv_pool_pages"] = rt::computeMinimumKvPoolPages(kMaxBatchSize, draftCapacity);
    std::ofstream(mModelDir / "draft_config.json") << draft.dump(2);

    std::string message;
    try
    {
        auto artifacts = makeArtifacts();
        FAIL() << "a mismatched assistant KV pool was accepted";
    }
    catch (std::exception const& e)
    {
        message = e.what();
    }
    EXPECT_THAT(message, ::testing::HasSubstr("shared-KV pool geometry mismatch"));
}

// Given a draft that proposes a distinct, unique-max token at each position and a base verify pass whose argmax
// at row j matches draft position j (kernel::sequentialAccept's batchArgmax[tokenIdx-1] == batchDraft[tokenIdx]
// check), plus one extra "free" resampled token past the chain
// When one round runs
// Then the whole chain is accepted in a single round, the same kind of exact call sequence MtpAssemblyTest above
// asserts for the linear-chain decoders
//
// Distinct tokens rather than the shared fixture's all-zero tie-break default on purpose: Gemma4MTP's assistant
// has no KV cache of its own and no draft-side top-1 kernel shared with the base's verify argmax the way EAGLE's
// does, so under an all-zero tie the two engines' top-1 kernels can disagree on which index wins the tie (draft's
// own selection ties to the highest vocab index, sequentialAccept's argmax ties to the lowest) -- and
// sequentialAccept then only ever accepts the unconditional root token per round. Giving each position a real,
// non-tied peak sidesteps that tie-break-kernel mismatch entirely.
TEST_F(Gemma4MtpAssemblyTest, AcceptsTheWholeChainInOneRoundWhenEachPositionGenuinelyMatches)
{
    using ::testing::_;
    using ::testing::AllOf;
    using ::testing::ElementsAre;
    using ::testing::Field;
    using ::testing::InSequence;

    auto baseEngine = makeEngine();
    auto draftEngine = makeEngine();
    auto& base = *baseEngine;
    auto& draft = *draftEngine;
    auto runtime = makeRuntime(makeArtifacts(std::move(baseEngine), std::move(draftEngine)));

    // Draft proposes {kDraft0, kDraft1, kDraft2}, one token per forward. Base verification's four rows are set so
    // row j's argmax equals draft token j, plus a fourth "free" token past the chain (verifyTokenCount =
    // kDraftingStep + 1 rows total), so the whole chain accepts in this one round.
    constexpr int32_t kDraft0{2};
    constexpr int32_t kDraft1{3};
    constexpr int32_t kDraft2{5};
    constexpr int32_t kFreeToken{7};
    constexpr int32_t kPrefillToken{11};

    {
        InSequence forwards;
        // Base model prefill (prompt "a"). Its own sampled seed token is never compared against anything in
        // sequentialAccept (position 0 of the *next* round is accepted unconditionally), but it is named anyway:
        // it is the first element of the expected output below, and leaving it to whatever an unconfigured row
        // decodes to would put a value nobody chose into an assertion about the accepted chain.
        EXPECT_CALL(base, prepare(kPrefillProfile, _, _, _));
        EXPECT_CALL(base, execute(_)).WillOnce(emit({kPrefillToken}));
        // Gemma4 MTP's assistant has no KV cache of its own (zero-copy aliased to base), so there is no separate
        // drafter-prefill step: every draft forward is decode-profile.
        EXPECT_CALL(draft, prepare(kDecodeProfile, _, _, _));
        EXPECT_CALL(draft, execute(_)).WillOnce(emit({kDraft0}));
        EXPECT_CALL(draft, prepare(kDecodeProfile, _, _, _));
        EXPECT_CALL(draft, execute(_)).WillOnce(emit({kDraft1}));
        EXPECT_CALL(draft, prepare(kDecodeProfile, _, _, _));
        EXPECT_CALL(draft, execute(_)).WillOnce(emit({kDraft2}));
        // Base model verify: row j predicts the token that follows draft token j, so row j's argmax must equal
        // draft[j] for sequentialAccept to keep walking the chain instead of stopping at row j.
        EXPECT_CALL(base,
            prepare(kDecodeProfile,
                AllOf(
                    Field(&rt::InferenceDims::seqLen, kVerifySize), Field(&rt::InferenceDims::selectLen, kVerifySize)),
                _, _));
        EXPECT_CALL(base, execute(_)).WillOnce(emit({kDraft0, kDraft1, kDraft2, kFreeToken}));
    }

    // maxGenerateLength is budget for the *whole* response, and that budget's first token is spent by the
    // prefill's own sampled token --
    // acceptAndCommit() clamps the accepted chain to whatever's left of the budget. kVerifySize + 1 leaves
    // exactly kVerifySize (= kDraftingStep + 1) slots for the accept round, so all four designed chain tokens --
    // kDraft0/1/2 plus the free resample -- survive the clamp instead of the last one being silently dropped.
    auto const request = makeGreedyRequest("a", kVerifySize + 1);
    rt::LLMGenerationResponse response;
    ASSERT_TRUE(runtime.handleRequest(request, response, mStream));

    expectResponseCoversEverySlot(response, 1);
    ASSERT_EQ(response.outputIds.size(), 1U);
    // Element 0 is the prefill's own sampled token; the rest is the whole accepted chain from this one round --
    // the 3 draft proposals plus the base's own free resample.
    EXPECT_THAT(response.outputIds[0], ElementsAre(kPrefillToken, kDraft0, kDraft1, kDraft2, kFreeToken));
    EXPECT_EQ(response.finishReasons[0], rt::FinishReason::kLength);
}

// Given a base that peaks at one token on every row, a request with presence 2 and frequency 2, and an assistant
//       proposing exactly the continuation those penalties give, so every draft repeats none of the tokens before it
// When one round runs
// Then the whole chain is accepted in that round -- each verify row counted the drafts on its path, not only the
//      committed output -- and the output is the host's penalized greedy decode
TEST_F(Gemma4MtpAssemblyTest, PenalizesEachVerifyRowAlongItsDraftPath)
{
    PenaltyParams const params{2.0F, 2.0F, 1.0F};
    auto const expected = penalizedGreedy(
        promptTokenIds("a"), kVerifySize + 1, params, [](int32_t, int32_t) { return fakeLogitRow(kAgreedToken); });
    auto baseEngine = makeEngine();
    auto draftEngine = makeEngine();
    ON_CALL(*baseEngine, execute(::testing::_)).WillByDefault(emit(agreedLogitsRows(kAgreedToken)));
    auto draftForwards = std::make_shared<int32_t>(0);
    ON_CALL(*draftEngine, execute(::testing::_)).WillByDefault([this, draftForwards, expected](cudaStream_t stream) {
        int32_t const token = expected[static_cast<size_t>(1 + (*draftForwards)++ % kDraftingStep)];
        writeLogits(*mLogits, kVocabSize, agreedLogitsRows(token), stream, mLogitsScale);
        return true;
    });
    auto runtime = makeRuntime(makeArtifacts(std::move(baseEngine), std::move(draftEngine)));

    auto request = makeGreedyRequest("a", kVerifySize + 1);
    request.requests[0].presencePenalty = params.presence;
    request.requests[0].frequencyPenalty = params.frequency;
    rt::LLMGenerationResponse response;
    ASSERT_TRUE(runtime.handleRequest(request, response, mStream));
    ASSERT_EQ(response.outputIds.size(), 1U);
    EXPECT_EQ(response.outputIds[0], expected);
    ASSERT_EQ(response.specVerifyCounts.size(), 1U);
    EXPECT_EQ(response.specVerifyCounts[0], 1) << "the penalized chain must be accepted in one round";
}

} // namespace

// Given a Gemma4 MTP deployment and two prompts
// When the second is seated into a running session while the first is mid-generation, or retired unseated
// Then each decodes exactly as it does alone: the seated draft state moved no token and no round
TEST_F(Gemma4MtpAssemblyTest, Seating)
{
    expectSeating();
}

// Given a Gemma4 MTP session with an unpenalized resident
// When a penalized sequence is seated beside it
// Then each decodes as it does alone (see expectPenalizedJoinerMatchesSolo)
TEST_F(Gemma4MtpAssemblyTest, PenalizedJoinerSeating)
{
    expectPenalizedJoinerMatchesSolo();
}
