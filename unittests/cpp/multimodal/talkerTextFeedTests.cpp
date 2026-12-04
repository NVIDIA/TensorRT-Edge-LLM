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

#include "multimodal/qwen3_omni/talkerTextFeed.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

using trt_edgellm::rt::qwen3_omni::TalkerTextFeed;

namespace
{

constexpr int32_t kImStart = 900;
constexpr int32_t kImEnd = 901;
constexpr int32_t kUser = 910;
constexpr int32_t kAssistant = 911;
constexpr int32_t kNewline = 920;

//! <|im_start|>user ... <|im_end|> \n <|im_start|>assistant \n: what the template hands the backbone.
std::vector<int32_t> templatedPrompt()
{
    return {kImStart, kUser, kNewline, 5, 6, 7, kImEnd, kNewline, kImStart, kAssistant, kNewline};
}

TalkerTextFeed segmentsFeed(int32_t trailingCapacity)
{
    TalkerTextFeed::Config config;
    config.layout = TalkerTextFeed::Layout::kSegments;
    config.imStartId = kImStart;
    config.assistantRoleId = kAssistant;
    config.imEndId = kImEnd;
    config.trailingCapacity = trailingCapacity;
    return TalkerTextFeed(config);
}

TalkerTextFeed chunkedFeed()
{
    TalkerTextFeed::Config config;
    config.layout = TalkerTextFeed::Layout::kChunked;
    config.imStartId = kImStart;
    config.assistantRoleId = kAssistant;
    config.imEndId = kImEnd;
    config.chunkTokens = 4;
    return TalkerTextFeed(config);
}

} // namespace

// Given a templated prompt that ends in the assistant header,
// When no reply token has arrived yet, and then the first one does,
// Then the segments prefill waits, and may run once the first reply token is there -- it is the
// only reply token the prefill reads, so waiting longer only delays the first frame.
TEST(TalkerTextFeedTest, SegmentsPrefillRunsOnTheFirstReplyToken)
{
    auto feed = segmentsFeed(64);
    auto const prompt = templatedPrompt();
    ASSERT_TRUE(feed.start(prompt.data(), static_cast<int64_t>(prompt.size())));
    std::vector<int32_t> const reply = {40, 41, 42};

    feed.observe(reply.data(), 0, false);
    EXPECT_FALSE(feed.prefillReady());

    feed.observe(reply.data(), 1, false);
    EXPECT_TRUE(feed.prefillReady());
}

// Given a reply still streaming,
// When the talker asks whether decode step f may run,
// Then it may only once reply token f+1 has arrived -- that token is step f's trailing row, and
// running without it would silently substitute tts_pad.
TEST(TalkerTextFeedTest, SegmentsDecodeStepWaitsForItsTrailingToken)
{
    auto feed = segmentsFeed(64);
    auto const prompt = templatedPrompt();
    ASSERT_TRUE(feed.start(prompt.data(), static_cast<int64_t>(prompt.size())));
    std::vector<int32_t> const reply = {40, 41, 42, 43, 44};

    feed.observe(reply.data(), 3, false);
    EXPECT_TRUE(feed.decodeReady(0));
    EXPECT_TRUE(feed.decodeReady(1));
    EXPECT_FALSE(feed.decodeReady(2));
    EXPECT_FALSE(feed.trailingCount().has_value());

    feed.observe(reply.data(), 4, false);
    EXPECT_TRUE(feed.decodeReady(2));
    EXPECT_FALSE(feed.decodeReady(3));
}

// Given a reply that ended after three tokens, the last being <|im_end|>,
// When the talker asks about any later step,
// Then every step may run and the trailing count is two: the reply tokens after the one the
// prefill took, im_end included, exactly as the non-streaming path counts them.
TEST(TalkerTextFeedTest, SegmentsFinalReplySettlesTheTrailingCount)
{
    auto feed = segmentsFeed(64);
    auto const prompt = templatedPrompt();
    ASSERT_TRUE(feed.start(prompt.data(), static_cast<int64_t>(prompt.size())));
    std::vector<int32_t> const reply = {40, 41, kImEnd};

    feed.observe(reply.data(), 3, true);

    EXPECT_TRUE(feed.decodeReady(2));
    EXPECT_TRUE(feed.decodeReady(50));
    ASSERT_TRUE(feed.trailingCount().has_value());
    EXPECT_EQ(feed.trailingCount().value(), 2);
}

// Given a trailing buffer that holds four rows,
// When ten reply tokens have arrived and the reply is still streaming,
// Then every step may run and the trailing count is four: the non-streaming path truncates at the
// buffer too, so waiting for the end would only stall frames whose rows are already known.
TEST(TalkerTextFeedTest, SegmentsTrailingCapacitySettlesWithoutTheEnd)
{
    auto feed = segmentsFeed(4);
    auto const prompt = templatedPrompt();
    ASSERT_TRUE(feed.start(prompt.data(), static_cast<int64_t>(prompt.size())));
    std::vector<int32_t> const reply = {40, 41, 42, 43, 44, 45, 46, 47, 48, 49};

    feed.observe(reply.data(), 10, false);

    EXPECT_TRUE(feed.decodeReady(4));
    EXPECT_TRUE(feed.decodeReady(9));
    ASSERT_TRUE(feed.trailingCount().has_value());
    EXPECT_EQ(feed.trailingCount().value(), 4);
}

// Given a reply that ended before its first token,
// When the talker checks the prefill,
// Then the feed reports an empty reply, so the talker ends the audio cleanly instead of building a
// prefill from a row that was never written.
TEST(TalkerTextFeedTest, SegmentsReplyThatEndsEmptyIsReported)
{
    auto feed = segmentsFeed(64);
    auto const prompt = templatedPrompt();
    ASSERT_TRUE(feed.start(prompt.data(), static_cast<int64_t>(prompt.size())));
    std::vector<int32_t> const reply;

    feed.observe(reply.data(), 0, true);

    EXPECT_TRUE(feed.emptyReply());
}

// Given a prompt without an assistant header,
// When the feed starts,
// Then it refuses: there is no assistant turn for the reply to extend, and guessing one would
// speak the wrong rows.
TEST(TalkerTextFeedTest, APromptWithoutAnAssistantTurnIsRefused)
{
    auto feed = segmentsFeed(64);
    std::vector<int32_t> const prompt = {kImStart, kUser, kNewline, 5, 6, kImEnd, kNewline};

    EXPECT_FALSE(feed.start(prompt.data(), static_cast<int64_t>(prompt.size())));
}

// Given a prompt whose last assistant header is followed by more template tokens
// When the segments feed starts on it
// Then it refuses: trailing rows are counted from the end of the prompt, so they would land on
// template tokens instead of on the reply
TEST(TalkerTextFeedTest, ASegmentsPromptMustEndInItsAssistantHeader)
{
    auto feed = segmentsFeed(64);
    auto prompt = templatedPrompt();
    prompt.push_back(kNewline);

    EXPECT_FALSE(feed.start(prompt.data(), static_cast<int64_t>(prompt.size())));
}

// Given a trailing buffer that holds four rows
// When no reply token has arrived, then three, then ten
// Then no trailing row is available, then two, then four: the first reply token belongs to the
// prefill, and rows past the buffer are never built
TEST(TalkerTextFeedTest, SegmentsTrailingRowsFollowTheReplyUpToTheBuffer)
{
    auto feed = segmentsFeed(4);
    auto const prompt = templatedPrompt();
    ASSERT_TRUE(feed.start(prompt.data(), static_cast<int64_t>(prompt.size())));
    std::vector<int32_t> const reply = {40, 41, 42, 43, 44, 45, 46, 47, 48, 49};

    feed.observe(reply.data(), 0, false);
    EXPECT_EQ(feed.trailingRowsAvailable(), 0);

    feed.observe(reply.data(), 3, false);
    EXPECT_EQ(feed.trailingRowsAvailable(), 2);

    feed.observe(reply.data(), 10, false);
    EXPECT_EQ(feed.trailingRowsAvailable(), 4);
}

// Given a reply that generates an <|im_start|> before it ends,
// When the feed observes it,
// Then it reports divergence: the non-streaming path would open a new segment there, which a
// streamed talker cannot follow.
TEST(TalkerTextFeedTest, AGeneratedImStartIsReportedAsDivergence)
{
    auto feed = segmentsFeed(64);
    auto const prompt = templatedPrompt();
    ASSERT_TRUE(feed.start(prompt.data(), static_cast<int64_t>(prompt.size())));
    std::vector<int32_t> const reply = {40, 41, kImStart, kAssistant};

    feed.observe(reply.data(), 2, false);
    EXPECT_FALSE(feed.diverged());

    feed.observe(reply.data(), 4, false);
    EXPECT_TRUE(feed.diverged());
}

// Given a reply observed once,
// When a later observation is shorter,
// Then it is refused: a published token is never taken back.
TEST(TalkerTextFeedTest, AShorterObservationIsRefused)
{
    auto feed = segmentsFeed(64);
    auto const prompt = templatedPrompt();
    ASSERT_TRUE(feed.start(prompt.data(), static_cast<int64_t>(prompt.size())));
    std::vector<int32_t> const reply = {40, 41, 42};
    feed.observe(reply.data(), 3, false);

    EXPECT_THROW(feed.observe(reply.data(), 2, false), std::runtime_error);
}

// Given a chunked reply still streaming,
// When three reply tokens have arrived, and then a fourth,
// Then the prefill waits at three and may run at four: the first chunk is four rows and an
// unfinished reply never fills it with tts_eos.
TEST(TalkerTextFeedTest, ChunkedPrefillWaitsForAFullChunk)
{
    auto feed = chunkedFeed();
    auto const prompt = templatedPrompt();
    ASSERT_TRUE(feed.start(prompt.data(), static_cast<int64_t>(prompt.size())));
    std::vector<int32_t> const reply = {40, 41, 42, 43, 44};

    feed.observe(reply.data(), 3, false);
    EXPECT_FALSE(feed.prefillReady());

    feed.observe(reply.data(), 4, false);
    EXPECT_TRUE(feed.prefillReady());
    EXPECT_FALSE(feed.textSettled());
}

// Given a chunked reply that ends with <|im_end|> after two tokens while the stream is still open,
// When the talker checks the prefill,
// Then it may run with a settled two-token text: im_end ends the text the talker reads, so the
// first chunk is two tokens and tts_eos.
TEST(TalkerTextFeedTest, ChunkedImEndSettlesTheText)
{
    auto feed = chunkedFeed();
    auto const prompt = templatedPrompt();
    ASSERT_TRUE(feed.start(prompt.data(), static_cast<int64_t>(prompt.size())));
    std::vector<int32_t> const reply = {40, 41, kImEnd};

    feed.observe(reply.data(), 3, false);

    EXPECT_TRUE(feed.prefillReady());
    EXPECT_TRUE(feed.textSettled());
    EXPECT_EQ(feed.textTokens(), 2);
}

// Given a chunked reply still streaming,
// When the talker asks whether the first re-prefill may run,
// Then it waits until eight reply tokens have arrived: that call reads tokens four to seven, and a
// short chunk would make it append tts_eos in the middle of the reply.
TEST(TalkerTextFeedTest, ChunkedReprefillWaitsForItsChunk)
{
    auto feed = chunkedFeed();
    auto const prompt = templatedPrompt();
    ASSERT_TRUE(feed.start(prompt.data(), static_cast<int64_t>(prompt.size())));
    std::vector<int32_t> const reply = {40, 41, 42, 43, 44, 45, 46, 47};

    feed.observe(reply.data(), 7, false);
    EXPECT_FALSE(feed.reprefillReady(1));

    feed.observe(reply.data(), 8, false);
    EXPECT_TRUE(feed.reprefillReady(1));
    EXPECT_FALSE(feed.reprefillReady(2));
}

// Given a chunked reply that hit the length limit without an <|im_end|>,
// When the backbone marks it final,
// Then the text is settled at every published token, the way the non-streaming path reads a reply
// that never closed its turn.
TEST(TalkerTextFeedTest, ChunkedLengthStopSettlesAtThePublishedCount)
{
    auto feed = chunkedFeed();
    auto const prompt = templatedPrompt();
    ASSERT_TRUE(feed.start(prompt.data(), static_cast<int64_t>(prompt.size())));
    std::vector<int32_t> const reply = {40, 41, 42, 43, 44, 45};

    feed.observe(reply.data(), 6, true);

    EXPECT_TRUE(feed.textSettled());
    EXPECT_EQ(feed.textTokens(), 6);
    EXPECT_TRUE(feed.reprefillReady(5));
}
