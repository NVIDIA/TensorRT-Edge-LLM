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

#include "runtime/streaming.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

using trt_edgellm::rt::AudioChunk;
using trt_edgellm::rt::AudioStreamChannel;
using trt_edgellm::rt::FinishReason;

namespace
{

//! Waits for flag, failing instead of hanging if it never comes.
bool waitFor(std::atomic<bool> const& flag)
{
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!flag.load())
    {
        if (std::chrono::steady_clock::now() > deadline)
        {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

//! Everything queued on @p channel, popped without waiting: each chunk's samples, oldest first.
std::vector<std::string> drain(AudioStreamChannel& channel)
{
    std::vector<std::string> popped;
    while (popped.size() < 64)
    {
        auto chunk = channel.waitPop(std::chrono::milliseconds{0});
        if (!chunk.has_value())
        {
            break;
        }
        popped.push_back(std::move(chunk->pcm16));
    }
    return popped;
}

//! One 64-byte chunk of samples per letter of @p letters, each filled with its letter.
std::vector<std::string> chunks(std::string const& letters)
{
    std::vector<std::string> samples;
    for (char const letter : letters)
    {
        samples.emplace_back(64, letter);
    }
    return samples;
}

} // namespace

// Given a channel no producer has finished
// When a producer finishes it as cancelled, and another later as completed
// Then it reports not finished before, and cancelled after both: the first end is the one the consumer acts on
TEST(AudioStreamChannelTest, AFinishCarriesItsReasonAndTheFirstOneStands)
{
    AudioStreamChannel channel;
    EXPECT_EQ(channel.finishReason(), FinishReason::kNotFinished);

    channel.finish(FinishReason::kCancelled);
    channel.finish(FinishReason::kEndId);

    EXPECT_TRUE(channel.isFinished());
    EXPECT_EQ(channel.finishReason(), FinishReason::kCancelled);
}

// Given a producer that finishes the channel without naming a reason, as every producer did before reasons existed
// When the consumer reads the reason
// Then it reads a completed stream
TEST(AudioStreamChannelTest, AFinishWithoutAReasonIsACompletion)
{
    AudioStreamChannel channel;

    channel.finish();

    EXPECT_EQ(channel.finishReason(), FinishReason::kEndId);
}

// Given a consumer that cancelled before any producer registered a hook
// When a producer registers one
// Then it runs at once: a cancel that landed first is not missed
TEST(AudioStreamChannelTest, AHookSetAfterTheCancelRunsAtOnce)
{
    AudioStreamChannel channel;
    channel.cancel();
    int32_t calls = 0;

    channel.onCancel([&calls]() { ++calls; });

    EXPECT_GE(calls, 1);
}

// Given a hook that was registered and then cleared
// When the consumer cancels
// Then the cleared hook does not run: what it pointed at may already be gone
TEST(AudioStreamChannelTest, AClearedHookDoesNotRun)
{
    AudioStreamChannel channel;
    int32_t calls = 0;
    channel.onCancel([&calls]() { ++calls; });
    channel.onCancel(nullptr);

    channel.cancel();

    EXPECT_EQ(calls, 0);
}

// Given a cancel whose hook is still running
// When a producer clears the hook from another thread
// Then the clear returns only after the running call does, so a producer may destroy what the hook touches as soon as
// the clear returns
TEST(AudioStreamChannelTest, ClearingTheHookWaitsOutARunningCall)
{
    AudioStreamChannel channel;
    std::atomic<bool> inHook{false};
    std::atomic<bool> release{false};
    channel.onCancel([&]() {
        inHook = true;
        while (!release.load())
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });
    std::thread canceller([&channel]() { channel.cancel(); });
    bool const entered = waitFor(inHook);

    std::atomic<bool> cleared{false};
    std::thread clearer([&]() {
        channel.onCancel(nullptr);
        cleared = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    bool const clearedWhileRunning = cleared.load();
    release = true;
    canceller.join();
    clearer.join();

    ASSERT_TRUE(entered);
    EXPECT_FALSE(clearedWhileRunning);
    EXPECT_TRUE(cleared.load());
}

// Given a channel built with a depth of two, whose consumer recycled two buffers sized for a short first window
// When the producer takes one for a longer window and then one for a window in between
// Then the buffer that has to grow for the second request is grown to the longest window so far, so a later window of
//      that length does not grow it again
TEST(AudioStreamChannelTest, ABufferThatGrowsIsSizedForTheLongestWindowSoFar)
{
    AudioStreamChannel channel(2);
    auto first = channel.takeBuffer(4096);
    auto second = channel.takeBuffer(4096);
    channel.recycle(std::move(first));
    channel.recycle(std::move(second));
    auto const longest = channel.takeBuffer(9600);

    auto const between = channel.takeBuffer(5000);

    EXPECT_EQ(longest.size(), 9600U);
    EXPECT_EQ(between.size(), 5000U);
    EXPECT_GE(between.capacity(), 9600U);
}

// Given a channel built with a depth of two whose one popped chunk left its head on the last slot, so that its queue
//       wraps before it has to grow
// When a producer pushes eight chunks into it while no consumer reads
// Then every push returns without waiting for the consumer, and the consumer then pops all eight in the order pushed
TEST(AudioStreamChannelTest, AProducerThatRunsAheadIsNeitherHeldUpNorReordered)
{
    AudioStreamChannel channel(2);
    channel.push(AudioChunk{std::string(64, 'w'), false, -1});
    ASSERT_TRUE(channel.waitPop(std::chrono::milliseconds{0}).has_value());
    std::atomic<bool> pushed{false};
    std::thread producer([&]() {
        for (int32_t frames = 0; frames < 8; ++frames)
        {
            channel.push(AudioChunk{std::string(64, static_cast<char>('a' + frames)), false, frames});
        }
        pushed = true;
    });

    bool const ranAhead = waitFor(pushed);
    auto const popped = drain(channel);
    // A producer that was held up resumes once the queue drains, so the test ends either way.
    producer.join();

    EXPECT_TRUE(ranAhead);
    EXPECT_EQ(popped, chunks("abcdefgh"));
}

// Given a channel whose stream ended cancelled, with a chunk still queued and a cancel hook still registered
// When it is rearmed for the next stream
// Then it is neither finished nor cancelled and holds no chunk, the old hook does not run on the next cancel, and the
//      queued chunk's buffer goes to the next takeBuffer()
TEST(AudioStreamChannelTest, ARearmedChannelStartsAFreshStreamAndKeepsItsBuffers)
{
    AudioStreamChannel channel(2);
    channel.push(AudioChunk{std::string(4096, 'q'), true, 3});
    int32_t calls = 0;
    channel.onCancel([&calls]() { ++calls; });
    channel.cancel();
    channel.finish(FinishReason::kCancelled);

    channel.rearm();

    EXPECT_FALSE(channel.isFinished());
    EXPECT_FALSE(channel.isCancelled());
    EXPECT_EQ(channel.finishReason(), FinishReason::kNotFinished);
    EXPECT_FALSE(channel.waitPop(std::chrono::milliseconds{0}).has_value());
    EXPECT_EQ(channel.takeBuffer(4096), std::string(4096, 'q'));
    channel.cancel();
    EXPECT_EQ(calls, 1);
}

// Given a channel built with a depth of three, whose consumer recycled a 9600-byte buffer the producer had filled
// When the consumer also recycles a 4096-byte buffer, and the producer takes a 4096-byte buffer
// Then the producer gets the 9600-byte buffer's samples: a buffer smaller than the largest chunk so far is not kept
TEST(AudioStreamChannelTest, AChannelDropsABufferSmallerThanItsLargestChunk)
{
    AudioStreamChannel channel(3);
    auto large = channel.takeBuffer(9600);
    std::fill(large.begin(), large.end(), 'b');
    channel.recycle(std::move(large));

    channel.recycle(std::string(4096, 's'));
    auto const taken = channel.takeBuffer(4096);

    EXPECT_EQ(taken, std::string(4096, 'b'));
}

// Given a channel built with a depth of two that keeps one recycled 4096-byte buffer, before the producer took any
// When the consumer recycles the empty buffer of a terminal chunk, and the producer takes a 4096-byte buffer
// Then the producer gets the 4096-byte buffer: an empty one, which takeBuffer() would only replace, is not kept
TEST(AudioStreamChannelTest, AChannelDropsAnEmptyChunksBuffer)
{
    AudioStreamChannel channel(2);
    channel.recycle(std::string(4096, 'a'));

    channel.recycle(std::string());
    auto const taken = channel.takeBuffer(4096);

    EXPECT_EQ(taken, std::string(4096, 'a'));
}

// Given a channel built without a depth, as the Python bindings build it
// When a producer pushes six chunks into it and then finishes it, while no consumer reads
// Then every push returns, and the consumer then pops all six, in the order pushed, and nothing more
TEST(AudioStreamChannelTest, ADefaultChannelQueuesEveryChunkInOrder)
{
    AudioStreamChannel channel;
    std::atomic<bool> pushed{false};
    std::thread producer([&]() {
        for (int32_t frames = 0; frames < 6; ++frames)
        {
            channel.push(AudioChunk{std::string(64, static_cast<char>('a' + frames)), frames == 5, frames});
        }
        channel.finish();
        pushed = true;
    });

    bool const ranAhead = waitFor(pushed);
    auto const popped = drain(channel);
    // A producer that was held up resumes once the queue drains, so the test ends either way.
    producer.join();

    EXPECT_TRUE(ranAhead);
    EXPECT_EQ(popped, chunks("abcdef"));
}

// Given a channel built without a depth, as the Python bindings build it
// When its consumer recycles a buffer, and the producer then takes one
// Then the producer gets a new buffer, zeros where the recycled one held samples: such a channel keeps no buffer
TEST(AudioStreamChannelTest, ADefaultChannelKeepsNoBuffer)
{
    AudioStreamChannel channel;
    channel.recycle(std::string(4096, 'a'));

    auto const taken = channel.takeBuffer(4096);

    EXPECT_EQ(taken, std::string(4096, '\0'));
}

// Given a channel built with a depth of two whose one popped chunk left its head on the last slot
// When the producer pushes two chunks, the second into the first slot, and the consumer pops what is queued
// Then the consumer has popped all three chunks, in the order pushed
TEST(AudioStreamChannelTest, AQueueThatWrapsWithoutGrowingKeepsItsOrder)
{
    AudioStreamChannel channel(2);
    channel.push(AudioChunk{std::string(64, 'a'), false, 0});
    auto popped = drain(channel);

    channel.push(AudioChunk{std::string(64, 'b'), false, 1});
    channel.push(AudioChunk{std::string(64, 'c'), true, 2});
    auto const rest = drain(channel);
    popped.insert(popped.end(), rest.begin(), rest.end());

    EXPECT_EQ(popped, chunks("abc"));
}

// Given a channel built with a depth of two whose queue wrapped, two chunks still queued when its stream ended
// When it is rearmed, and the producer then takes two buffers
// Then the producer gets the two queued chunks' buffers
TEST(AudioStreamChannelTest, ARearmedChannelRecyclesAQueueThatWrapped)
{
    AudioStreamChannel channel(2);
    channel.push(AudioChunk{std::string(64, 'a'), false, 0});
    drain(channel);
    channel.push(AudioChunk{std::string(4096, 'y'), false, 1});
    channel.push(AudioChunk{std::string(4096, 'z'), true, 2});

    channel.rearm();
    std::set<std::string> const taken{channel.takeBuffer(4096), channel.takeBuffer(4096)};

    EXPECT_EQ(taken, (std::set<std::string>{std::string(4096, 'y'), std::string(4096, 'z')}));
}

// Given a channel holding three chunks
// When the consumer cancels the stream
// Then it can still pop all three, in the order pushed, and nothing more
TEST(AudioStreamChannelTest, ChunksQueuedBeforeACancelAreStillPopped)
{
    AudioStreamChannel channel(2);
    for (char const letter : std::string("abc"))
    {
        channel.push(AudioChunk{std::string(64, letter), letter == 'c', 1});
    }

    channel.cancel();

    EXPECT_EQ(drain(channel), chunks("abc"));
}

// Given a consumer blocked waiting up to ten seconds for a chunk on an empty channel
// When the producer pushes one
// Then the consumer returns with it well before its ten seconds are up
TEST(AudioStreamChannelTest, APushWakesAConsumerWaitingForIt)
{
    AudioStreamChannel channel(2);
    std::atomic<bool> waiting{false};
    std::optional<AudioChunk> received;
    std::chrono::steady_clock::duration waited{};
    std::thread consumer([&]() {
        waiting = true;
        auto const start = std::chrono::steady_clock::now();
        received = channel.waitPop(std::chrono::seconds{10});
        waited = std::chrono::steady_clock::now() - start;
    });
    bool const started = waitFor(waiting);
    // Long enough for the consumer to be inside waitPop() when the chunk arrives.
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    channel.push(AudioChunk{std::string(64, 'a'), true, 1});
    consumer.join();

    EXPECT_TRUE(started && received.has_value() && received->numFrames == 1);
    EXPECT_LT(waited, std::chrono::seconds{5});
}

// Given a channel built with a depth of one that already keeps a recycled buffer, and a chunk still queued
// When it is rearmed, and the producer then takes two buffers
// Then the first is the kept buffer and the second a new one: rearming keeps no more buffers than the depth
TEST(AudioStreamChannelTest, ARearmKeepsNoMoreBuffersThanItsDepth)
{
    AudioStreamChannel channel(1);
    channel.recycle(std::string(4096, 'a'));
    channel.push(AudioChunk{std::string(4096, 'q'), true, 1});

    channel.rearm();
    auto const first = channel.takeBuffer(4096);
    auto const second = channel.takeBuffer(4096);

    EXPECT_EQ(first, std::string(4096, 'a'));
    EXPECT_EQ(second, std::string(4096, '\0'));
}
