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

#include "runtime/multiStage/chunkStream.h"
#include "runtime/multiStage/laneSignal.h"

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace trt_edgellm::rt::multiStage;

namespace
{

constexpr int64_t kCapacity = 64;

} // namespace

// Given a producer that publishes a prefix and then closes with more elements,
// When a reader on another thread samples the stream throughout,
// Then every sample that reports an end also reports the final count -- a stale count there would
// make the consumer finish early and drop the tail without an error.
TEST(ChunkStreamTest, AReaderThatSeesTheEndSeesTheFinalCount)
{
    // The reader spins on the very stream the producer is closing, so a close that exposes its end
    // before its count is caught in the act rather than only by luck.
    constexpr int32_t kStreams = 200000;
    constexpr int64_t kPrefix = 1;
    constexpr int64_t kFinal = 2;
    std::array<int32_t, kCapacity> storage{};
    std::vector<ChunkStream> streams(kStreams);
    for (auto& stream : streams)
    {
        stream.bind(storage.data(), kCapacity, nullptr);
    }
    std::thread producer([&]() {
        for (auto& stream : streams)
        {
            stream.publish(kPrefix);
            stream.close(StreamEnd::kCompleted, kFinal);
        }
    });
    int32_t staleEnds = 0;
    for (auto const& stream : streams)
    {
        ChunkStream::View seen;
        do
        {
            seen = stream.view();
        } while (seen.end == StreamEnd::kOpen);
        staleEnds += seen.count == kFinal ? 0 : 1;
    }
    producer.join();
    EXPECT_EQ(staleEnds, 0);
}

// Given a reader parked on its lane until two elements are published,
// When the producer publishes them from another thread,
// Then the reader wakes long before its timeout instead of sleeping through the publish.
TEST(ChunkStreamTest, APublishWakesAReaderParkedOnItsLane)
{
    std::array<int32_t, kCapacity> storage{};
    LaneSignal lane;
    ChunkStream stream;
    stream.bind(storage.data(), kCapacity, &lane);

    auto const start = std::chrono::steady_clock::now();
    std::thread producer([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        storage[0] = 11;
        storage[1] = 12;
        stream.publish(2);
    });
    bool const woke = lane.waitFor([&]() { return stream.view().count >= 2; }, std::chrono::seconds(5));
    auto const waited = std::chrono::steady_clock::now() - start;
    producer.join();

    EXPECT_TRUE(woke);
    EXPECT_LT(waited, std::chrono::seconds(2));
    auto const* data = static_cast<int32_t const*>(stream.view().data);
    EXPECT_EQ(data[0], 11);
    EXPECT_EQ(data[1], 12);
}

// Given a stream the producer closed as completed with its final count,
// When a coordinator closes it again as failed,
// Then the stream stays completed with the producer's count: the first end is the one readers act on.
TEST(ChunkStreamTest, TheFirstEndStands)
{
    std::array<int32_t, kCapacity> storage{};
    ChunkStream stream;
    stream.bind(storage.data(), kCapacity, nullptr);
    stream.publish(2);
    stream.close(StreamEnd::kCompleted, 4);

    stream.close(StreamEnd::kFailed);

    auto const view = stream.view();
    EXPECT_EQ(view.end, StreamEnd::kCompleted);
    EXPECT_EQ(view.count, 4);
}

// Given a producer that published three elements and then died,
// When the coordinator closes its stream without naming a count,
// Then the reader still sees those three elements, and the failure.
TEST(ChunkStreamTest, ClosingWithoutACountKeepsWhatWasPublished)
{
    std::array<int32_t, kCapacity> storage{};
    ChunkStream stream;
    stream.bind(storage.data(), kCapacity, nullptr);
    stream.publish(3);

    stream.close(StreamEnd::kFailed);

    auto const view = stream.view();
    EXPECT_EQ(view.end, StreamEnd::kFailed);
    EXPECT_EQ(view.count, 3);
}

// Given a stream bound to four elements with two published,
// When the producer publishes five, or one,
// Then both are refused: the first would let a reader run off the producer's storage, the second
// would take back elements a reader may already hold.
TEST(ChunkStreamTest, ACountPastCapacityOrBackwardsIsRefused)
{
    std::array<int32_t, 4> storage{};
    ChunkStream stream;
    stream.bind(storage.data(), 4, nullptr);
    stream.publish(2);

    EXPECT_THROW(stream.publish(5), std::runtime_error);
    EXPECT_THROW(stream.publish(1), std::runtime_error);
    EXPECT_EQ(stream.view().count, 2);
}

// Given a stream that has ended,
// When the producer publishes more,
// Then it throws rather than reopening a stream its reader has already finished with.
TEST(ChunkStreamTest, PublishingAfterTheEndIsRefused)
{
    std::array<int32_t, kCapacity> storage{};
    ChunkStream stream;
    stream.bind(storage.data(), kCapacity, nullptr);
    stream.close(StreamEnd::kCompleted, 2);

    EXPECT_THROW(stream.publish(3), std::runtime_error);
    EXPECT_EQ(stream.view().end, StreamEnd::kCompleted);
}

// Given a stream that ended with data in it,
// When it is rearmed between requests,
// Then it reads as empty and open, so the next request starts from nothing.
TEST(ChunkStreamTest, RearmReopensTheStreamForTheNextRequest)
{
    std::array<int32_t, kCapacity> storage{};
    ChunkStream stream;
    stream.bind(storage.data(), kCapacity, nullptr);
    stream.publish(3);
    stream.close(StreamEnd::kCancelled);

    stream.rearm();

    auto const view = stream.view();
    EXPECT_EQ(view.end, StreamEnd::kOpen);
    EXPECT_EQ(view.count, 0);
    stream.publish(1);
    EXPECT_EQ(stream.view().count, 1);
}
