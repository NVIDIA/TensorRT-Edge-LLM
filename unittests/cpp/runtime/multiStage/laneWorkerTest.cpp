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

#include "runtime/multiStage/laneWorker.h"

#include "profiling/timer.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>

using namespace trt_edgellm;
using namespace trt_edgellm::rt::multiStage;

namespace
{

constexpr int32_t kDevice = 0;
constexpr std::chrono::milliseconds kGrace{30};

//! A lane binds its device before its first job, which can take far longer than the job itself on
//! the first context of the process, so tests wait for the state they need instead of sleeping.
bool waitUntilParked(LaneWorker const& lane)
{
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!lane.parked())
    {
        if (std::chrono::steady_clock::now() > deadline)
        {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

//! Samples @p watch the way the coordinator does between its waits, for at most @p limit. True at
//! the first sample that reports a stall.
bool stallSeenWithin(StallWatch& watch, std::chrono::milliseconds limit)
{
    auto const end = std::chrono::steady_clock::now() + limit;
    while (std::chrono::steady_clock::now() < end)
    {
        if (watch.sample(kGrace, std::chrono::steady_clock::now()))
        {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
}

} // namespace

// Given a lane,
// When a job is launched on it,
// Then the job runs on the lane's own thread, not the caller's -- a stage that blocks on its stream
// must not block the thread that drives the other lanes.
TEST(LaneWorkerTest, AJobRunsOnTheLanesOwnThread)
{
    LaneWorker lane(kDevice);
    std::thread::id ran;
    lane.launch([&ran]() { ran = std::this_thread::get_id(); }, false);
    lane.join();

    EXPECT_NE(ran, std::thread::id{});
    EXPECT_NE(ran, std::this_thread::get_id());
}

// Given a job that throws on the lane thread,
// When the caller joins the lane,
// Then the exception reaches the caller instead of terminating the process from a worker thread.
TEST(LaneWorkerTest, AThrowingJobSurfacesAtJoin)
{
    LaneWorker lane(kDevice);
    lane.launch([]() { throw std::runtime_error("stage failed"); }, false);

    EXPECT_THROW(lane.join(), std::runtime_error);
    EXPECT_FALSE(lane.busy());
}

// Given a lane that parks, is woken with something to do, and parks again, over and over,
// When the coordinator checks for a stall while that goes on,
// Then it reports none: a lane found parked at both looks but moving in between is alive.
TEST(LaneWorkerTest, ALaneThatKeepsWakingIsNotAStall)
{
    LaneWorker lane(kDevice);
    std::atomic<int32_t> posted{0};
    std::atomic<bool> release{false};
    lane.launch(
        [&]() {
            int32_t seen = 0;
            while (!release.load())
            {
                lane.park([&]() { return release.load() || posted.load() != seen; }, std::chrono::seconds(10));
                seen = posted.load();
            }
        },
        false);
    ASSERT_TRUE(waitUntilParked(lane));
    std::atomic<bool> feeding{true};
    std::thread feeder([&]() {
        while (feeding.load())
        {
            ++posted;
            lane.signal().notify();
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(10));

    StallWatch watch({&lane});
    EXPECT_FALSE(stallSeenWithin(watch, 3 * kGrace));

    feeding = false;
    feeder.join();
    release = true;
    lane.signal().notify();
    lane.join();
}

// Given one lane parked while another is busy in a long step,
// When the coordinator checks for a stall,
// Then it reports none: the busy lane may still publish what the parked one waits for.
TEST(LaneWorkerTest, AParkedLaneBesideARunningOneIsNotAStall)
{
    LaneWorker consumer(kDevice);
    LaneWorker producer(kDevice);
    std::atomic<bool> release{false};
    consumer.launch(
        [&]() {
            while (!release.load())
            {
                consumer.park([&release]() { return release.load(); }, std::chrono::milliseconds(5));
            }
        },
        false);
    producer.launch(
        [&]() {
            while (!release.load())
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        },
        false);
    ASSERT_TRUE(waitUntilParked(consumer));

    StallWatch watch({&consumer, &producer});
    EXPECT_FALSE(stallSeenWithin(watch, 3 * kGrace));

    release = true;
    consumer.signal().notify();
    consumer.join();
    producer.join();
}

// Given a lane parked on a condition nobody will satisfy,
// When the coordinator samples the watch with a long grace period,
// Then the sample returns at once, so lanes that finish meanwhile return run() without waiting out the grace.
TEST(LaneWorkerTest, CheckingForAStallNeverWaits)
{
    LaneWorker lane(kDevice);
    std::atomic<bool> release{false};
    lane.launch([&]() { lane.park([&release]() { return release.load(); }, std::chrono::seconds(10)); }, false);
    ASSERT_TRUE(waitUntilParked(lane));

    StallWatch watch({&lane});
    auto const before = std::chrono::steady_clock::now();
    bool const stalled = watch.sample(std::chrono::seconds(5), before);
    auto const took = std::chrono::steady_clock::now() - before;

    EXPECT_FALSE(stalled);
    EXPECT_LT(took, std::chrono::milliseconds(100));

    release = true;
    lane.signal().notify();
    lane.join();
}

// Given a lane parked on a condition nobody will satisfy,
// When the watch is sampled at times across its grace period,
// Then it reports a stall at the first sample a whole grace period after the first one, not before.
TEST(LaneWorkerTest, AStallIsReportedOnceTheWholeGraceHasPassed)
{
    LaneWorker lane(kDevice);
    std::atomic<bool> release{false};
    lane.launch([&]() { lane.park([&release]() { return release.load(); }, std::chrono::seconds(10)); }, false);
    ASSERT_TRUE(waitUntilParked(lane));

    StallWatch watch({&lane});
    auto const start = std::chrono::steady_clock::now();
    EXPECT_FALSE(watch.sample(kGrace, start));
    EXPECT_FALSE(watch.sample(kGrace, start + kGrace - std::chrono::milliseconds(1)));
    EXPECT_TRUE(watch.sample(kGrace, start + kGrace));

    release = true;
    lane.signal().notify();
    lane.join();
}
