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

// MultiStageRuntime over host-only stages: a producer that writes one token per step and a consumer
// that reads them, placed on one lane or on two.

#include "platformCompat.h"
#include "profiling/timer.h"
#include "runtime/multiStage/multiStageRuntime.h"
#include "runtime/multiStage/stageRegistry.h"
#include "runtime/state/sharedResources.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <thread>
#include <vector>

using namespace trt_edgellm::rt;
using namespace trt_edgellm::rt::multiStage;
using nlohmann::json;

namespace
{

constexpr char const* kProducerRunner = "unittest.lanes.producer";
constexpr char const* kConsumerRunner = "unittest.lanes.consumer";
//! What each fake times its steps as.
constexpr char const* kProduceStage = "unittest.lanes.produce";
constexpr char const* kConsumeStage = "unittest.lanes.consume";
//! What the consumer times its finish() as.
constexpr char const* kConsumerFinishStage = "unittest.lanes.consumer_finish";
constexpr int32_t kMaxTokens = 256;

using Strings = std::vector<std::string>;

bool contains(Strings const& strings, std::string const& wanted)
{
    return std::find(strings.begin(), strings.end(), wanted) != strings.end();
}

//! What the stages saw, for the test to read after run().
struct Probe
{
    std::mutex mutex;
    //! Notified by note().
    std::condition_variable noted;
    std::vector<std::vector<int32_t>> received;
    //! Per member, true once the consumer stepped on part of the tokens before the producer's end.
    std::vector<bool> sawPartial;
    std::thread::id producerThread;
    std::thread::id consumerThread;
    //! Members in the consumer's first stepCohort().
    size_t firstConsumerStep{0};
    bool consumerStepped{false};
    //! Most tokens the consumer ever found published and not yet read.
    int64_t maxUnread{0};
    int64_t producerSteps{0};
    int64_t consumerSteps{0};
    //! Per member, the reason of every finish() each stage made, and the thread of the last one.
    std::vector<Strings> producerFinishes;
    std::vector<Strings> consumerFinishes;
    std::vector<std::thread::id> producerFinishThread;
    std::vector<std::thread::id> consumerFinishThread;
    //! Per member, with profiling on, the consumer steps its lane's timer held when the consumer finished it.
    std::vector<int64_t> stepsTimedAtFinish;
    //! In order: "<stage>:finish:<member>", "consumer:done:<member>" for the consumer's step that ends a member,
    //! "consumer:step" for each of its stepCohort() calls, "consumer:paused:<member>" (pause_on_done_slot), and what a
    //! test adds of its own.
    Strings events;

    //! Appends @p event and wakes whoever awaits one.
    void note(std::string event)
    {
        {
            std::lock_guard<std::mutex> const guard(mutex);
            events.push_back(std::move(event));
        }
        noted.notify_all();
    }

    //! Waits up to ten seconds for @p ready to hold over the events; true when it did.
    bool await(std::function<bool(Strings const&)> const& ready)
    {
        std::unique_lock<std::mutex> lock(mutex);
        return noted.wait_for(lock, std::chrono::seconds(10), [&]() { return ready(events); });
    }

    void reset(size_t members)
    {
        std::lock_guard<std::mutex> const guard(mutex);
        received.assign(members, {});
        sawPartial.assign(members, false);
        producerThread = {};
        consumerThread = {};
        firstConsumerStep = 0;
        consumerStepped = false;
        maxUnread = 0;
        producerSteps = 0;
        consumerSteps = 0;
        producerFinishes.assign(members, {});
        consumerFinishes.assign(members, {});
        producerFinishThread.assign(members, {});
        consumerFinishThread.assign(members, {});
        stepsTimedAtFinish.assign(members, -1);
        events.clear();
    }
};

Probe& probe()
{
    static Probe instance;
    return instance;
}

//! Writes 1, 2, ... one per step into a buffer claimed at preallocate(). Config: `count` (`count_by_slot` per
//! member), `pace_ms` between steps, `fail_at` (the step that fails) and `fail_reason` (what it says about it), `hold`
//! (never ends its port), `hold_slot` (only that member never ends it), `late_steps` (steps the second
//! member waits before its first token), `window` (also binds a two-element `window` port, complete
//! from its first step), `heeds_cancel` (false: keeps producing after a cancel, so only the
//! executor can stop it), `throw_on_call` (the stepCohort() call, counting from 1, that throws), `throw_after` (an
//! event that call waits for before it throws), and `drains_on_finish` (finish() of a member it has not written all of
//! ends every member's port at its next step, as a backbone stepping a reply out of a session it shares with the cohort
//! ends theirs too).
class FakeProducer final : public IStage
{
public:
    explicit FakeProducer(StageInitContext const& init)
        : mMaxBatch(init.maxBatch)
        , mCount(init.config->config.value("count", 8))
        , mCountBySlot(init.config->config.value("count_by_slot", std::vector<int32_t>{}))
        , mPaceMs(init.config->config.value("pace_ms", 0))
        , mFailAt(init.config->config.value("fail_at", -1))
        , mFailReason(init.config->config.value("fail_reason", std::string{}))
        , mHold(init.config->config.value("hold", false))
        , mHoldSlot(init.config->config.value("hold_slot", -1))
        , mLateSteps(init.config->config.value("late_steps", 0))
        , mWindow(init.config->config.value("window", false))
        , mHeedsCancel(init.config->config.value("heeds_cancel", true))
        , mThrowOnCall(init.config->config.value("throw_on_call", -1))
        , mThrowAfter(init.config->config.value("throw_after", std::string{}))
        , mDrainsOnFinish(init.config->config.value("drains_on_finish", false))
    {
    }

    void preallocate() override
    {
        mRows.resize(static_cast<size_t>(mMaxBatch));
        for (auto& row : mRows)
        {
            row.values.reserve(kMaxTokens);
        }
    }

    bool admit(StageExecContext const&, std::string&) override
    {
        return true;
    }

    void prepare(StageExecContext& ctx) override
    {
        auto& row = mRows[static_cast<size_t>(ctx.slot->batchSlot)];
        row.values.clear();
        row.steps = 0;
    }

    StageStatus step(StageExecContext& ctx) override
    {
        if (mHeedsCancel && ctx.slot->abandon.requested())
        {
            return StageStatus::kDone;
        }
        TIME_STAGE(kProduceStage, ctx.stream);
        {
            std::lock_guard<std::mutex> const guard(probe().mutex);
            probe().producerThread = std::this_thread::get_id();
            ++probe().producerSteps;
        }
        auto& row = mRows[static_cast<size_t>(ctx.slot->batchSlot)];
        ++row.steps;
        if (ctx.slot->batchSlot == 1 && row.steps <= mLateSteps)
        {
            return StageStatus::kMore;
        }
        if (static_cast<int32_t>(row.values.size()) == mFailAt)
        {
            return StageStatus::kFailed;
        }
        if ((mHold || ctx.slot->batchSlot == mHoldSlot) && !row.values.empty())
        {
            return StageStatus::kBlocked;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(mPaceMs));
        row.values.push_back(static_cast<int32_t>(row.values.size()) + 1);
        bool const done = mDrained || static_cast<int32_t>(row.values.size()) == countFor(ctx.slot->batchSlot);
        bind(ctx, done);
        return done ? StageStatus::kDone : StageStatus::kMore;
    }

    void stepCohort(std::vector<StageExecContext*> const& members, std::vector<StageStatus>& statuses) override
    {
        if (++mCalls == mThrowOnCall)
        {
            if (!mThrowAfter.empty())
            {
                probe().await([this](Strings const& events) { return contains(events, mThrowAfter); });
            }
            throw std::runtime_error("stepCohort exploded");
        }
        for (size_t i = 0; i < members.size(); ++i)
        {
            statuses[i] = step(*members[i]);
        }
    }

    void finish(StageExecContext& ctx, multiStage::FinishReason reason) override
    {
        bind(ctx, true);
        auto const member = static_cast<size_t>(ctx.slot->batchSlot);
        if (mDrainsOnFinish && static_cast<int32_t>(mRows[member].values.size()) < countFor(ctx.slot->batchSlot))
        {
            mDrained = true;
        }
        std::lock_guard<std::mutex> const guard(probe().mutex);
        probe().producerFinishes[member].push_back(multiStage::toString(reason));
        probe().producerFinishThread[member] = std::this_thread::get_id();
        probe().events.push_back("producer:finish:" + std::to_string(member));
    }

    void reset() override {}

    std::string failureReason(RequestSlot const&) const override
    {
        return mFailReason;
    }

private:
    struct Row
    {
        std::vector<int32_t> values;
        int32_t steps{0};
    };

    //! How many tokens it writes for batch slot @p slot.
    int32_t countFor(int32_t slot) const
    {
        auto const index = static_cast<size_t>(slot);
        return index < mCountBySlot.size() ? mCountBySlot[index] : mCount;
    }

    void bind(StageExecContext& ctx, bool complete)
    {
        auto& row = mRows[static_cast<size_t>(ctx.slot->batchSlot)];
        PortValue value{row.values.data(), {static_cast<int64_t>(row.values.size())}, PortKind::kText,
            static_cast<int32_t>(sizeof(int32_t))};
        value.complete = complete;
        ctx.out->bind("tokens", value);
        if (mWindow)
        {
            PortValue window{mWindowValues.data(), {static_cast<int64_t>(mWindowValues.size())}, PortKind::kText,
                static_cast<int32_t>(sizeof(int32_t))};
            window.complete = true;
            ctx.out->bind("window", window);
        }
    }

    int32_t mMaxBatch;
    int32_t mCount;
    std::vector<int32_t> mCountBySlot;
    int32_t mPaceMs;
    int32_t mFailAt;
    std::string mFailReason;
    bool mHold;
    int32_t mHoldSlot;
    int32_t mLateSteps;
    bool mWindow;
    bool mHeedsCancel;
    int32_t mThrowOnCall;
    std::string mThrowAfter;
    bool mDrainsOnFinish;
    int32_t mCalls{0};
    //! drains_on_finish has fired: every member's next write is its last.
    bool mDrained{false};
    std::vector<int32_t> mWindowValues{7, 9};
    std::vector<Row> mRows;
};

//! Copies what of `tokens` is new each step; done once the port is complete and read. Config:
//! `one_per_step` reads a single token a step, `pace_ms` sleeps after each step, and `demand` says
//! whether it reports the next token as what it needs, or that it cannot say. It never says what it
//! needs of `window`. `cancel_on_done` cancels the request inside the step that reads the last token,
//! as a caller's cancel landing mid-step would, and `cancel_on_done_slot` only that member's. `pause_on_done_slot`
//! notes "consumer:paused:<member>" in the step that ends that member, then waits there for "consumer:resume".
//! `hold_slot` never reads that member's tokens and reports it kBlocked. `throw_prepare_slot` throws from prepare() for
//! that member, `throw_on_call` from that stepCohort() call (counting from 1), `throw_after_slot` from the
//! first stepCohort() after the one that finished that member, `throw_finish_slot` from finish() for that
//! member, and `throw_int` makes any of them throw an int rather than a std::exception. With profiling on,
//! finish() is timed and notes how many steps the lane's timer then holds.
class FakeConsumer final : public IStage
{
public:
    explicit FakeConsumer(StageInitContext const& init)
        : mMaxBatch(init.maxBatch)
        , mOnePerStep(init.config->config.value("one_per_step", false))
        , mPaceMs(init.config->config.value("pace_ms", 0))
        , mDemand(init.config->config.value("demand", false))
        , mCancelOnDone(init.config->config.value("cancel_on_done", false))
        , mCancelOnDoneSlot(init.config->config.value("cancel_on_done_slot", -1))
        , mPauseOnDoneSlot(init.config->config.value("pause_on_done_slot", -1))
        , mHoldSlot(init.config->config.value("hold_slot", -1))
        , mThrowPrepareSlot(init.config->config.value("throw_prepare_slot", -1))
        , mThrowOnCall(init.config->config.value("throw_on_call", -1))
        , mThrowAfterSlot(init.config->config.value("throw_after_slot", -1))
        , mThrowFinishSlot(init.config->config.value("throw_finish_slot", -1))
        , mThrowInt(init.config->config.value("throw_int", false))
    {
    }

    void preallocate() override
    {
        mCursors.assign(static_cast<size_t>(mMaxBatch), 0);
    }

    bool admit(StageExecContext const&, std::string&) override
    {
        return true;
    }

    void prepare(StageExecContext& ctx) override
    {
        if (ctx.slot->batchSlot == mThrowPrepareSlot)
        {
            explode("prepare exploded");
        }
        mCursors[static_cast<size_t>(ctx.slot->batchSlot)] = 0;
    }

    StageStatus step(StageExecContext& ctx) override
    {
        if (ctx.slot->abandon.requested())
        {
            return StageStatus::kDone;
        }
        if (ctx.slot->batchSlot == mHoldSlot)
        {
            return StageStatus::kBlocked;
        }
        TIME_STAGE(kConsumeStage, ctx.stream);
        // Stands in for a reader that runs speculative decoding: one acceptance record per step.
        trt_edgellm::gTimer.recordAcceptance(0, 0, 0, 1, 0, 0);
        auto const* tokens = ctx.in->find("tokens");
        auto const member = static_cast<size_t>(ctx.slot->batchSlot);
        auto& cursor = mCursors[member];
        auto const count = tokens->shape.front();
        {
            std::lock_guard<std::mutex> const guard(probe().mutex);
            probe().consumerThread = std::this_thread::get_id();
            ++probe().consumerSteps;
            auto const* values = static_cast<int32_t const*>(tokens->data);
            probe().maxUnread = std::max(probe().maxUnread, count - cursor);
            if (!tokens->complete && count > 0)
            {
                probe().sawPartial[member] = true;
            }
            auto const end = mOnePerStep ? std::min(count, cursor + 1) : count;
            for (; cursor < end; ++cursor)
            {
                probe().received[member].push_back(values[cursor]);
            }
        }
        // Outside the probe's lock, which the producer takes too.
        std::this_thread::sleep_for(std::chrono::milliseconds(mPaceMs));
        if (cursor < count)
        {
            return StageStatus::kMore;
        }
        if (!tokens->complete)
        {
            return StageStatus::kBlocked;
        }
        if (mCancelOnDone || ctx.slot->batchSlot == mCancelOnDoneSlot)
        {
            ctx.slot->abandon.request();
        }
        if (ctx.slot->batchSlot == mPauseOnDoneSlot)
        {
            probe().note("consumer:paused:" + std::to_string(member));
            probe().await([](Strings const& events) { return contains(events, "consumer:resume"); });
        }
        {
            std::lock_guard<std::mutex> const guard(probe().mutex);
            probe().events.push_back("consumer:done:" + std::to_string(member));
        }
        return StageStatus::kDone;
    }

    int64_t inputDemand(RequestSlot const& slot, std::string const& input) const override
    {
        return mDemand && input == "tokens" ? mCursors[static_cast<size_t>(slot.batchSlot)] + 1 : -1;
    }

    void stepCohort(std::vector<StageExecContext*> const& members, std::vector<StageStatus>& statuses) override
    {
        {
            std::lock_guard<std::mutex> const guard(probe().mutex);
            if (!probe().consumerStepped)
            {
                probe().consumerStepped = true;
                probe().firstConsumerStep = members.size();
            }
        }
        probe().note("consumer:step");
        if (++mCalls == mThrowOnCall || mThrowArmed)
        {
            explode("stepCohort exploded");
        }
        for (size_t i = 0; i < members.size(); ++i)
        {
            statuses[i] = step(*members[i]);
            mThrowArmed
                = mThrowArmed || (members[i]->slot->batchSlot == mThrowAfterSlot && statuses[i] == StageStatus::kDone);
        }
    }

    void finish(StageExecContext& ctx, multiStage::FinishReason reason) override
    {
        TIME_STAGE(kConsumerFinishStage, ctx.stream);
        int64_t timedSteps = -1;
        if (trt_edgellm::getProfilingEnabled())
        {
            auto const totals = trt_edgellm::gTimer.getTimingData(kConsumeStage);
            timedSteps = totals.has_value() ? totals->getTotalRuns() : 0;
        }
        auto const member = static_cast<size_t>(ctx.slot->batchSlot);
        {
            std::lock_guard<std::mutex> const guard(probe().mutex);
            probe().consumerFinishes[member].push_back(multiStage::toString(reason));
            probe().consumerFinishThread[member] = std::this_thread::get_id();
            probe().stepsTimedAtFinish[member] = timedSteps;
            probe().events.push_back("consumer:finish:" + std::to_string(member));
        }
        if (ctx.slot->batchSlot == mThrowFinishSlot)
        {
            explode("finish exploded");
        }
    }

    void reset() override {}

private:
    [[noreturn]] void explode(char const* message) const
    {
        if (mThrowInt)
        {
            throw 1;
        }
        throw std::runtime_error(message);
    }

    int32_t mMaxBatch;
    bool mOnePerStep;
    int32_t mPaceMs;
    bool mDemand;
    bool mCancelOnDone;
    int32_t mCancelOnDoneSlot;
    int32_t mPauseOnDoneSlot;
    int32_t mHoldSlot;
    int32_t mThrowPrepareSlot;
    int32_t mThrowOnCall;
    int32_t mThrowAfterSlot;
    int32_t mThrowFinishSlot;
    bool mThrowInt;
    int32_t mCalls{0};
    bool mThrowArmed{false};
    std::vector<int64_t> mCursors;
};

RunnerDecl declaration(
    char const* name, std::vector<std::pair<std::string, PortKind>> ports, std::vector<std::string> inputs)
{
    RunnerDecl decl;
    decl.name = name;
    decl.kind = StageKind::kHost;
    decl.ports = std::move(ports);
    decl.inputs = std::move(inputs);
    decl.batches = true;
    return decl;
}

StageRegistry const& fakeRunners()
{
    static StageRegistry const sRunners{
        {declaration(kProducerRunner, {{"tokens", PortKind::kText}, {"window", PortKind::kText}}, {}),
            [](StageInitContext const& init) -> std::unique_ptr<IStage> {
                return std::make_unique<FakeProducer>(init);
            }},
        {declaration(kConsumerRunner, {{"text", PortKind::kText}}, {"tokens", "window"}),
            [](StageInitContext const& init) -> std::unique_ptr<IStage> {
                return std::make_unique<FakeConsumer>(init);
            }},
    };
    return sRunners;
}

//! Stands in for std::cerr's buffer while it lives. The thread that logs a line containing @p trigger notes @p onHold
//! and then waits there, up to ten seconds, for @p release to hold over the probe's events: a test stops a lane at
//! that line. Every line still reaches the buffer it replaced.
class LogGate final : public std::streambuf
{
public:
    LogGate(std::string trigger, std::string onHold, std::function<bool(Strings const&)> release)
        : mTrigger(std::move(trigger))
        , mOnHold(std::move(onHold))
        , mRelease(std::move(release))
    {
        mOriginal = std::cerr.rdbuf(this);
    }

    ~LogGate() override
    {
        std::cerr.rdbuf(mOriginal);
    }

    LogGate(LogGate const&) = delete;
    LogGate& operator=(LogGate const&) = delete;

    //! True once a thread was held at the trigger and let go because @p release held.
    bool released() const
    {
        std::lock_guard<std::mutex> const guard(mMutex);
        return mReleased;
    }

protected:
    std::streamsize xsputn(char const* text, std::streamsize count) override
    {
        take(text, static_cast<size_t>(count));
        return count;
    }

    int_type overflow(int_type character) override
    {
        if (!traits_type::eq_int_type(character, traits_type::eof()))
        {
            char const value = traits_type::to_char_type(character);
            take(&value, 1);
        }
        return traits_type::not_eof(character);
    }

    int sync() override
    {
        std::lock_guard<std::mutex> const guard(mMutex);
        return mOriginal->pubsync();
    }

private:
    void take(char const* text, size_t count)
    {
        bool hold = false;
        {
            std::lock_guard<std::mutex> const guard(mMutex);
            mOriginal->sputn(text, static_cast<std::streamsize>(count));
            // Lines are put together per thread, since lanes log at the same time.
            auto& line = mLines[std::this_thread::get_id()];
            for (size_t index = 0; index < count; ++index)
            {
                if (text[index] != '\n')
                {
                    line.push_back(text[index]);
                    continue;
                }
                hold = hold || (!mHeld && line.find(mTrigger) != std::string::npos);
                line.clear();
            }
            mHeld = mHeld || hold;
        }
        // Outside the lock, so that other threads still log.
        if (hold)
        {
            probe().note(mOnHold);
            bool const released = probe().await(mRelease);
            std::lock_guard<std::mutex> const guard(mMutex);
            mReleased = released;
        }
    }

    std::string mTrigger;
    std::string mOnHold;
    std::function<bool(Strings const&)> mRelease;
    std::streambuf* mOriginal{nullptr};
    mutable std::mutex mMutex;
    std::map<std::thread::id, std::string> mLines;
    bool mHeld{false};
    bool mReleased{false};
};

class LaneExecutorTest : public ::testing::Test
{
protected:
    void TearDown() override
    {
        trt_edgellm::setProfilingEnabled(false);
        if (!mDir.empty())
        {
            std::filesystem::remove_all(mDir);
        }
    }

    //! Producer on lane 0, consumer on @p consumerLane, both @p width wide. With @p window the producer
    //! also publishes its `window` port and the consumer reads it.
    void load(MultiStageRuntime& runtime, json producerConfig, int32_t consumerLane, int32_t width = 1,
        json consumerConfig = json::object(), int32_t maxLead = 0, bool window = false)
    {
        json emits = json::array({{{"id", "tokens"}, {"kind", "text"}, {"transport", "chunk_stream"}}});
        json inputs = json::array({{{"name", "tokens"}, {"from", "producer:tokens"}, {"on_missing", "fail"}}});
        if (window)
        {
            producerConfig["window"] = true;
            emits.push_back({{"id", "window"}, {"kind", "text"}, {"transport", "chunk_stream"}});
            inputs.push_back({{"name", "window"}, {"from", "producer:window"}, {"on_missing", "fail"}});
        }
        json const config{{"schema_version", MultiStageConfig::kSchemaVersion}, {"label", "lanes"},
            {"stages",
                json::array({
                    {{"id", "producer"}, {"runner", kProducerRunner}, {"kind", "host"}, {"stream_lane", 0},
                        {"max_batch", width}, {"max_lead", maxLead}, {"config", std::move(producerConfig)},
                        {"emits", std::move(emits)}},
                    {{"id", "consumer"}, {"runner", kConsumerRunner}, {"kind", "host"}, {"stream_lane", consumerLane},
                        {"max_batch", width}, {"config", std::move(consumerConfig)}, {"inputs", std::move(inputs)},
                        {"emits",
                            json::array({{{"id", "text"}, {"kind", "text"}, {"transport", "chunk_stream"},
                                {"terminal", true}}})}},
                })},
            {"terminals", json::array({"consumer:text"})}};
        mDir = std::filesystem::temp_directory_path()
            / ("laneExecutorTest." + std::to_string(trt_edgellm::test::processId()) + "."
                + ::testing::UnitTest::GetInstance()->current_test_info()->name());
        std::filesystem::create_directories(mDir);
        std::ofstream(mDir / "multistage_config.json") << config.dump(2);
        runtime.load(mDir.string(), mShared, &fakeRunners());
    }

    //! Seats @p members requests with a text sink each.
    std::vector<RequestSlot*> submit(MultiStageRuntime& runtime, size_t members)
    {
        probe().reset(members);
        std::vector<RequestSlot*> slots;
        for (size_t member = 0; member < members; ++member)
        {
            Sinks sinks;
            sinks.text = StreamChannel::create();
            std::string error;
            slots.push_back(runtime.submit(PortBindings{}, sinks, error));
            EXPECT_NE(slots.back(), nullptr) << error;
        }
        return slots;
    }

    static std::vector<int32_t> upTo(int32_t count)
    {
        std::vector<int32_t> values;
        for (int32_t value = 1; value <= count; ++value)
        {
            values.push_back(value);
        }
        return values;
    }

    //! run(), cancelling @p slots if it has not returned within @p deadline: an executor that never ends a cohort
    //! then fails the test rather than hanging it.
    static std::vector<Response> runWithin(
        MultiStageRuntime& runtime, std::vector<RequestSlot*> const& slots, std::chrono::seconds deadline)
    {
        std::mutex mutex;
        std::condition_variable returned;
        bool done = false;
        std::thread guard([&]() {
            {
                std::unique_lock<std::mutex> lock(mutex);
                if (returned.wait_for(lock, deadline, [&done]() { return done; }))
                {
                    return;
                }
            }
            for (auto* slot : slots)
            {
                runtime.cancel(*slot);
            }
        });
        auto responses = runtime.run();
        {
            std::lock_guard<std::mutex> const lock(mutex);
            done = true;
        }
        returned.notify_one();
        guard.join();
        return responses;
    }

    //! Where @p event first appears in Probe::events; past the end when it does not.
    static size_t indexOf(std::string const& event)
    {
        auto const& events = probe().events;
        return static_cast<size_t>(std::find(events.begin(), events.end(), event) - events.begin());
    }

    //! Steps of @p stage the calling thread's timer holds, as stage totals and as invocations.
    static std::pair<int64_t, int64_t> timedSteps(char const* stage)
    {
        auto const totals = trt_edgellm::gTimer.getTimingData(stage);
        auto const& samples = trt_edgellm::gTimer.getSamples();
        return {totals.has_value() ? totals->getTotalRuns() : 0,
            std::count_if(
                samples.begin(), samples.end(), [stage](auto const& sample) { return sample.stageId == stage; })};
    }

    SharedResources mShared;
    std::filesystem::path mDir;
};

} // namespace

// Given a producer on lane 0 that publishes one token per step and a consumer on lane 1
// When the request runs
// Then the consumer receives every token in order, part of them before the producer finished, and the two stages
// ran on two threads, neither of them the caller's: a stage on one lane never waits for another lane's whole output
TEST_F(LaneExecutorTest, AConsumerOnAnotherLaneReceivesEachTokenAsItIsPublished)
{
    MultiStageRuntime runtime;
    load(runtime, json{{"count", 8}, {"pace_ms", 5}}, /*consumerLane=*/1);
    submit(runtime, 1);

    auto const responses = runtime.run();
    runtime.take();

    ASSERT_EQ(responses.size(), 1U);
    EXPECT_TRUE(responses[0].ok) << responses[0].error;
    EXPECT_EQ(probe().received[0], upTo(8));
    EXPECT_TRUE(probe().sawPartial[0]);
    EXPECT_NE(probe().producerThread, probe().consumerThread);
    EXPECT_NE(probe().producerThread, std::this_thread::get_id());
    EXPECT_NE(probe().consumerThread, std::this_thread::get_id());
}

// Given the same two stages on one lane
// When the request runs
// Then both run on the caller's thread and the consumer still receives every token: a single-lane topology keeps
// the executor it had
TEST_F(LaneExecutorTest, ASingleLaneTopologyRunsOnTheCallersThread)
{
    MultiStageRuntime runtime;
    load(runtime, json{{"count", 8}}, /*consumerLane=*/0);
    submit(runtime, 1);

    auto const responses = runtime.run();
    runtime.take();

    ASSERT_EQ(responses.size(), 1U);
    EXPECT_TRUE(responses[0].ok) << responses[0].error;
    EXPECT_EQ(probe().received[0], upTo(8));
    EXPECT_EQ(probe().producerThread, std::this_thread::get_id());
    EXPECT_EQ(probe().consumerThread, std::this_thread::get_id());
}

// Given a producer that fails at its fourth step and gives a reason while the consumer waits on another lane
// When the request runs, with a stall check far longer than the test allows
// Then run() returns soon, failed, with the reason after the producer's name in place of "step failed", as on one
// lane: the consumer's lane learns of the failure rather than waiting until the stall check gives up on it
TEST_F(LaneExecutorTest, AFailureOnOneLaneEndsTheMemberOnTheOther)
{
    MultiStageRuntime runtime;
    load(runtime, json{{"count", 8}, {"fail_at", 3}, {"fail_reason", "out of codes"}}, /*consumerLane=*/1);
    runtime.setStallGrace(std::chrono::seconds(20));
    submit(runtime, 1);

    auto const start = std::chrono::steady_clock::now();
    auto const responses = runtime.run();
    auto const elapsed = std::chrono::steady_clock::now() - start;
    runtime.take();

    ASSERT_EQ(responses.size(), 1U);
    EXPECT_FALSE(responses[0].ok);
    EXPECT_EQ(responses[0].error, "stage 'producer': out of codes");
    EXPECT_LT(elapsed, std::chrono::seconds(5));
}

// Given a cohort of two whose consumer, on lane 1, throws from prepare() for the second member
// When the cohort runs
// Then only that member fails, with the thrown message after the stage's name, and the consumer reads nothing for it;
// the first member receives every token, as on one lane
TEST_F(LaneExecutorTest, APrepareThrowOnALaneFailsOnlyThatMemberAndNamesTheStage)
{
    MultiStageRuntime runtime;
    load(runtime, json{{"count", 4}}, /*consumerLane=*/1, /*width=*/2, json{{"throw_prepare_slot", 1}});
    submit(runtime, 2);

    auto const responses = runtime.run();
    runtime.take();

    ASSERT_EQ(responses.size(), 2U);
    EXPECT_FALSE(responses[1].ok);
    EXPECT_EQ(responses[1].error, "stage 'consumer': prepare exploded");
    EXPECT_TRUE(probe().received[1].empty());
    EXPECT_TRUE(responses[0].ok) << responses[0].error;
    EXPECT_EQ(probe().received[0], upTo(4));
}

// Given a cohort of two whose consumer, on lane 1 and reading one token a step, throws an int rather than a
//       std::exception from prepare() for the second member and from its second stepCohort()
// When the cohort runs
// Then the second member fails with "stage 'consumer': unknown exception in prepare()" and the first with
//      "stage 'consumer': unknown exception in stepCohort()", as on one lane
TEST_F(LaneExecutorTest, ANonStdExceptionOnALaneIsNamedAsOnOneLane)
{
    MultiStageRuntime runtime;
    load(runtime, json{{"count", 4}}, /*consumerLane=*/1, /*width=*/2,
        json{{"one_per_step", true}, {"throw_prepare_slot", 1}, {"throw_on_call", 2}, {"throw_int", true}});
    submit(runtime, 2);

    auto const responses = runtime.run();
    runtime.take();

    ASSERT_EQ(responses.size(), 2U);
    EXPECT_EQ(responses[1].error, "stage 'consumer': unknown exception in prepare()");
    EXPECT_EQ(responses[0].error, "stage 'consumer': unknown exception in stepCohort()");
}

// Given a cohort of two whose consumer, on lane 1 and reading one token a step, throws from its second stepCohort()
// When the cohort runs
// Then run() returns rather than throws, and both members fail with the thrown message after the stage's name, as on
// one lane
TEST_F(LaneExecutorTest, AStepCohortThrowOnALaneFailsEveryLiveMemberAndNamesTheStage)
{
    MultiStageRuntime runtime;
    load(runtime, json{{"count", 4}}, /*consumerLane=*/1, /*width=*/2,
        json{{"one_per_step", true}, {"throw_on_call", 2}});
    submit(runtime, 2);

    std::vector<Response> responses;
    ASSERT_NO_THROW(responses = runtime.run());
    runtime.take();

    ASSERT_EQ(responses.size(), 2U);
    for (auto const& response : responses)
    {
        EXPECT_FALSE(response.ok) << response.requestId;
        EXPECT_EQ(response.error, "stage 'consumer': stepCohort exploded") << response.requestId;
    }
}

// Given a producer that publishes one token and then neither publishes more nor ends its port
// When the request runs with a short stall check
// Then run() returns failed, saying the lanes waited on each other and naming the stages still holding work for the
// request, in route order, as one lane does: a producer that stops short is reported instead of hanging the caller
TEST_F(LaneExecutorTest, AProducerThatStopsShortIsReportedAsStuck)
{
    MultiStageRuntime runtime;
    load(runtime, json{{"count", 8}, {"hold", true}}, /*consumerLane=*/1);
    runtime.setStallGrace(std::chrono::milliseconds(300));
    submit(runtime, 1);

    auto const responses = runtime.run();
    runtime.take();

    ASSERT_EQ(responses.size(), 1U);
    EXPECT_FALSE(responses[0].ok);
    EXPECT_NE(responses[0].error.find("waited"), std::string::npos) << responses[0].error;
    EXPECT_NE(responses[0].error.find("; still blocked: 'producer', 'consumer'"), std::string::npos)
        << responses[0].error;
}

// Given a slow producer that does not watch for a cancel itself, whose consumer is parked on another lane
// When the caller cancels the request once the consumer has a token
// Then run() returns early with the request cancelled on every terminal, not completed
TEST_F(LaneExecutorTest, ACancelEndsTheRequestOnEveryLane)
{
    MultiStageRuntime runtime;
    load(runtime, json{{"count", 200}, {"pace_ms", 10}, {"heeds_cancel", false}}, /*consumerLane=*/1);
    auto const slots = submit(runtime, 1);
    std::atomic<bool> stop{false};
    std::thread canceller([&]() {
        while (!stop.load())
        {
            {
                std::lock_guard<std::mutex> const guard(probe().mutex);
                if (!probe().received[0].empty())
                {
                    break;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        runtime.cancel(*slots[0]);
    });

    auto const start = std::chrono::steady_clock::now();
    auto const responses = runtime.run();
    auto const elapsed = std::chrono::steady_clock::now() - start;
    stop = true;
    canceller.join();
    runtime.take();

    ASSERT_EQ(responses.size(), 1U);
    ASSERT_EQ(responses[0].terminalReasons.size(), 1U);
    EXPECT_EQ(responses[0].terminalReasons[0].second, multiStage::FinishReason::kCancelled);
    EXPECT_LT(elapsed, std::chrono::seconds(1));
}

// Given a cohort of two whose second member gets its first token two producer steps after the first
// When the consumer on another lane forms its cohort
// Then its first step covers both members: a batched stage that started with only the first could never take the
// second in later
TEST_F(LaneExecutorTest, ABatchedStageWaitsForEveryMemberBeforeItsFirstStep)
{
    MultiStageRuntime runtime;
    load(runtime, json{{"count", 4}, {"pace_ms", 2}, {"late_steps", 2}}, /*consumerLane=*/1, /*width=*/2);
    submit(runtime, 2);

    auto const responses = runtime.run();
    runtime.take();

    ASSERT_EQ(responses.size(), 2U);
    EXPECT_TRUE(responses[0].ok && responses[1].ok) << responses[0].error << responses[1].error;
    EXPECT_EQ(probe().firstConsumerStep, 2U);
    EXPECT_EQ(probe().received[1], upTo(4));
}

// Given a producer with a max_lead of two, writing a token every 2 ms and also publishing a complete window, and a
// consumer on another lane that reads one token every 5 ms, says it needs the next, and reads the window without
// saying what it needs of it
// When the request runs
// Then the consumer never finds more than three tokens waiting, yet receives all forty in well under a second: a
// producer held to its lead does not take the GPU from a reader it is already ahead of, a complete output it has
// nothing left to deliver on does not release it, and it resumes as soon as the reader asks for more rather than when
// it next looks on its own
TEST_F(LaneExecutorTest, AProducerIsHeldToItsLeadOverAReaderThatStatesWhatItNeeds)
{
    MultiStageRuntime runtime;
    load(runtime, json{{"count", 40}, {"pace_ms", 2}}, /*consumerLane=*/1, /*width=*/1,
        json{{"one_per_step", true}, {"pace_ms", 5}, {"demand", true}}, /*maxLead=*/2, /*window=*/true);
    submit(runtime, 1);

    auto const start = std::chrono::steady_clock::now();
    auto const responses = runtime.run();
    auto const elapsed = std::chrono::steady_clock::now() - start;
    runtime.take();

    ASSERT_EQ(responses.size(), 1U);
    EXPECT_TRUE(responses[0].ok) << responses[0].error;
    EXPECT_EQ(probe().received[0], upTo(40));
    EXPECT_LE(probe().maxUnread, 3);
    EXPECT_LT(elapsed, std::chrono::seconds(1));
}

// Given the same two stages and max_lead, but a consumer that cannot say what it needs
// When the request runs
// Then the producer runs ahead of it: a reader without a stated demand might need the whole output, and holding the
// producer for it could wait forever
TEST_F(LaneExecutorTest, AReaderWithoutADemandNeverHoldsTheProducer)
{
    MultiStageRuntime runtime;
    // Keep the consumer delay well above the Windows timer tick (about 15.6 ms) so the producer can run ahead.
    constexpr int32_t kConsumerPaceMs = 40;
    load(runtime, json{{"count", 40}, {"pace_ms", 2}}, /*consumerLane=*/1, /*width=*/1,
        json{{"one_per_step", true}, {"pace_ms", kConsumerPaceMs}, {"demand", false}}, /*maxLead=*/2);
    submit(runtime, 1);

    auto const responses = runtime.run();
    runtime.take();

    ASSERT_EQ(responses.size(), 1U);
    EXPECT_TRUE(responses[0].ok) << responses[0].error;
    EXPECT_EQ(probe().received[0], upTo(40));
    EXPECT_GT(probe().maxUnread, 3);
}

// Given a cohort of two whose first member finishes on both lanes while the second's producer publishes one token
// and then stops short
// When the stall check ends the request
// Then only the second member fails: the first keeps the outcome it finished with and is never abandoned, whatever
// a cohort-mate does after it is done
TEST_F(LaneExecutorTest, AMemberThatFinishedKeepsItsOutcomeWhenACohortMateStalls)
{
    MultiStageRuntime runtime;
    load(runtime, json{{"count", 4}, {"hold_slot", 1}}, /*consumerLane=*/1, /*width=*/2);
    runtime.setStallGrace(std::chrono::milliseconds(300));
    auto const slots = submit(runtime, 2);

    auto const responses = runtime.run();
    bool const firstAbandoned = slots[0]->abandon.requested();
    runtime.take();

    ASSERT_EQ(responses.size(), 2U);
    EXPECT_TRUE(responses[0].ok) << responses[0].error;
    ASSERT_EQ(responses[0].terminalReasons.size(), 1U);
    EXPECT_EQ(responses[0].terminalReasons[0].second, multiStage::FinishReason::kCompleted);
    EXPECT_FALSE(firstAbandoned);
    EXPECT_EQ(probe().received[0], upTo(4));
    EXPECT_FALSE(responses[1].ok);
    EXPECT_NE(responses[1].error.find("waited"), std::string::npos) << responses[1].error;
}

// Given a producer with no max_lead that publishes one token and then stops short, read on another lane by a
// consumer that says what it needs next
// When the request runs with a short stall check
// Then run() still returns failed as stuck: a reader's demand wakes only a producer held back for it, so the stalled
// producer's lane stays parked rather than spinning past the stall check
TEST_F(LaneExecutorTest, AStatedDemandDoesNotKeepAnUnheldProducerAwake)
{
    MultiStageRuntime runtime;
    load(runtime, json{{"count", 8}, {"hold", true}}, /*consumerLane=*/1, /*width=*/1, json{{"demand", true}});
    runtime.setStallGrace(std::chrono::milliseconds(300));
    submit(runtime, 1);

    auto const start = std::chrono::steady_clock::now();
    auto const responses = runtime.run();
    auto const elapsed = std::chrono::steady_clock::now() - start;
    runtime.take();

    ASSERT_EQ(responses.size(), 1U);
    EXPECT_FALSE(responses[0].ok);
    EXPECT_NE(responses[0].error.find("waited"), std::string::npos) << responses[0].error;
    EXPECT_LT(elapsed, std::chrono::seconds(10));
}

// Given a consumer on another lane that the caller cancels while it reads the last token, which it then returns
// normally with
// When the request runs
// Then the request reads as cancelled, not completed, as on a single lane: a stage that saw the cancel may have
// stopped short of what it would have produced
TEST_F(LaneExecutorTest, ACancelDuringTheLastStepReadsAsCancelled)
{
    MultiStageRuntime runtime;
    load(runtime, json{{"count", 4}}, /*consumerLane=*/1, /*width=*/1, json{{"cancel_on_done", true}});
    submit(runtime, 1);

    auto const responses = runtime.run();
    runtime.take();

    ASSERT_EQ(responses.size(), 1U);
    ASSERT_EQ(responses[0].terminalReasons.size(), 1U);
    EXPECT_EQ(responses[0].terminalReasons[0].second, multiStage::FinishReason::kCancelled);
}

// Given a cohort of two whose second member's producer publishes one token and then stops short, with a stall check
//       far longer than the test allows, and a caller that cancels the second member once both stages have finished
//       the first
// When the cohort runs
// Then each stage finishes the first member once, with kCompleted, on its own lane's thread and before that cancel;
//      the first member completes, the second reads as cancelled, and run() returns within a second: a member whose
//      stages are all done is finished on its lanes without waiting for its cohort-mate
TEST_F(LaneExecutorTest, AMemberIsFinishedOnItsLanesWhileItsCohortMateRuns)
{
    MultiStageRuntime runtime;
    load(runtime, json{{"count", 4}, {"hold_slot", 1}}, /*consumerLane=*/1, /*width=*/2);
    runtime.setStallGrace(std::chrono::seconds(20));
    auto const slots = submit(runtime, 2);
    std::thread canceller([&]() {
        auto const giveUp = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (std::chrono::steady_clock::now() < giveUp)
        {
            {
                std::lock_guard<std::mutex> const guard(probe().mutex);
                if (!probe().producerFinishes[0].empty() && !probe().consumerFinishes[0].empty())
                {
                    break;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        {
            std::lock_guard<std::mutex> const guard(probe().mutex);
            probe().events.emplace_back("cancel");
        }
        runtime.cancel(*slots[1]);
    });

    auto const start = std::chrono::steady_clock::now();
    auto const responses = runtime.run();
    auto const elapsed = std::chrono::steady_clock::now() - start;
    canceller.join();
    runtime.take();

    ASSERT_EQ(responses.size(), 2U);
    EXPECT_EQ(probe().producerFinishes[0], Strings{"completed"});
    EXPECT_EQ(probe().consumerFinishes[0], Strings{"completed"});
    EXPECT_EQ(probe().producerFinishThread[0], probe().producerThread);
    EXPECT_EQ(probe().consumerFinishThread[0], probe().consumerThread);
    EXPECT_NE(probe().producerFinishThread[0], std::this_thread::get_id());
    EXPECT_NE(probe().consumerFinishThread[0], std::this_thread::get_id());
    EXPECT_LT(indexOf("producer:finish:0"), indexOf("cancel"));
    EXPECT_LT(indexOf("consumer:finish:0"), indexOf("cancel"));
    EXPECT_TRUE(responses[0].ok) << responses[0].error;
    ASSERT_EQ(responses[0].terminalReasons.size(), 1U);
    EXPECT_EQ(responses[0].terminalReasons[0].second, multiStage::FinishReason::kCompleted);
    ASSERT_EQ(responses[1].terminalReasons.size(), 1U);
    EXPECT_EQ(responses[1].terminalReasons[0].second, multiStage::FinishReason::kCancelled);
    EXPECT_LT(elapsed, std::chrono::seconds(1));
}

// Given a cohort of two whose producer writes two tokens for the first member and eight for the second, and whose
//       consumer, reading one token a step on another lane, throws from the stepCohort() after the one that finished
//       the first member
// When the cohort runs
// Then each stage finishes the first member once, with kCompleted, and the second, which fails with the consumer's
//      message, once, with kFailed: what a lane finished as a member ended is not finished again when the cohort ends
TEST_F(LaneExecutorTest, AMemberItsLanesFinishedIsNotFinishedAgainWhenTheCohortEnds)
{
    MultiStageRuntime runtime;
    load(runtime, json{{"count_by_slot", {2, 8}}}, /*consumerLane=*/1, /*width=*/2,
        json{{"one_per_step", true}, {"throw_after_slot", 0}});
    submit(runtime, 2);

    auto const responses = runtime.run();
    runtime.take();

    ASSERT_EQ(responses.size(), 2U);
    EXPECT_TRUE(responses[0].ok) << responses[0].error;
    EXPECT_EQ(probe().producerFinishes[0], Strings{"completed"});
    EXPECT_EQ(probe().consumerFinishes[0], Strings{"completed"});
    EXPECT_FALSE(responses[1].ok);
    EXPECT_EQ(responses[1].error, "stage 'consumer': stepCohort exploded");
    EXPECT_EQ(probe().producerFinishes[1], Strings{"failed"});
    EXPECT_EQ(probe().consumerFinishes[1], Strings{"failed"});
}

// Given a cohort of two whose producer writes four tokens for each member, and a consumer on another lane that never
//       reads the second member's
// When the cohort runs with a short stall check
// Then the first member completes and the second fails as stuck, with only the consumer still blocked: the producer's
//      lane, done with both members and waiting for their outcomes, does not hide a lane that waits forever
TEST_F(LaneExecutorTest, ALaneWaitingForOutcomesDoesNotHideAStall)
{
    MultiStageRuntime runtime;
    load(runtime, json{{"count", 4}}, /*consumerLane=*/1, /*width=*/2, json{{"hold_slot", 1}});
    runtime.setStallGrace(std::chrono::milliseconds(300));
    auto const slots = submit(runtime, 2);

    auto const responses = runWithin(runtime, slots, std::chrono::seconds(10));
    runtime.take();

    ASSERT_EQ(responses.size(), 2U);
    EXPECT_TRUE(responses[0].ok) << responses[0].error;
    ASSERT_EQ(responses[0].terminalReasons.size(), 1U);
    EXPECT_EQ(responses[0].terminalReasons[0].second, multiStage::FinishReason::kCompleted);
    EXPECT_FALSE(responses[1].ok);
    EXPECT_NE(responses[1].error.find("waited"), std::string::npos) << responses[1].error;
    EXPECT_NE(responses[1].error.find("; still blocked: 'consumer'"), std::string::npos) << responses[1].error;
    EXPECT_EQ(responses[1].error.find("'producer'"), std::string::npos) << responses[1].error;
}

// Given a producer on lane 0 that writes two tokens for the first member and eight for the second, and a consumer on
//       lane 1 that reads one a step and, in finish(), times itself and notes how many of its steps its lane's timer
//       holds, with profiling on
// When one cohort runs and then another
// Then after each, the caller's timer holds exactly that cohort's steps of both stages, its acceptance records and
//      one timed finish per member; the consumer finished the first member from a lane timer holding some but not all
//      of the cohort's steps, and the second from one holding them all: a member is finished on its lane while its
//      cohort-mate runs, and each lane hands its timings to the caller once, after its last finish
TEST_F(LaneExecutorTest, EveryLaneHandsItsTimingsToTheCallerOnceWhenMembersEndApart)
{
    MultiStageRuntime runtime;
    load(runtime, json{{"count_by_slot", {2, 8}}}, /*consumerLane=*/1, /*width=*/2, json{{"one_per_step", true}});
    trt_edgellm::setProfilingEnabled(true);
    for (int32_t cohort = 0; cohort < 2; ++cohort)
    {
        submit(runtime, 2);
        trt_edgellm::gTimer.reset();

        auto const responses = runtime.run();
        runtime.take();

        ASSERT_EQ(responses.size(), 2U);
        EXPECT_TRUE(responses[0].ok && responses[1].ok) << responses[0].error << responses[1].error;
        auto const consumerSteps = probe().consumerSteps;
        EXPECT_EQ(timedSteps(kProduceStage), std::make_pair(probe().producerSteps, probe().producerSteps));
        EXPECT_EQ(timedSteps(kConsumeStage), std::make_pair(consumerSteps, consumerSteps));
        EXPECT_EQ(static_cast<int64_t>(trt_edgellm::gTimer.getAcceptanceSamples().size()), consumerSteps);
        EXPECT_EQ(timedSteps(kConsumerFinishStage), std::make_pair(int64_t{2}, int64_t{2}));
        EXPECT_GT(probe().stepsTimedAtFinish[0], 0);
        EXPECT_LT(probe().stepsTimedAtFinish[0], consumerSteps);
        EXPECT_EQ(probe().stepsTimedAtFinish[1], consumerSteps);
    }
}

// Given a cohort of two whose producer writes forty tokens for each member, 2 ms apart, without stopping for a cancel
//       itself, and which, finishing a member it has not written all of, ends every member's port at its next step,
//       and a caller that cancels the second member once the consumer on the other lane has its first token
// When the cohort runs
// Then the first member still receives all forty of its tokens, and the producer finishes the second, with kCancelled,
//      once and only after the consumer has finished the first: a member is finished on its lanes early only once
//      every stage of its own is done, since a stage may reach its whole cohort when it finishes a member it still
//      holds
TEST_F(LaneExecutorTest, OnlyAMemberWhoseStagesAreAllDoneIsFinishedEarlyOnItsLanes)
{
    MultiStageRuntime runtime;
    load(runtime, json{{"count", 40}, {"pace_ms", 2}, {"heeds_cancel", false}, {"drains_on_finish", true}},
        /*consumerLane=*/1, /*width=*/2);
    auto const slots = submit(runtime, 2);
    std::thread canceller([&]() {
        auto const giveUp = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (std::chrono::steady_clock::now() < giveUp)
        {
            {
                std::lock_guard<std::mutex> const guard(probe().mutex);
                if (!probe().received[1].empty())
                {
                    break;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        runtime.cancel(*slots[1]);
    });

    auto const responses = runtime.run();
    canceller.join();
    runtime.take();

    ASSERT_EQ(responses.size(), 2U);
    EXPECT_TRUE(responses[0].ok) << responses[0].error;
    EXPECT_EQ(probe().received[0], upTo(40));
    EXPECT_EQ(probe().producerFinishes[1], Strings{"cancelled"});
    EXPECT_GT(indexOf("producer:finish:1"), indexOf("consumer:finish:0"));
}

// Given a cohort of two whose producer writes two tokens for the first member and eight for the second, and whose
//       consumer on another lane, reading one token a step and spending 10 ms on each, cancels the first member in
//       the step that reads its last token, a step it ends with kDone
// When the cohort runs
// Then each stage finishes the first member once, with kCancelled, before the consumer is done with the second; the
//      first reads as cancelled and the second completes: a cancel seen in a member's last step reaches its lanes'
//      finish
TEST_F(LaneExecutorTest, AMemberCancelledInItsLastStepIsFinishedOnItsLanesAsCancelled)
{
    MultiStageRuntime runtime;
    load(runtime, json{{"count_by_slot", {2, 8}}}, /*consumerLane=*/1, /*width=*/2,
        json{{"one_per_step", true}, {"pace_ms", 10}, {"cancel_on_done_slot", 0}});
    submit(runtime, 2);

    auto const responses = runtime.run();
    runtime.take();

    ASSERT_EQ(responses.size(), 2U);
    EXPECT_EQ(probe().producerFinishes[0], Strings{"cancelled"});
    EXPECT_EQ(probe().consumerFinishes[0], Strings{"cancelled"});
    EXPECT_LT(indexOf("producer:finish:0"), indexOf("consumer:done:1"));
    EXPECT_LT(indexOf("consumer:finish:0"), indexOf("consumer:done:1"));
    ASSERT_EQ(responses[0].terminalReasons.size(), 1U);
    EXPECT_EQ(responses[0].terminalReasons[0].second, multiStage::FinishReason::kCancelled);
    EXPECT_TRUE(responses[1].ok) << responses[1].error;
    ASSERT_EQ(responses[1].terminalReasons.size(), 1U);
    EXPECT_EQ(responses[1].terminalReasons[0].second, multiStage::FinishReason::kCompleted);
}

// Given a cohort of two whose producer writes two tokens for the first member and eight for the second, and whose
//       consumer on another lane, reading one token a step and spending 10 ms on each, throws in finish() for the first
// When the cohort runs
// Then that finish runs, once, before the consumer is done with the second member, and fails the first member alone,
//      with "stage 'consumer': finish exploded" and its terminal reading kFailed, while the second completes with all
//      its tokens, as on one lane
TEST_F(LaneExecutorTest, AFinishThrowOnALaneFailsOnlyThatMember)
{
    MultiStageRuntime runtime;
    load(runtime, json{{"count_by_slot", {2, 8}}}, /*consumerLane=*/1, /*width=*/2,
        json{{"one_per_step", true}, {"pace_ms", 10}, {"throw_finish_slot", 0}});
    submit(runtime, 2);

    auto const responses = runtime.run();
    runtime.take();

    ASSERT_EQ(responses.size(), 2U);
    EXPECT_EQ(probe().consumerFinishes[0], Strings{"completed"});
    EXPECT_LT(indexOf("consumer:finish:0"), indexOf("consumer:done:1"));
    EXPECT_FALSE(responses[0].ok);
    EXPECT_EQ(responses[0].error, "stage 'consumer': finish exploded");
    ASSERT_EQ(responses[0].terminalReasons.size(), 1U);
    EXPECT_EQ(responses[0].terminalReasons[0].second, multiStage::FinishReason::kFailed);
    EXPECT_TRUE(responses[1].ok) << responses[1].error;
    EXPECT_EQ(probe().received[1], upTo(8));
}

// Given a cohort of two whose producer writes the first member's two tokens and throws from its third stepCohort()
//       once the consumer on the other lane is in the step that ends that member; whose consumer throws in finish()
//       for the member; and a log that holds the producer's lane, as it records why the member failed, until the
//       consumer has finished the member and stepped again
// When the cohort runs
// Then the consumer finishes the first member once, with kFailed, and its error names the producer's failure and then
//      the consumer's: what finishing a member threw is kept when the cause of its failure is recorded after it
TEST_F(LaneExecutorTest, AFinishFailureIsKeptWhenTheMembersCauseIsRecordedAfterIt)
{
    MultiStageRuntime runtime;
    load(runtime, json{{"count_by_slot", {2, 8}}, {"throw_on_call", 3}, {"throw_after", "consumer:paused:0"}},
        /*consumerLane=*/1, /*width=*/2, json{{"pause_on_done_slot", 0}, {"throw_finish_slot", 0}});
    auto const slots = submit(runtime, 2);

    std::vector<Response> responses;
    bool released = false;
    {
        LogGate const gate("multistage request " + std::to_string(slots[0]->requestId) + ": stage 'producer'",
            "consumer:resume", [](Strings const& events) {
                auto const finished = std::find(events.begin(), events.end(), "consumer:finish:0");
                return std::find(finished, events.end(), "consumer:step") != events.end();
            });
        responses = runtime.run();
        released = gate.released();
    }
    runtime.take();

    ASSERT_TRUE(released);
    ASSERT_EQ(responses.size(), 2U);
    EXPECT_EQ(probe().consumerFinishes[0], Strings{"failed"});
    EXPECT_EQ(responses[0].error, "stage 'producer': stepCohort exploded; stage 'consumer': finish exploded");
}
