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

#pragma once

#include "runtime/multiStage/laneSignal.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace trt_edgellm
{
namespace timer
{
class Timer;
} // namespace timer

namespace rt
{
namespace multiStage
{

/*!
 * @brief The host thread of one stream lane.
 *
 * A lane's stages synchronize their own stream between steps, so lanes overlap on the GPU only
 * when each has a thread of its own. The thread lives from load to teardown and runs one job per
 * request; profiling state is thread-local, so the lane owns a Timer and takes the caller's
 * profiling flag with every job.
 */
class LaneWorker
{
public:
    explicit LaneWorker(int32_t device);
    ~LaneWorker();

    LaneWorker(LaneWorker const&) = delete;
    LaneWorker& operator=(LaneWorker const&) = delete;

    //! Run job on the lane thread. One job at a time.
    void launch(std::function<void()> job, bool profiling);

    //! True once the launched job has returned, waiting up to timeout for it.
    bool waitFor(std::chrono::milliseconds timeout);

    //! Wait for the launched job and rethrow what it threw.
    void join();

    //! Park the lane thread until ready() holds or the timeout passes. Only the lane thread parks.
    template <typename Predicate>
    bool park(Predicate ready, std::chrono::milliseconds timeout)
    {
        mParked.store(true, std::memory_order_release);
        bool const satisfied = mSignal.waitFor(ready, timeout);
        mParked.store(false, std::memory_order_release);
        if (satisfied)
        {
            noteProgress();
        }
        return satisfied;
    }

    //! The lane's work moved forward; a stall check that sees the count change knows it is alive.
    void noteProgress() noexcept
    {
        mProgress.fetch_add(1, std::memory_order_relaxed);
    }

    LaneSignal& signal() noexcept
    {
        return mSignal;
    }

    std::shared_ptr<timer::Timer> const& laneTimer() const noexcept
    {
        return mTimer;
    }

    bool busy() const noexcept
    {
        return mBusy.load(std::memory_order_acquire);
    }

    bool parked() const noexcept
    {
        return mParked.load(std::memory_order_acquire);
    }

    uint64_t progress() const noexcept
    {
        return mProgress.load(std::memory_order_relaxed);
    }

private:
    void loop();

    int32_t mDevice{0};
    std::shared_ptr<timer::Timer> mTimer;
    LaneSignal mSignal;
    std::mutex mMutex;
    std::condition_variable mCondition;
    std::function<void()> mJob;
    bool mProfiling{false};
    bool mStop{false};
    bool mDone{true};
    std::exception_ptr mError;
    std::atomic<bool> mBusy{false};
    std::atomic<bool> mParked{false};
    std::atomic<uint64_t> mProgress{0};
    std::thread mThread;
};

/*!
 * @brief Tells the coordinator when every busy lane has stayed parked, with no progress, for a grace period.
 *
 * Lanes park only on host conditions another lane satisfies, and the graph has no cycles, so every
 * busy lane parked with nothing moving means a producer ended without closing what its consumer
 * waits on. A lane inside a step is not parked, so a slow step is never mistaken for a stall.
 */
class StallWatch
{
public:
    explicit StallWatch(std::vector<LaneWorker const*> lanes);

    //! Forget what earlier samples saw.
    void reset() noexcept;

    //! Look at the lanes without waiting. True once every sample over the last @p grace up to
    //! @p now found every busy lane parked and none of them moving.
    bool sample(std::chrono::milliseconds grace, std::chrono::steady_clock::time_point now);

private:
    std::vector<LaneWorker const*> mLanes;
    std::vector<uint64_t> mProgress;
    bool mWatching{false};
    std::chrono::steady_clock::time_point mSince{};
};

} // namespace multiStage
} // namespace rt
} // namespace trt_edgellm
