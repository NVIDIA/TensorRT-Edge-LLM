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

#include "common/checkMacros.h"
#include "profiling/timer.h"

#include <cuda_runtime_api.h>
#include <stdexcept>
#include <string>
#include <utility>

namespace trt_edgellm
{
namespace rt
{
namespace multiStage
{

LaneWorker::LaneWorker(int32_t device)
    : mDevice(device)
    , mTimer(std::make_shared<timer::Timer>())
{
    mThread = std::thread([this]() { loop(); });
}

LaneWorker::~LaneWorker()
{
    {
        std::lock_guard<std::mutex> const guard(mMutex);
        mStop = true;
    }
    mCondition.notify_all();
    if (mThread.joinable())
    {
        mThread.join();
    }
}

void LaneWorker::launch(std::function<void()> job, bool profiling)
{
    {
        std::lock_guard<std::mutex> const guard(mMutex);
        ELLM_CHECK(mDone && !mBusy.load(std::memory_order_relaxed), "a lane runs one job at a time");
        mJob = std::move(job);
        mProfiling = profiling;
        mDone = false;
        mError = nullptr;
        mBusy.store(true, std::memory_order_release);
    }
    mCondition.notify_all();
}

bool LaneWorker::waitFor(std::chrono::milliseconds timeout)
{
    std::unique_lock<std::mutex> lock(mMutex);
    return mCondition.wait_for(lock, timeout, [this]() { return mDone; });
}

void LaneWorker::join()
{
    std::exception_ptr error;
    {
        std::unique_lock<std::mutex> lock(mMutex);
        mCondition.wait(lock, [this]() { return mDone; });
        error = std::exchange(mError, nullptr);
    }
    if (error != nullptr)
    {
        std::rethrow_exception(error);
    }
}

void LaneWorker::loop()
{
    // cudaFree(nullptr) makes the primary context current on toolkits where cudaSetDevice alone
    // does not; driver-API callers on this thread (CuTe DSL wrappers, JIT loaders) need it.
    std::exception_ptr bootError;
    if (cudaSetDevice(mDevice) != cudaSuccess || cudaFree(nullptr) != cudaSuccess)
    {
        bootError = std::make_exception_ptr(
            std::runtime_error("lane thread could not bind device " + std::to_string(mDevice)));
    }
    gTimer.select(mTimer);

    std::unique_lock<std::mutex> lock(mMutex);
    while (true)
    {
        mCondition.wait(lock, [this]() { return mStop || mJob != nullptr; });
        if (mJob == nullptr)
        {
            break;
        }
        std::function<void()> job = std::exchange(mJob, nullptr);
        bool const profiling = mProfiling;
        lock.unlock();

        std::exception_ptr error = bootError;
        if (error == nullptr)
        {
            setProfilingEnabled(profiling);
            try
            {
                job();
            }
            catch (...)
            {
                error = std::current_exception();
            }
        }

        lock.lock();
        mError = error;
        mDone = true;
        mBusy.store(false, std::memory_order_release);
        mCondition.notify_all();
    }
}

StallWatch::StallWatch(std::vector<LaneWorker const*> lanes)
    : mLanes(std::move(lanes))
    , mProgress(mLanes.size(), 0)
{
}

void StallWatch::reset() noexcept
{
    mWatching = false;
}

bool StallWatch::sample(std::chrono::milliseconds grace, std::chrono::steady_clock::time_point now)
{
    bool anyBusy = false;
    for (auto const* lane : mLanes)
    {
        if (lane->busy())
        {
            anyBusy = true;
            if (!lane->parked())
            {
                mWatching = false;
                return false;
            }
        }
    }
    if (!anyBusy)
    {
        mWatching = false;
        return false;
    }
    bool moved = !mWatching;
    for (size_t index = 0; index < mLanes.size(); ++index)
    {
        auto const progress = mLanes[index]->progress();
        moved = moved || progress != mProgress[index];
        mProgress[index] = progress;
    }
    if (moved)
    {
        mWatching = true;
        mSince = now;
        return false;
    }
    return now - mSince >= grace;
}

} // namespace multiStage
} // namespace rt
} // namespace trt_edgellm
