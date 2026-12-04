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

#include <chrono>
#include <condition_variable>
#include <mutex>

namespace trt_edgellm
{
namespace rt
{
namespace multiStage
{

//! Wakes a lane thread parked on its inputs.
//!
//! The state a waiter checks lives in atomics owned by whoever calls notify(). notify() passes
//! through the mutex before signalling, so a waiter that has checked its predicate and not yet
//! started waiting cannot miss the change.
class LaneSignal
{
public:
    void notify()
    {
        {
            std::lock_guard<std::mutex> const guard(mMutex);
        }
        mCondition.notify_all();
    }

    //! False when the timeout elapses with the predicate still unmet.
    template <typename Predicate>
    bool waitFor(Predicate ready, std::chrono::milliseconds timeout)
    {
        std::unique_lock<std::mutex> lock(mMutex);
        return mCondition.wait_for(lock, timeout, ready);
    }

private:
    std::mutex mMutex;
    std::condition_variable mCondition;
};

} // namespace multiStage
} // namespace rt
} // namespace trt_edgellm
