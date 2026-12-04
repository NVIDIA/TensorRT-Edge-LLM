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

#include "common/checkMacros.h"
#include "runtime/multiStage/laneSignal.h"

#include <string>

namespace trt_edgellm
{
namespace rt
{
namespace multiStage
{
namespace
{

constexpr int32_t kEndBits = 8;
constexpr uint64_t kEndMask = (uint64_t{1} << kEndBits) - 1;

uint64_t pack(int64_t count, StreamEnd end)
{
    return (static_cast<uint64_t>(count) << kEndBits) | static_cast<uint64_t>(end);
}

int64_t countOf(uint64_t state)
{
    return static_cast<int64_t>(state >> kEndBits);
}

StreamEnd endOf(uint64_t state)
{
    return static_cast<StreamEnd>(state & kEndMask);
}

} // namespace

char const* toString(StreamEnd v)
{
    switch (v)
    {
    case StreamEnd::kOpen: return "open";
    case StreamEnd::kCompleted: return "completed";
    case StreamEnd::kMaxLength: return "max_length";
    case StreamEnd::kCancelled: return "cancelled";
    case StreamEnd::kFailed: return "failed";
    }
    return "unknown";
}

void ChunkStream::bind(void const* data, int64_t capacity, LaneSignal* consumer) noexcept
{
    mData = data;
    mCapacity = capacity;
    mConsumer = consumer;
    mState.store(0, std::memory_order_relaxed);
}

void ChunkStream::rearm() noexcept
{
    mState.store(0, std::memory_order_relaxed);
}

void ChunkStream::publish(int64_t count)
{
    uint64_t expected = mState.load(std::memory_order_relaxed);
    while (true)
    {
        ELLM_CHECK(endOf(expected) == StreamEnd::kOpen,
            std::string("chunk stream published after it ended (") + toString(endOf(expected)) + ")");
        ELLM_CHECK(count >= countOf(expected) && count <= mCapacity,
            "chunk stream count " + std::to_string(count) + " is outside [" + std::to_string(countOf(expected)) + ", "
                + std::to_string(mCapacity) + "]");
        if (count == countOf(expected))
        {
            return;
        }
        if (mState.compare_exchange_weak(
                expected, pack(count, StreamEnd::kOpen), std::memory_order_release, std::memory_order_relaxed))
        {
            break;
        }
    }
    if (mConsumer != nullptr)
    {
        mConsumer->notify();
    }
}

void ChunkStream::close(StreamEnd end, int64_t finalCount)
{
    ELLM_CHECK(end != StreamEnd::kOpen, "a chunk stream cannot be closed as open");
    uint64_t expected = mState.load(std::memory_order_relaxed);
    while (true)
    {
        if (endOf(expected) != StreamEnd::kOpen)
        {
            return;
        }
        int64_t const count = finalCount == kKeepCount ? countOf(expected) : finalCount;
        ELLM_CHECK(count >= countOf(expected) && count <= mCapacity,
            "chunk stream final count " + std::to_string(count) + " is outside [" + std::to_string(countOf(expected))
                + ", " + std::to_string(mCapacity) + "]");
        if (mState.compare_exchange_weak(
                expected, pack(count, end), std::memory_order_release, std::memory_order_relaxed))
        {
            break;
        }
    }
    if (mConsumer != nullptr)
    {
        mConsumer->notify();
    }
}

ChunkStream::View ChunkStream::view() const noexcept
{
    uint64_t const state = mState.load(std::memory_order_acquire);
    return View{mData, countOf(state), endOf(state)};
}

DeviceHandoff::DeviceHandoff()
{
    CUDA_CHECK(cudaEventCreateWithFlags(&mReady, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&mReleased, cudaEventDisableTiming));
}

DeviceHandoff::~DeviceHandoff()
{
    cudaEventDestroy(mReady);
    cudaEventDestroy(mReleased);
}

void DeviceHandoff::bind(LaneSignal* consumer) noexcept
{
    mConsumer = consumer;
}

void DeviceHandoff::publish(cudaStream_t producer, uint64_t epoch)
{
    ELLM_CHECK(epoch != 0, "device handoff epoch 0 is reserved");
    CUDA_CHECK(cudaEventRecord(mReady, producer));
    mReadyEpoch.store(epoch, std::memory_order_release);
    if (mConsumer != nullptr)
    {
        mConsumer->notify();
    }
}

bool DeviceHandoff::acquire(cudaStream_t consumer, uint64_t epoch)
{
    if (mReadyEpoch.load(std::memory_order_acquire) != epoch)
    {
        return false;
    }
    CUDA_CHECK(cudaStreamWaitEvent(consumer, mReady, 0));
    return true;
}

void DeviceHandoff::release(cudaStream_t consumer, uint64_t epoch)
{
    CUDA_CHECK(cudaEventRecord(mReleased, consumer));
    mReleasedEpoch.store(epoch, std::memory_order_release);
}

void DeviceHandoff::awaitRelease(cudaStream_t producer, uint64_t epoch)
{
    if (mReleasedEpoch.load(std::memory_order_acquire) == epoch)
    {
        CUDA_CHECK(cudaStreamWaitEvent(producer, mReleased, 0));
    }
}

} // namespace multiStage
} // namespace rt
} // namespace trt_edgellm
