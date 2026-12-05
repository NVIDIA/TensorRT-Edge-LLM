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

#include <atomic>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace trt_edgellm
{
namespace rt
{
namespace multiStage
{

class LaneSignal;

//! How a stream ended. Only kOpen admits more elements.
enum class StreamEnd : uint8_t
{
    kOpen = 0,
    kCompleted,
    kMaxLength,
    kCancelled,
    kFailed,
};

char const* toString(StreamEnd v);

/*!
 * @brief One producer's append-only output, read on another lane.
 *
 * The producer owns the storage: it is sized at init and never moves, so publishing only
 * advances a count. Count and end share one atomic word, so a reader that sees an end also
 * sees the final count.
 */
class ChunkStream
{
public:
    //! close() keeps the published count.
    static constexpr int64_t kKeepCount = -1;

    struct View
    {
        void const* data{nullptr};
        int64_t count{0};
        StreamEnd end{StreamEnd::kOpen};
    };

    //! Once, at load: where the producer writes, how many elements fit, and the lane to wake.
    void bind(void const* data, int64_t capacity, LaneSignal* consumer) noexcept;

    //! Between requests, with no lane running.
    void rearm() noexcept;

    //! Producer: elements [0, count) are written and will not change.
    void publish(int64_t count);

    //! No element follows. The first end wins, so a coordinator closing a dead producer's stream
    //! and the producer closing it itself cannot disagree.
    void close(StreamEnd end, int64_t finalCount = kKeepCount);

    View view() const noexcept;

    int64_t capacity() const noexcept
    {
        return mCapacity;
    }

private:
    std::atomic<uint64_t> mState{0};
    void const* mData{nullptr};
    int64_t mCapacity{0};
    LaneSignal* mConsumer{nullptr};
};

/*!
 * @brief A device window written once per request on the producer's stream, read on the consumer's.
 *
 * cudaStreamWaitEvent orders the waiter after the most recent record at the time of the call, and
 * a reused event may hold another request's record. Every record is therefore tagged with the
 * request's epoch, and a consumer orders itself only after its own. Publishing a later epoch must
 * not begin until every consumer of the current one has acquired it or left the request.
 */
class DeviceHandoff
{
public:
    DeviceHandoff();
    ~DeviceHandoff();

    DeviceHandoff(DeviceHandoff const&) = delete;
    DeviceHandoff& operator=(DeviceHandoff const&) = delete;

    //! Once, at load: the lane to wake when the window is published.
    void bind(LaneSignal* consumer) noexcept;

    //! Producer, after the writes are enqueued on its stream. Epoch 0 is reserved.
    void publish(cudaStream_t producer, uint64_t epoch);

    //! Consumer: false until the window for epoch is published; then its stream waits for the writes.
    bool acquire(cudaStream_t consumer, uint64_t epoch);

    //! Consumer, after its last read is enqueued.
    void release(cudaStream_t consumer, uint64_t epoch);

    //! Producer, before rewriting the window: waits for the consumer's reads of epoch, if it released.
    void awaitRelease(cudaStream_t producer, uint64_t epoch);

private:
    cudaEvent_t mReady{nullptr};
    cudaEvent_t mReleased{nullptr};
    std::atomic<uint64_t> mReadyEpoch{0};
    std::atomic<uint64_t> mReleasedEpoch{0};
    LaneSignal* mConsumer{nullptr};
};

} // namespace multiStage
} // namespace rt
} // namespace trt_edgellm
