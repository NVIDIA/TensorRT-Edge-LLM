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

#include "common/checkMacros.h"
#include "runtime/multiStage/chunkStream.h"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

using namespace trt_edgellm::rt::multiStage;

namespace
{

constexpr int32_t kElements = 4096;
//! Long enough that a copy not ordered after the delay would run before the write.
constexpr int32_t kDelayNanoseconds = 50000000;

__global__ void delayKernel(int32_t nanoseconds)
{
    for (int32_t slept = 0; slept < nanoseconds; slept += 1000)
    {
        __nanosleep(1000);
    }
}

__global__ void fillKernel(int32_t* data, int32_t value, int32_t count)
{
    int32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
    {
        data[i] = value;
    }
}

void fill(int32_t* data, int32_t value, cudaStream_t stream)
{
    constexpr int32_t kThreads = 256;
    fillKernel<<<(kElements + kThreads - 1) / kThreads, kThreads, 0, stream>>>(data, value, kElements);
}

class DeviceHandoffTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        CUDA_CHECK(cudaStreamCreateWithFlags(&mProducer, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&mConsumer, cudaStreamNonBlocking));
        CUDA_CHECK(cudaMalloc(&mWindow, kElements * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&mCopy, kElements * sizeof(int32_t)));
        fill(mWindow, 0, mProducer);
        fill(mCopy, -1, mProducer);
        CUDA_CHECK(cudaStreamSynchronize(mProducer));
    }

    void TearDown() override
    {
        CUDA_CHECK(cudaStreamSynchronize(mProducer));
        CUDA_CHECK(cudaStreamSynchronize(mConsumer));
        CUDA_CHECK(cudaFree(mWindow));
        CUDA_CHECK(cudaFree(mCopy));
        CUDA_CHECK(cudaStreamDestroy(mProducer));
        CUDA_CHECK(cudaStreamDestroy(mConsumer));
    }

    //! Every element of the consumer's copy, read after both streams are idle.
    std::vector<int32_t> copied()
    {
        CUDA_CHECK(cudaStreamSynchronize(mProducer));
        CUDA_CHECK(cudaStreamSynchronize(mConsumer));
        std::vector<int32_t> host(kElements);
        CUDA_CHECK(cudaMemcpy(host.data(), mCopy, kElements * sizeof(int32_t), cudaMemcpyDeviceToHost));
        return host;
    }

    cudaStream_t mProducer{};
    cudaStream_t mConsumer{};
    int32_t* mWindow{};
    int32_t* mCopy{};
};

int32_t countEqual(std::vector<int32_t> const& values, int32_t expected)
{
    int32_t count = 0;
    for (auto const v : values)
    {
        count += v == expected ? 1 : 0;
    }
    return count;
}

} // namespace

// Given a producer stream that writes the window only after a long delay,
// When a consumer on another stream acquires the window and copies it,
// Then the copy holds the producer's values rather than what the window held before.
TEST_F(DeviceHandoffTest, AConsumerOnAnotherStreamReadsTheProducersFinalWrites)
{
    constexpr uint64_t kEpoch = 1;
    constexpr int32_t kValue = 7;
    DeviceHandoff handoff;

    delayKernel<<<1, 1, 0, mProducer>>>(kDelayNanoseconds);
    fill(mWindow, kValue, mProducer);
    handoff.publish(mProducer, kEpoch);

    ASSERT_TRUE(handoff.acquire(mConsumer, kEpoch));
    CUDA_CHECK(cudaMemcpyAsync(mCopy, mWindow, kElements * sizeof(int32_t), cudaMemcpyDeviceToDevice, mConsumer));

    EXPECT_EQ(countEqual(copied(), kValue), kElements);
}

// Given a window published for one request,
// When the consumer of the next request asks for it,
// Then it is told the window is not ready, instead of ordering itself after another request's writes.
TEST_F(DeviceHandoffTest, AConsumerDoesNotTakeAnotherRequestsWindow)
{
    DeviceHandoff handoff;
    handoff.publish(mProducer, 1);

    EXPECT_FALSE(handoff.acquire(mConsumer, 2));
    EXPECT_TRUE(handoff.acquire(mConsumer, 1));
}

// Given a consumer whose read of the window is delayed on its own stream,
// When the producer awaits that read and then rewrites the window for the next request,
// Then the consumer read the first request's values, not the rewrite.
TEST_F(DeviceHandoffTest, AProducerWaitsForTheConsumersReadBeforeRewriting)
{
    constexpr uint64_t kFirst = 1;
    constexpr int32_t kFirstValue = 7;
    constexpr int32_t kSecondValue = 9;
    DeviceHandoff handoff;

    fill(mWindow, kFirstValue, mProducer);
    handoff.publish(mProducer, kFirst);
    ASSERT_TRUE(handoff.acquire(mConsumer, kFirst));
    delayKernel<<<1, 1, 0, mConsumer>>>(kDelayNanoseconds);
    CUDA_CHECK(cudaMemcpyAsync(mCopy, mWindow, kElements * sizeof(int32_t), cudaMemcpyDeviceToDevice, mConsumer));
    handoff.release(mConsumer, kFirst);

    handoff.awaitRelease(mProducer, kFirst);
    fill(mWindow, kSecondValue, mProducer);

    EXPECT_EQ(countEqual(copied(), kFirstValue), kElements);
}
