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

#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "common/checkMacros.h"
#include "common/cudaUtils.h"
#include "common/tensor.h"
#include "kernels/moe/moe_marlin/moeMarlin.h"

using namespace trt_edgellm;

namespace
{

//! Blocks that keep their shared memory until the host sets *release. counter counts the blocks that started.
__global__ void holdSharedMemoryKernel(int* counter, int const* release)
{
    extern __shared__ int sHeld[];
    if (threadIdx.x == 0)
    {
        sHeld[0] = 1;
        atomicAdd(counter, sHeld[0]);
        int state = 0;
        do
        {
            asm volatile("ld.global.acquire.gpu.b32 %0, [%1];\n" : "=r"(state) : "l"(release));
        } while (state == 0);
    }
}

bool waitFor(cudaStream_t stream, std::chrono::milliseconds limit)
{
    auto const start = std::chrono::steady_clock::now();
    while (cudaStreamQuery(stream) != cudaSuccess)
    {
        if (std::chrono::steady_clock::now() - start > limit)
        {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

//! Occupies the shared memory of every SM but one, so that only a handful of blocks of any other kernel that needs
//! shared memory can be resident at a time. The holder's own blocks stay until release().
class AllButOneSmHolder
{
public:
    AllButOneSmHolder()
    {
        int32_t sms = 0;
        int32_t sharedPerBlock = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        CUDA_CHECK(cudaDeviceGetAttribute(&sharedPerBlock, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
        mBlocks = sms - 1;
        CUDA_CHECK(cudaStreamCreateWithFlags(&mStream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&mCopyStream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaMalloc(&mFlags, 2 * sizeof(int32_t)));
        CUDA_CHECK(cudaMallocHost(&mHost, 2 * sizeof(int32_t)));
        write(0, 0);
        write(1, 0);
        // A block that takes the per-block maximum leaves no room for a second one on its SM.
        CUDA_CHECK(
            cudaFuncSetAttribute(holdSharedMemoryKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sharedPerBlock));
        holdSharedMemoryKernel<<<mBlocks, 32, sharedPerBlock, mStream>>>(mFlags, mFlags + 1);
        CUDA_CHECK(cudaGetLastError());
    }

    ~AllButOneSmHolder()
    {
        release();
        cudaStreamDestroy(mStream);
        cudaStreamDestroy(mCopyStream);
        cudaFree(mFlags);
        cudaFreeHost(mHost);
    }

    //! Whether every holder block is resident.
    bool inPlace()
    {
        auto const start = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - start < std::chrono::seconds(5))
        {
            CUDA_CHECK(cudaMemcpyAsync(mHost, mFlags, sizeof(int32_t), cudaMemcpyDeviceToHost, mCopyStream));
            CUDA_CHECK(cudaStreamSynchronize(mCopyStream));
            if (mHost[0] == mBlocks)
            {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return false;
    }

    void release()
    {
        write(1, 1);
        cudaStreamSynchronize(mStream);
    }

private:
    // The copy engine keeps working while the SMs are held, a kernel-based memset would queue behind them.
    void write(int32_t index, int32_t value)
    {
        mHost[index] = value;
        CUDA_CHECK(
            cudaMemcpyAsync(mFlags + index, mHost + index, sizeof(int32_t), cudaMemcpyHostToDevice, mCopyStream));
        CUDA_CHECK(cudaStreamSynchronize(mCopyStream));
    }

    int32_t mBlocks{0};
    int32_t* mFlags{nullptr};
    int32_t* mHost{nullptr};
    cudaStream_t mStream{};
    cudaStream_t mCopyStream{};
};

//! A dense NVFP4 projection laid out as the dense GEMM plugin lays it out: one expert, top-1, identity routing.
//! Values only need to be finite: the test is about whether the launch finishes.
struct DenseProjection
{
    DenseProjection(int32_t numTokens, int32_t hiddenSize, int32_t outDim)
        : moeBlockSize(numTokens == 1 ? 8 : 32)
        , weights({1, hiddenSize / 16, outDim * 2}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32)
        , blockScales({1, hiddenSize / 16, outDim}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT8)
        , globalScale({1}, rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF)
        , input({numTokens, hiddenSize}, rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF)
        , output({numTokens, outDim}, rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF)
    {
        int64_t const padded = (numTokens + moeBlockSize - 1) / moeBlockSize * moeBlockSize;
        std::vector<int32_t> sortedIds(static_cast<size_t>(padded), numTokens);
        for (int32_t token = 0; token < numTokens; ++token)
        {
            sortedIds.at(static_cast<size_t>(token)) = token;
        }
        std::vector<int32_t> const blockExperts(static_cast<size_t>(padded / moeBlockSize), 0);
        std::vector<float> const routingWeights(static_cast<size_t>(padded), 1.0F);
        int32_t const paddedCount = static_cast<int32_t>(padded);

        sortedTokenIds = rt::Tensor({padded}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);
        expertIds = rt::Tensor({padded / moeBlockSize}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);
        numTokensPostPadded = rt::Tensor({1}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);
        topkWeights = rt::Tensor({padded}, rt::DeviceType::kGPU, trt_edgellm::DataType::kFLOAT);
        int32_t sms = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        workspace = rt::Tensor({kernel::getMoeMarlinWorkspaceSize(padded, outDim, moeBlockSize, sms)},
            rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);

        // 0x28 is the E4M3 encoding of 0.25.
        CUDA_CHECK(cudaMemset(weights.rawPointer(), 0x35, static_cast<size_t>(weights.getShape().volume()) * 4));
        CUDA_CHECK(cudaMemset(blockScales.rawPointer(), 0x28, static_cast<size_t>(blockScales.getShape().volume())));
        half const hostGlobalScale = __float2half(1.0F);
        std::vector<half> const hostInput(static_cast<size_t>(input.getShape().volume()), __float2half(0.5F));
        CUDA_CHECK(cudaMemcpy(globalScale.rawPointer(), &hostGlobalScale, sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(
            cudaMemcpy(input.rawPointer(), hostInput.data(), hostInput.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(
            sortedTokenIds.rawPointer(), sortedIds.data(), sortedIds.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(expertIds.rawPointer(), blockExperts.data(), blockExperts.size() * sizeof(int32_t),
            cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(numTokensPostPadded.rawPointer(), &paddedCount, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(topkWeights.rawPointer(), routingWeights.data(), routingWeights.size() * sizeof(float),
            cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }

    ~DenseProjection()
    {
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
    }

    void launch()
    {
        kernel::moeNvfp4A16MarlinGemm(input, output, weights, blockScales, globalScale, sortedTokenIds, expertIds,
            numTokensPostPadded, topkWeights, workspace, moeBlockSize, /*topK=*/1, /*mulTopkWeights=*/false, stream);
    }

    int32_t moeBlockSize;
    rt::Tensor weights;
    rt::Tensor blockScales;
    rt::Tensor globalScale;
    rt::Tensor input;
    rt::Tensor output;
    rt::Tensor sortedTokenIds;
    rt::Tensor expertIds;
    rt::Tensor numTokensPostPadded;
    rt::Tensor topkWeights;
    rt::Tensor workspace;
    cudaStream_t stream{};
};

bool isSupportedSm()
{
    int32_t const sm = getSMVersion();
    return sm == 110 || sm == 120 || sm == 121;
}

//! Rows, input features and output features of a dense projection.
struct ProjectionShape
{
    int32_t rows;
    int32_t inFeatures;
    int32_t outFeatures;
};

class MoeMarlinUnsplitLaunchTest : public testing::TestWithParam<ProjectionShape>
{
};

} // namespace

// Given a dense NVFP4 projection with at most 1024 output and 4096 input features, and another kernel that holds the
// shared memory of every SM but one, so that only a few Marlin blocks can be resident at a time
// When the projection is launched on its own stream
// Then it finishes while the other kernel still holds the device: no block of it waits for a block that is not resident
TEST_P(MoeMarlinUnsplitLaunchTest, ShortColumnProjectionFinishesWhileMostOfTheDeviceIsHeld)
{
    if (!isSupportedSm())
    {
        GTEST_SKIP() << "NVFP4 A16 Marlin dense projection is exercised on SM110 and SM12x only";
    }
    ProjectionShape const shape = GetParam();
    DenseProjection projection(shape.rows, shape.inFeatures, shape.outFeatures);
    // The first launch of a kernel loads it, which does not complete while the device is held.
    projection.launch();
    CUDA_CHECK(cudaStreamSynchronize(projection.stream));
    AllButOneSmHolder holder;
    ASSERT_TRUE(holder.inPlace());

    projection.launch();
    bool const finishedWhileHeld = waitFor(projection.stream, std::chrono::seconds(5));
    holder.release();

    EXPECT_TRUE(finishedWhileHeld);
}

INSTANTIATE_TEST_SUITE_P(ShortColumns, MoeMarlinUnsplitLaunchTest,
    testing::Values(ProjectionShape{1, 4096, 1024}, ProjectionShape{56, 4096, 1024}));
