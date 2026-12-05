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
#include "common/tensor.h"
#include "kernels/moe/moe_marlin/moeMarlin.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <random>
#include <thread>
#include <vector>

using namespace trt_edgellm;

namespace
{

constexpr int32_t kNumExperts{4};
constexpr int32_t kOutDim{256};
constexpr int32_t kMoeBlockSize{16};
constexpr int32_t kLaunches{2000};

//! A projection's weights and scales. Values only need to be finite: the test is about whether launches run.
struct Weights
{
    explicit Weights(int32_t hiddenSize)
        : weights({kNumExperts, hiddenSize / 16, kOutDim * 2}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32)
        , scales({kNumExperts, 1, kOutDim}, rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF)
    {
        std::mt19937 generator(7);
        std::vector<int32_t> hostWeights(static_cast<size_t>(weights.getShape().volume()));
        for (auto& word : hostWeights)
        {
            word = static_cast<int32_t>(generator());
        }
        std::vector<half> hostScales(static_cast<size_t>(scales.getShape().volume()), __float2half(0.01F));
        CUDA_CHECK(cudaMemcpy(
            weights.rawPointer(), hostWeights.data(), hostWeights.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(
            scales.rawPointer(), hostScales.data(), hostScales.size() * sizeof(half), cudaMemcpyHostToDevice));
    }

    rt::Tensor weights;
    rt::Tensor scales;
};

//! One routed problem of numTokens tokens, top-1, token t on expert t % kNumExperts, on its own stream.
struct Problem
{
    Problem(int32_t numTokens, int32_t hiddenSize)
        : projection(hiddenSize)
        , input({numTokens, hiddenSize}, rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF)
        , output({numTokens, kOutDim}, rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF)
    {
        std::vector<int32_t> sortedIds;
        std::vector<int32_t> blockExperts;
        for (int32_t expert = 0; expert < kNumExperts; ++expert)
        {
            size_t const start = sortedIds.size();
            for (int32_t token = expert; token < numTokens; token += kNumExperts)
            {
                sortedIds.push_back(token);
            }
            while ((sortedIds.size() - start) % kMoeBlockSize != 0)
            {
                sortedIds.push_back(numTokens);
            }
            blockExperts.insert(blockExperts.end(), (sortedIds.size() - start) / kMoeBlockSize, expert);
        }
        auto const padded = static_cast<int64_t>(sortedIds.size());
        sortedTokenIds = rt::Tensor({padded}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);
        expertIds = rt::Tensor(
            {static_cast<int64_t>(blockExperts.size())}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);
        numTokensPostPadded = rt::Tensor({1}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);
        topkWeights = rt::Tensor({padded}, rt::DeviceType::kGPU, trt_edgellm::DataType::kFLOAT);
        int32_t sms = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        workspace = rt::Tensor({kernel::getMoeMarlinWorkspaceSize(padded, kOutDim, kMoeBlockSize, sms)},
            rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);

        std::vector<half> hostInput(static_cast<size_t>(input.getShape().volume()), __float2half(0.5F));
        std::vector<float> hostWeights(static_cast<size_t>(padded), 1.0F);
        auto const paddedCount = static_cast<int32_t>(padded);
        CUDA_CHECK(
            cudaMemcpy(input.rawPointer(), hostInput.data(), hostInput.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(
            sortedTokenIds.rawPointer(), sortedIds.data(), sortedIds.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(expertIds.rawPointer(), blockExperts.data(), blockExperts.size() * sizeof(int32_t),
            cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(numTokensPostPadded.rawPointer(), &paddedCount, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(
            topkWeights.rawPointer(), hostWeights.data(), hostWeights.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }

    ~Problem()
    {
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
    }

    //! Launches the GEMM kLaunches times; returns how many launches the runtime refused.
    int32_t launchRepeatedly(std::atomic<bool> const& go)
    {
        CUDA_CHECK(cudaSetDevice(0));
        while (!go.load())
        {
        }
        int32_t refused = 0;
        for (int32_t launch = 0; launch < kLaunches; ++launch)
        {
            kernel::moeAwqW4A16MarlinGemm(input, output, projection.weights, projection.scales, sortedTokenIds,
                expertIds, numTokensPostPadded, topkWeights, workspace, kMoeBlockSize, /*topK=*/1,
                /*mulTopkWeights=*/false, stream);
            refused += cudaGetLastError() != cudaSuccess ? 1 : 0;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return refused;
    }

    Weights projection;
    rt::Tensor input;
    rt::Tensor output;
    rt::Tensor sortedTokenIds;
    rt::Tensor expertIds;
    rt::Tensor numTokensPostPadded;
    rt::Tensor topkWeights;
    rt::Tensor workspace;
    cudaStream_t stream{};
};

} // namespace

// Given two projections that run the same Marlin kernel, one token over K=64 at one block per SM and forty tokens over
// K=256 at two, so their launches ask for different amounts of shared memory
// When two threads launch them on their own streams at the same time, over and over
// Then the runtime refuses none of the launches: one thread lowering the kernel's shared-memory limit for its own
// launch must not leave the other launching above it
TEST(MoeMarlinConcurrentLaunchTest, LaunchesSizedDifferentlyRunSideBySide)
{
    Problem single(1, 64);
    Problem batch(40, 256);
    std::atomic<bool> go{false};
    int32_t singleRefused = -1;
    int32_t batchRefused = -1;

    std::thread first([&]() { singleRefused = single.launchRepeatedly(go); });
    std::thread second([&]() { batchRefused = batch.launchRepeatedly(go); });
    go = true;
    first.join();
    second.join();

    EXPECT_EQ(singleRefused, 0);
    EXPECT_EQ(batchRefused, 0);
}
