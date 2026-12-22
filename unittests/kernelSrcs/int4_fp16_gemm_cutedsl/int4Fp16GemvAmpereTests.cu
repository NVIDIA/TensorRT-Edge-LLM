/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "common/cudaUtils.h"
#include "kernels/int4GroupwiseGemmKernels/int4GemvAmpereKernels.h"
#include "kernels/weightsTransform/int4/groupwiseGemm/v2/int4CuteDslRepack.h"
#include "testUtils.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <cuda_fp16.h>
#include <gtest/gtest.h>
#include <random>
#include <vector>

namespace
{
using namespace trt_edgellm::kernel;
using Variant = Int4GemvAmpereVariant;
constexpr int kTail = 128;
constexpr int kSmCount = 16;
struct Shape
{
    int N;
    int K;
};
constexpr Shape kShapes[] = {{6144, 2048}, {2048, 6144}, {2048, 2048}, {4096, 2048}, {512, 2048}};

// Given different SM counts and widths, when choosing the M=1 backend,
// then TC starts at the first width meeting both CTA supply thresholds.
TEST(Int4Fp16GemvAmpere, SelectVariantBoundary)
{
    for (int sms : {8, 16, 32})
    {
        int const firstTc = sms == 8 ? 1009 : sms == 16 ? 2033 : 4081;
        for (int width = firstTc - 112; width <= firstTc + 15; ++width)
        {
            EXPECT_EQ(
                selectInt4GemvAmpereVariant(width, sms), width < firstTc ? Variant::kCudaCoreW8Cs : Variant::kTc128W4)
                << width;
        }
    }
    for (auto shape : kShapes)
    {
        EXPECT_EQ(selectInt4GemvAmpereVariant(shape.N, kSmCount),
            shape.N == 512 ? Variant::kCudaCoreW8Cs : Variant::kTc128W4);
    }
}

// Given invalid dimensions, alignments, pointers or a fragment row overflow,
// when submitting a GEMV, then it returns -1 without recording any device work.
TEST(Int4Fp16GemvAmpere, RejectsInvalidInputs)
{
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    auto cleanup = Defer([&] { cudaStreamDestroy(stream); });
    alignas(16) uint8_t data[32]{};
    auto reject = [&](int N, int K, int sms, int badIndex = -1, int offset = 0) {
        void* args[] = {data, data, data, data};
        if (badIndex >= 0)
        {
            args[badIndex] = offset ? data + offset : nullptr;
        }
        cudaGraph_t graph{};
        ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
        int const status = launchInt4GemvAmpereM1(args[0], args[1], args[2], args[3], N, K, sms, stream);
        ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
        auto graphGuard = Defer([&] { cudaGraphDestroy(graph); });
        size_t nodes{};
        ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &nodes), cudaSuccess);
        EXPECT_EQ(status, -1);
        EXPECT_EQ(nodes, 0U);
    };
    for (int bad : {0, -1})
    {
        reject(bad, 256, 16);
        reject(512, bad, 16);
        reject(512, 256, bad);
    }
    reject(512, 192, 16);
    reject(INT_MAX, 1024, 16);
    for (int index = 0; index < 4; ++index)
    {
        reject(512, 256, 16, index);
        reject(512, 256, 16, index, index < 2 ? 2 : 1);
    }
}

template <typename T>
struct Buffer
{
    T* ptr{};
    Buffer() = default;
    Buffer(Buffer const&) = delete;
    Buffer& operator=(Buffer const&) = delete;
    ~Buffer()
    {
        if (ptr)
        {
            cudaFree(ptr);
        }
    }
    cudaError_t allocate(size_t count)
    {
        return cudaMalloc(&ptr, count * sizeof(T));
    }
};

enum class Pattern
{
    kRandom,
    kZero,
    kNegative,
    kPositive
};

void checkShape(Shape shape, Pattern pattern, bool replay)
{
    int const N = shape.N, K = shape.K;
    SCOPED_TRACE(::testing::Message() << "N=" << N << " K=" << K << " pattern=" << int(pattern));
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> inputDist(-1.f, 1.f), scaleDist(0.01f, 0.2f);
    std::vector<half> input(K), scales(size_t(N) * (K / 128));
    std::vector<uint8_t> packed(size_t((N + 1) / 2) * K);
    for (auto& value : input)
    {
        value = __float2half(inputDist(rng));
    }
    for (auto& scale : scales)
    {
        scale = __float2half(scaleDist(rng));
    }
    for (auto& value : packed)
    {
        value = pattern == Pattern::kRandom ? static_cast<uint8_t>(rng())
            : pattern == Pattern::kNegative ? 0x88
            : pattern == Pattern::kPositive ? 0x77
                                            : 0;
    }
    Buffer<half> deviceInput, deviceScales, output;
    Buffer<uint8_t> source;
    Buffer<int8_t> fragments;
    ASSERT_EQ(deviceInput.allocate(K), cudaSuccess);
    ASSERT_EQ(deviceScales.allocate(scales.size()), cudaSuccess);
    ASSERT_EQ(output.allocate(N + kTail), cudaSuccess);
    ASSERT_EQ(source.allocate(packed.size()), cudaSuccess);
    ASSERT_EQ(fragments.allocate(size_t(int4CuteDslFragmentRows(N, K)) * 512), cudaSuccess);
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    auto streamGuard = Defer([&] { cudaStreamDestroy(stream); });
    ASSERT_EQ(cudaMemcpyAsync(source.ptr, packed.data(), packed.size(), cudaMemcpyHostToDevice, stream), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpyAsync(deviceScales.ptr, scales.data(), scales.size() * sizeof(half), cudaMemcpyHostToDevice, stream),
        cudaSuccess);
    ASSERT_EQ(launchModelOptInt4CuteDslRepack(source.ptr, fragments.ptr, N, K, stream), cudaSuccess);
    auto launch = [&] {
        return launchInt4GemvAmpereM1(
            deviceInput.ptr, fragments.ptr, deviceScales.ptr, output.ptr, N, K, kSmCount, stream);
    };
    size_t const bytes = (N + kTail) * sizeof(half);
    auto reset = [&] { return cudaMemsetAsync(output.ptr, 0xff, bytes, stream); };
    auto readOutput = [&](std::vector<half>& values) {
        ASSERT_EQ(cudaMemcpyAsync(values.data(), output.ptr, bytes, cudaMemcpyDeviceToHost, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        for (int i = N; i < N + kTail; ++i)
        {
            EXPECT_EQ(__half_as_ushort(values[i]), 0xffffU);
        }
    };
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    auto graphGuard = Defer([&] {
        if (exec)
        {
            cudaGraphExecDestroy(exec);
        }
        if (graph)
        {
            cudaGraphDestroy(graph);
        }
    });
    std::vector<half> direct(N + kTail), actual(N + kTail), previous;
    for (int round = 0; round < (replay ? 2 : 1); ++round)
    {
        if (round)
        {
            for (auto& value : input)
            {
                value = __float2half(-__half2float(value));
            }
        }
        ASSERT_EQ(cudaMemcpyAsync(deviceInput.ptr, input.data(), K * sizeof(half), cudaMemcpyHostToDevice, stream),
            cudaSuccess);
        ASSERT_EQ(reset(), cudaSuccess);
        ASSERT_EQ(launch(), 0);
        ASSERT_NO_FATAL_FAILURE(readOutput(direct));
        if (replay)
        {
            if (!round)
            {
                ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
                int const status = launch();
                ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
                ASSERT_EQ(status, 0);
                ASSERT_EQ(trt_edgellm::instantiateCudaGraph(&exec, graph), cudaSuccess);
            }
            ASSERT_EQ(reset(), cudaSuccess);
            ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
            ASSERT_NO_FATAL_FAILURE(readOutput(actual));
            EXPECT_EQ(std::memcmp(actual.data(), direct.data(), N * sizeof(half)), 0);
            if (round)
            {
                EXPECT_NE(std::memcmp(previous.data(), actual.data(), N * sizeof(half)), 0);
            }
            previous = actual;
            continue;
        }
        // Decode the source independently of the V2 fragment transform.
        double maxError = 0, maxRef = 0, errorNorm2 = 0, refNorm2 = 0;
        for (int channel = 0; channel < N; ++channel)
        {
            double reference = 0;
            for (int index = 0; index < K; ++index)
            {
                int const nibble = (packed[size_t(channel / 2) * K + index] >> (4 * (channel % 2))) & 15;
                int const weight = nibble < 8 ? nibble : nibble - 16;
                reference += double(__half2float(input[index])) * weight
                    * __half2float(scales[size_t(index / 128) * N + channel]);
            }
            double const value = __half2float(direct[channel]);
            ASSERT_TRUE(std::isfinite(value));
            if (pattern == Pattern::kZero)
            {
                ASSERT_EQ(value, 0.0);
            }
            double const diff = value - reference;
            maxError = std::max(maxError, std::abs(diff));
            maxRef = std::max(maxRef, std::abs(reference));
            errorNorm2 += diff * diff;
            refNorm2 += reference * reference;
        }
        if (pattern != Pattern::kZero)
        {
            EXPECT_LT(maxError / maxRef, 0.002);
            EXPECT_LT(std::sqrt(errorNorm2 / refNorm2), 0.001);
        }
    }
}

// Given signed INT4 V2 fragments including odd widths and extreme codes,
// when either SM87 backend runs, then it meets FP64 error bounds, preserves
// exact zero and leaves the 128 trailing half values untouched.
TEST(Int4Fp16GemvAmpere, CorrectnessVsFp64Reference)
{
    if (trt_edgellm::getSMVersion() != 87)
    {
        GTEST_SKIP() << "Requires SM87";
    }
    for (auto shape : kShapes)
    {
        checkShape(shape, Pattern::kRandom, false);
    }
    for (int width : {130, 136, 300, 304, 513, 520, 2032, 2033, 2047, 2049, 2081})
    {
        checkShape({width, 256}, Pattern::kRandom, false);
    }
    for (int width : {513, 2049})
    {
        for (auto pattern : {Pattern::kZero, Pattern::kNegative, Pattern::kPositive})
        {
            checkShape({width, 256}, pattern, false);
        }
    }
}

// Given two activations at the same address on each backend, when replaying
// a captured GEMV twice, then each result matches direct execution bitwise,
// changes with the input and preserves the tail sentinels.
TEST(Int4Fp16GemvAmpere, CudaGraphCaptureAndDualReplay)
{
    if (trt_edgellm::getSMVersion() != 87)
    {
        GTEST_SKIP() << "Requires SM87";
    }
    for (int width : {2048, 512})
    {
        checkShape({width, 256}, Pattern::kRandom, true);
    }
}
} // namespace
