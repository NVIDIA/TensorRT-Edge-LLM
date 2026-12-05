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
#include "common/cudaUtils.h"
#include "common/pagedKvTypes.h"
#include "kernels/decodeAttentionKernels/ctmDecodeAttentionRunner.h"
#include "testUtils.h"

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <thrust/device_vector.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace
{

using trt_edgellm::CtmDecodeAttentionRunner;
using trt_edgellm::CtmDecodeParams;
using trt_edgellm::getDeviceMultiProcessorCount;
using trt_edgellm::rt::kTOKENS_PER_PAGE;

//! A decode whose sequences fill every page, so each split of a multi-split plan has keys to walk and reaches the
//! join. treeTokens > 1 selects the tree (spec-decode) body.
struct DecodeShape
{
    char const* name;
    int32_t batch;
    int32_t qHeads;
    int32_t kvHeads;
    int32_t headSize;
    bool fp8;
    int32_t pagesPerSeq;
    int32_t treeTokens;
};

bool moduleAvailable(DecodeShape const& s)
{
    // The CTM variants are AOT-built only for the SM100 family. A multi-SM artifact such as sm_110_sm_120 still defines
    // their compile-time macros, but its dispatcher aborts on any other SM, so also require the device SM here.
    if (!hasSm100FamilyCuteDslKernels(trt_edgellm::getSMVersion()))
    {
        return false;
    }
    return s.treeTokens > 1
        ? CtmDecodeAttentionRunner::supportedTree(s.qHeads, s.kvHeads, s.headSize, s.fp8, false, false)
        : CtmDecodeAttentionRunner::supported(s.qHeads, s.kvHeads, s.headSize, s.fp8, false, false);
}

int32_t maskWords(DecodeShape const& s)
{
    return (s.treeTokens + 31) / 32;
}

class DecodeBuffers
{
public:
    DecodeBuffers(DecodeShape const& shape, cudaStream_t stream)
        : mShape(shape)
        , mStream(stream)
        , mQ(static_cast<size_t>(shape.batch) * shape.treeTokens * shape.qHeads * shape.headSize, __float2half(0.F))
        , mOut(mQ.size(), __float2half(0.F))
        , mPool(static_cast<size_t>(2 * shape.batch * shape.pagesPerSeq) * kTOKENS_PER_PAGE * shape.kvHeads
                  * shape.headSize * (shape.fp8 ? 1 : 2),
              0)
        , mPageTable(makePageTable(shape))
        , mSeqLens(shape.batch, shape.pagesPerSeq * kTOKENS_PER_PAGE)
        , mTreeMask(static_cast<size_t>(shape.batch) * shape.treeTokens * maskWords(shape), -1)
        , mWorkspace(shape.treeTokens > 1
                  ? CtmDecodeAttentionRunner::treeWorkspaceElems(
                        shape.batch, shape.treeTokens, shape.qHeads, shape.kvHeads, shape.headSize)
                  : CtmDecodeAttentionRunner::workspaceElems(shape.batch, shape.qHeads, shape.headSize),
              0.F)
        , mSemaphores(shape.treeTokens > 1 ? CtmDecodeAttentionRunner::treeSemaphoreElems(
                                                 shape.batch, shape.treeTokens, shape.qHeads, shape.kvHeads)
                                           : CtmDecodeAttentionRunner::semaphoreElems(shape.batch, shape.kvHeads),
              0)
    {
    }

    CtmDecodeParams params()
    {
        CtmDecodeParams p{};
        p.output = thrust::raw_pointer_cast(mOut.data());
        p.q = thrust::raw_pointer_cast(mQ.data());
        p.kvPool = thrust::raw_pointer_cast(mPool.data());
        p.pageTable = thrust::raw_pointer_cast(mPageTable.data());
        p.seqLens = thrust::raw_pointer_cast(mSeqLens.data());
        p.treeMask = mShape.treeTokens > 1 ? thrust::raw_pointer_cast(mTreeMask.data()) : nullptr;
        p.workspace = thrust::raw_pointer_cast(mWorkspace.data());
        p.semaphores = thrust::raw_pointer_cast(mSemaphores.data());
        p.batchSize = mShape.batch;
        p.qSeqLen = mShape.treeTokens;
        p.maskWords = mShape.treeTokens > 1 ? maskWords(mShape) : 0;
        p.numQHeads = mShape.qHeads;
        p.numKVHeads = mShape.kvHeads;
        p.headSize = mShape.headSize;
        p.numPages = mShape.batch * mShape.pagesPerSeq;
        p.maxPagesPerSeq = mShape.pagesPerSeq;
        p.attentionScale = 1.F / std::sqrt(static_cast<float>(mShape.headSize));
        p.fp8KVCache = mShape.fp8;
        // CTM must serve the shape rather than decline it to XQA.
        p.fallbackAvailable = false;
        p.stream = mStream;
        return p;
    }

private:
    //! [batch, 2, pagesPerSeq]: row 0 holds the K pages, row 1 the V pages pre-offset by the K page count.
    static std::vector<int32_t> makePageTable(DecodeShape const& s)
    {
        int32_t const kPages = s.batch * s.pagesPerSeq;
        std::vector<int32_t> table(static_cast<size_t>(s.batch) * 2 * s.pagesPerSeq);
        for (int32_t b = 0; b < s.batch; ++b)
        {
            for (int32_t i = 0; i < s.pagesPerSeq; ++i)
            {
                table.at(static_cast<size_t>((b * 2) * s.pagesPerSeq + i)) = b * s.pagesPerSeq + i;
                table.at(static_cast<size_t>((b * 2 + 1) * s.pagesPerSeq + i)) = kPages + b * s.pagesPerSeq + i;
            }
        }
        return table;
    }

    DecodeShape mShape;
    cudaStream_t mStream;
    thrust::device_vector<half> mQ;
    thrust::device_vector<half> mOut;
    thrust::device_vector<uint8_t> mPool;
    thrust::device_vector<int32_t> mPageTable;
    thrust::device_vector<int32_t> mSeqLens;
    thrust::device_vector<int32_t> mTreeMask;
    thrust::device_vector<float> mWorkspace;
    thrust::device_vector<int32_t> mSemaphores;
};

//! One kernel launch as a captured CUDA graph records it.
struct KernelNode
{
    bool cooperative;
    uint32_t splits; //!< Grid y: every CTM grid is [kv-head groups, splits, rows].
    int64_t ctas;
};

//! Captures one run() into a CUDA graph, as a decode step is captured, and replays the graph once.
std::vector<KernelNode> captureKernelNodes(CtmDecodeParams const& p)
{
    // The first run loads the module, which a capture must not do.
    EXPECT_TRUE(CtmDecodeAttentionRunner::run(p));
    CUDA_CHECK(cudaStreamSynchronize(p.stream));

    cudaGraph_t graph{};
    CUDA_CHECK(cudaStreamBeginCapture(p.stream, cudaStreamCaptureModeThreadLocal));
    bool const launched = CtmDecodeAttentionRunner::run(p);
    CUDA_CHECK(cudaStreamEndCapture(p.stream, &graph));
    EXPECT_TRUE(launched);

    size_t count = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &count));
    std::vector<KernelNode> kernels;
    for (auto node : nodes)
    {
        cudaGraphNodeType type{};
        CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeKernel)
        {
            continue;
        }
        cudaKernelNodeAttrValue cooperative{};
        CUDA_CHECK(cudaGraphKernelNodeGetAttribute(node, cudaLaunchAttributeCooperative, &cooperative));
        // The runtime-API query rejects a kernel loaded from a library, which is how the AOT modules load.
        CUDA_KERNEL_NODE_PARAMS launch{};
        CUDA_DRIVER_CHECK(cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(node), &launch));
        kernels.push_back({cooperative.cooperative != 0, launch.gridDimY,
            static_cast<int64_t>(launch.gridDimX) * launch.gridDimY * launch.gridDimZ});
    }

    cudaGraphExec_t exec{};
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    CUDA_CHECK(cudaGraphLaunch(exec, p.stream));
    CUDA_CHECK(cudaStreamSynchronize(p.stream));
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    return kernels;
}

// Given decode plans of more than one split whose join waits on every sibling CTA: unclustered e4m3, fp16 at head dim
//       512 (the spread fold), and the tree body's unclustered narrow and wide folds,
// When each runs once captured in a CUDA graph, as a decode step runs,
// Then its kernel node is cooperative, so the whole grid is resident before any CTA spins and a grid on another
//      stream cannot hold the SMs its siblings need.
TEST(CtmDecodeCooperativeLaunchTest, MultiSplitJoinsLaunchAsWholeResidentGrids)
{
    std::vector<DecodeShape> const shapes{
        {"single e4m3 d128 gqa16", 1, 16, 1, 128, true, 32, 1},
        {"single e4m3 d256", 1, 8, 1, 256, true, 32, 1},
        {"single e4m3 d512", 1, 8, 1, 512, true, 32, 1},
        {"single fp16 d512", 1, 8, 1, 512, false, 16, 1},
        {"single fp16 d512 gqa16 (two groups per kv head)", 1, 16, 1, 512, false, 16, 1},
        {"tree fp16 d128 (narrow)", 1, 8, 1, 128, false, 16, 8},
        {"tree e4m3 d128 (narrow)", 1, 8, 1, 128, true, 16, 8},
        {"tree e4m3 d512 (narrow, head-dim shards)", 1, 8, 1, 512, true, 16, 8},
        {"tree fp16 d256 (wide, unclustered)", 1, 8, 1, 256, false, 6, 8},
        {"tree fp16 d512 (wide, unclustered, d-split)", 1, 8, 1, 512, false, 6, 8},
    };
    for (auto const& shape : shapes)
    {
        if (!moduleAvailable(shape))
        {
            GTEST_SKIP() << "CTM decode module not built for " << shape.name;
        }
    }
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (auto const& shape : shapes)
    {
        SCOPED_TRACE(shape.name);
        DecodeBuffers buffers(shape, stream);
        auto const kernels = captureKernelNodes(buffers.params());
        ASSERT_EQ(kernels.size(), 1U);
        EXPECT_GT(kernels.front().splits, 1U);
        EXPECT_TRUE(kernels.front().cooperative);
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}

// Given decode plans with more (batch, kv-head) groups than the device has SMs, which deal one split per group and
//       so have no join to wait on,
// When each runs captured in a CUDA graph and replayed,
// Then it launches and completes: a cooperative launch of a grid wider than the device would be refused.
TEST(CtmDecodeCooperativeLaunchTest, SingleSplitGridWiderThanTheDeviceStillRuns)
{
    int32_t const smCount = getDeviceMultiProcessorCount();
    int32_t const batch = smCount / 8 + 1;
    std::vector<DecodeShape> const shapes{
        {"single fp16 d128", batch, 64, 8, 128, false, 1, 1},
        {"single e4m3 d128", batch, 64, 8, 128, true, 1, 1},
        {"tree fp16 d128", batch, 64, 8, 128, false, 1, 2},
    };
    for (auto const& shape : shapes)
    {
        if (!moduleAvailable(shape))
        {
            GTEST_SKIP() << "CTM decode module not built for " << shape.name;
        }
    }
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (auto const& shape : shapes)
    {
        SCOPED_TRACE(shape.name);
        DecodeBuffers buffers(shape, stream);
        auto const kernels = captureKernelNodes(buffers.params());
        ASSERT_EQ(kernels.size(), 1U);
        EXPECT_GT(kernels.front().ctas, smCount);
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}

//! Holds every SM (one CTA each, by shared memory) and frees them one at a time, CTA i after (i + 1) steps.
__global__ void holdEverySmThenFreeInTurn(int64_t stepNs)
{
    if (threadIdx.x == 0)
    {
        int64_t start = 0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
        int64_t const until = start + (static_cast<int64_t>(blockIdx.x) + 1) * stepNs;
        int64_t now = start;
        while (now < until)
        {
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        }
    }
}

// Given two e4m3 decodes whose joins spin, each about as wide as the device, queued on a low- and a high-priority
//       stream behind a kernel that holds every SM and frees them one at a time,
// When the high-priority decode is queued after the low-priority one has had time to take part of the device,
// Then both finish, where two grids that each held part of the SMs would spin on siblings that can never start.
TEST(CtmDecodeCooperativeLaunchTest, TwoStreamsOfSpinningJoinsBothFinish)
{
    int32_t const smCount = getDeviceMultiProcessorCount();
    // About one CTA per SM, up to 32 splits per kv head. A grid is dispatched kv head fastest, so one that is only
    // partly resident leaves every group short of splits and every resident CTA spinning.
    int32_t const kvHeads = (smCount + 31) / 32;
    DecodeShape const shape{"single e4m3 d128", 1, 8 * kvHeads, kvHeads, 128, true, 32, 1};
    if (!moduleAvailable(shape))
    {
        GTEST_SKIP() << "CTM decode module not built for " << shape.name;
    }
    int32_t leastPriority = 0;
    int32_t greatestPriority = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&leastPriority, &greatestPriority));
    cudaStream_t holder{};
    cudaStream_t low{};
    cudaStream_t high{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&holder, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithPriority(&low, cudaStreamNonBlocking, leastPriority));
    CUDA_CHECK(cudaStreamCreateWithPriority(&high, cudaStreamNonBlocking, greatestPriority));
    DecodeBuffers first(shape, low);
    DecodeBuffers second(shape, high);
    ASSERT_TRUE(CtmDecodeAttentionRunner::run(first.params()));
    ASSERT_TRUE(CtmDecodeAttentionRunner::run(second.params()));
    CUDA_CHECK(cudaDeviceSynchronize());

    int32_t smem = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
    CUDA_CHECK(cudaFuncSetAttribute(holdEverySmThenFreeInTurn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    int32_t holdersPerSm = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&holdersPerSm, holdEverySmThenFreeInTurn, 32, smem));
    ASSERT_EQ(holdersPerSm, 1);

    constexpr int64_t kStepNs = 200'000;
    holdEverySmThenFreeInTurn<<<smCount, 32, smem, holder>>>(kStepNs);
    CUDA_CHECK(cudaGetLastError());
    ASSERT_TRUE(CtmDecodeAttentionRunner::run(first.params()));
    std::this_thread::sleep_for(std::chrono::nanoseconds(kStepNs * smCount / 2));
    ASSERT_TRUE(CtmDecodeAttentionRunner::run(second.params()));

    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (cudaStreamQuery(low) == cudaErrorNotReady || cudaStreamQuery(high) == cudaErrorNotReady)
    {
        if (std::chrono::steady_clock::now() > deadline)
        {
            ADD_FAILURE() << "the two decodes did not finish within 10 s: each holds SMs the other's splits need";
            std::fflush(stdout);
            // Spinning CTAs never retire, so no later CUDA call in this process could return.
            std::_Exit(EXIT_FAILURE);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(cudaStreamQuery(low), cudaSuccess);
    EXPECT_EQ(cudaStreamQuery(high), cudaSuccess);
    CUDA_CHECK(cudaStreamSynchronize(holder));
    CUDA_CHECK(cudaStreamDestroy(high));
    CUDA_CHECK(cudaStreamDestroy(low));
    CUDA_CHECK(cudaStreamDestroy(holder));
}

} // namespace
