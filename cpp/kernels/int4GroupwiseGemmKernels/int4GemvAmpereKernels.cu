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

#include "int4GemvAmpereKernels.h"
#include <climits>
#include <cuda_fp16.h>

namespace trt_edgellm::kernel
{
namespace
{
constexpr int32_t kChannelsPerBlock = 128;
constexpr int32_t kTileWidth = 64;
constexpr int32_t kVectorsPerTile = 256;

// LOP3 places biased nibbles in the mantissas of two 0x6400 halves (1024).
// Keep the packed bits in 32-bit registers through the consumer to avoid byte permutations.

__device__ __forceinline__ uint32_t decodeInt4PairToHalf2(uint32_t packed, bool highNibble)
{
    uint32_t bits, pair;
    if (highNibble)
    {
        asm("lop3.b32 %0,%1,0x00f000f0,0x64006400,0xea;" : "=r"(bits) : "r"(packed));
        asm("fma.rn.f16x2 %0,%1,%2,%3;" : "=r"(pair) : "r"(bits), "r"(0x2c002c00), "r"(0xd480d480));
    }
    else
    {
        asm("lop3.b32 %0,%1,0x000f000f,0x64006400,0xea;" : "=r"(bits) : "r"(packed));
        asm("sub.f16x2 %0,%1,%2;" : "=r"(pair) : "r"(bits), "r"(0x64086408));
    }
    return pair;
}

__device__ __forceinline__ uint32_t broadcastHalfToHalf2(half scale)
{
    uint32_t pair;
    asm volatile("mul.lo.u32 %0,%1,65537;" : "=r"(pair) : "r"(uint32_t(__half_as_ushort(scale))));
    return pair;
}

__device__ __forceinline__ uint32_t scaledFma(uint32_t weight, uint32_t activation, uint32_t acc, uint32_t scale)
{
    asm("mul.rn.f16x2 %0,%0,%1;" : "+r"(weight) : "r"(scale));
    asm("fma.rn.f16x2 %0,%1,%2,%0;" : "+r"(acc) : "r"(weight), "r"(activation));
    return acc;
}

__device__ __forceinline__ float sumPair(uint32_t pair)
{
    return __half2float(__ushort_as_half(pair)) + __half2float(__ushort_as_half(pair >> 16));
}

__device__ __forceinline__ uint32_t getWord(uint4 vector, int index)
{
    return index == 0 ? vector.x : index == 1 ? vector.y : index == 2 ? vector.z : vector.w;
}

__global__ __launch_bounds__(128, 12) void int4GemvAmpereTc128W4Kernel(
    half const* activation, uint32_t const* weights, half const* scales, half* output, int32_t N, int32_t K)
{
    constexpr int kWarps = 4;

    int const warpId = threadIdx.x / 32;
    int const laneId = threadIdx.x % 32;
    int const nBlock = blockIdx.x / 8;
    int const channelGroup = blockIdx.x / 2 % 4;
    int const pairBlock = blockIdx.x % 2;

    int const channelLane = laneId / 4, kLane = laneId % 4;

    int const column = channelGroup * 8 + channelLane;
    int nLo = nBlock * kChannelsPerBlock + pairBlock * 64 + column;
    int nHi = nLo + 32;
    int const tileCount = K / kTileWidth;
    float accLo = 0, accHi = 0;
    auto const* base = reinterpret_cast<uint4 const*>(weights) + size_t(nBlock) * tileCount * kVectorsPerTile
        + (2 * kLane + pairBlock) * 32 + column;
#pragma unroll 1
    for (int tile = warpId * 2; tile < tileCount; tile += 2 * kWarps)
    {
        auto const* tileWeights = base + size_t(tile) * kVectorsPerTile;
        auto const* tileInput = activation + size_t(tile) * kTileWidth + kLane * 16;

        // Padded channels still participate in warp operations. Clamp both scale reads to the unpadded row.
        auto const* groupScales = scales + size_t(tile / 2) * N;
        half const scaleLo = groupScales[min(nLo, N - 1)], scaleHi = groupScales[min(nHi, N - 1)];

        float dotLo = 0, replicaLo = 0, dotHi = 0, replicaHi = 0;

#pragma unroll
        for (int subTile = 0; subTile < 2; ++subTile)
        {
            auto const* inputVectors = reinterpret_cast<uint4 const*>(tileInput + subTile * kTileWidth);
            uint4 const inputLo = __ldg(inputVectors), inputHi = __ldg(inputVectors + 1);

            // The second 64-wide tile is 4096 bytes away. Use one live base address.
            uint4 fragment;
            if (subTile)
            {
                asm("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4+4096];"
                    : "=r"(fragment.x), "=r"(fragment.y), "=r"(fragment.z), "=r"(fragment.w)
                    : "l"(tileWeights));
            }
            else
            {
                fragment = __ldg(tileWeights);
            }

#pragma unroll
            for (int word = 0; word < 4; ++word)
            {
                uint32_t const packed = getWord(fragment, word);
                uint32_t const actLo = getWord(inputLo, word), actHi = getWord(inputHi, word);
                uint32_t const loLo = decodeInt4PairToHalf2(packed, false),
                               hiLo = decodeInt4PairToHalf2(packed >> 8, false);
                uint32_t const loHi = decodeInt4PairToHalf2(packed, true),
                               hiHi = decodeInt4PairToHalf2(packed >> 8, true);

                // Both operands use K offsets 16*kLane + 2*word + {0,1,8,9}.
                // The two channel rows at each K half already match the four MMA A registers.
                asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(dotLo), "+f"(replicaLo), "+f"(dotHi), "+f"(replicaHi)
                    : "r"(loLo), "r"(hiLo), "r"(loHi), "r"(hiHi), "r"(actLo), "r"(actHi));
            }
        }
        accLo += dotLo * float(scaleLo);
        accHi += dotHi * float(scaleHi);
    }

    __shared__ float2 warpSums[kWarps][8];
    if (kLane == 0)
    {
        warpSums[warpId][channelLane] = make_float2(accLo, accHi);
    }
    __syncthreads();
    if (warpId == 0 && kLane == 0)
    {
        float2 sum = warpSums[0][channelLane];
#pragma unroll
        for (int warp = 1; warp < kWarps; ++warp)
        {
            sum.x += warpSums[warp][channelLane].x;
            sum.y += warpSums[warp][channelLane].y;
        }

        // Recompute output indices to shorten live ranges. At 40 registers per thread,
        // SM87 has register capacity for up to 48 resident warps.
        uint32_t block;
        asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(block));
        nLo = (block / 8) * 128 + (block % 2) * 64 + (block / 2 % 4) * 8 + channelLane;
        nHi = nLo + 32;

        if (nLo < N)
        {
            output[nLo] = __float2half_rn(sum.x);
        }
        if (nHi < N)
        {
            output[nHi] = __float2half_rn(sum.y);
        }
    }
}

__global__ void int4GemvAmpereCudaCoreW8CsKernel(
    half const* activation, uint32_t const* weights, half const* scales, half* output, int32_t N, int32_t K)
{
    constexpr int kWarps = 8;

    int const warpId = threadIdx.x / 32;
    int const laneId = threadIdx.x % 32;
    int const nBlock = blockIdx.x / 8;
    int const channelGroup = blockIdx.x / 2 % 4;
    int const pairBlock = blockIdx.x % 2;

    int const channelLane = laneId % 8, kLane = laneId / 8;

    int const column = channelGroup * 8 + channelLane;
    int nLo = nBlock * kChannelsPerBlock + pairBlock * 64 + column;
    int nHi = nLo + 32;
    int const tileCount = K / kTileWidth;
    float accLo = 0, accHi = 0;
    auto const* base = reinterpret_cast<uint4 const*>(weights) + size_t(nBlock) * tileCount * kVectorsPerTile
        + (2 * kLane + pairBlock) * 32 + column;
#pragma unroll 1
    for (int tile = warpId * 2; tile < tileCount; tile += 2 * kWarps)
    {
        auto const* tileWeights = base + size_t(tile) * kVectorsPerTile;
        auto const* tileInput = activation + size_t(tile) * kTileWidth + kLane * 16;

        // Stream one-use weight vectors while retaining the shared activation in cache.
        uint4 const firstWeights = __ldcs(tileWeights);
        uint4 const secondWeights = __ldcs(tileWeights + kVectorsPerTile);

        // Padded channels still participate in warp operations. Clamp both scale reads to the unpadded row.
        auto const* groupScales = scales + size_t(tile / 2) * N;
        half const scaleLo = groupScales[min(nLo, N - 1)], scaleHi = groupScales[min(nHi, N - 1)];

        float dotLo = 0, dotHi = 0;

#pragma unroll
        for (int subTile = 0; subTile < 2; ++subTile)
        {
            auto const* inputVectors = reinterpret_cast<uint4 const*>(tileInput + subTile * kTileWidth);
            uint4 const inputLo = __ldg(inputVectors), inputHi = __ldg(inputVectors + 1);

            uint4 const fragment = subTile ? secondWeights : firstWeights;
            uint32_t partialLo[8]{}, partialHi[8]{};
            uint32_t const pairLo = broadcastHalfToHalf2(scaleLo), pairHi = broadcastHalfToHalf2(scaleHi);

#pragma unroll
            for (int word = 0; word < 4; ++word)
            {
                uint32_t const packed = getWord(fragment, word);
                uint32_t const actLo = getWord(inputLo, word), actHi = getWord(inputHi, word);
                uint32_t const loLo = decodeInt4PairToHalf2(packed, false),
                               hiLo = decodeInt4PairToHalf2(packed >> 8, false);
                uint32_t const loHi = decodeInt4PairToHalf2(packed, true),
                               hiHi = decodeInt4PairToHalf2(packed >> 8, true);

                // Limit FP16 chains to two terms and widen the remaining products separately.
                partialLo[word] = scaledFma(loLo, actLo, word < 2 ? scaledFma(loHi, actHi, 0, pairLo) : 0, pairLo);
                if (word >= 2)
                {
                    partialLo[word + 4] = scaledFma(loHi, actHi, 0, pairLo);
                }
                partialHi[word] = scaledFma(hiLo, actLo, word < 2 ? scaledFma(hiHi, actHi, 0, pairHi) : 0, pairHi);
                if (word >= 2)
                {
                    partialHi[word + 4] = scaledFma(hiHi, actHi, 0, pairHi);
                }
            }
#pragma unroll
            for (int index = 0; index < 8; ++index)
            {
                dotLo += sumPair(partialLo[index]);
                dotHi += sumPair(partialHi[index]);
            }
        }
        accLo += dotLo;
        accHi += dotHi;
    }
    accLo += __shfl_xor_sync(~0u, accLo, 8);
    accLo += __shfl_xor_sync(~0u, accLo, 16);
    accHi += __shfl_xor_sync(~0u, accHi, 8);
    accHi += __shfl_xor_sync(~0u, accHi, 16);

    __shared__ float2 warpSums[kWarps][8];
    if (kLane == 0)
    {
        warpSums[warpId][channelLane] = make_float2(accLo, accHi);
    }
    __syncthreads();
    if (warpId == 0 && kLane == 0)
    {
        float2 sum = warpSums[0][channelLane];
#pragma unroll
        for (int warp = 1; warp < kWarps; ++warp)
        {
            sum.x += warpSums[warp][channelLane].x;
            sum.y += warpSums[warp][channelLane].y;
        }

        if (nLo < N)
        {
            output[nLo] = __float2half_rn(sum.x);
        }
        if (nHi < N)
        {
            output[nHi] = __float2half_rn(sum.y);
        }
    }
}

int64_t launchBlocks(int32_t N) noexcept
{
    return 8 * ((N + 127LL) / kChannelsPerBlock);
}
} // namespace

Int4GemvAmpereVariant selectInt4GemvAmpereVariant(int32_t N, int32_t smCount) noexcept
{
    int64_t const threshold = 8LL * smCount;
    // A padded tile supplies eight CTAs, but some have no valid channels.
    int64_t const effectiveBlocks = (N + 15LL) / 16;
    return launchBlocks(N) >= threshold && effectiveBlocks >= threshold ? Int4GemvAmpereVariant::kTc128W4
                                                                        : Int4GemvAmpereVariant::kCudaCoreW8Cs;
}

int32_t launchInt4GemvAmpereM1(void const* A, void const* fragW, void const* scales, void* Out, int32_t N, int32_t K,
    int32_t smCount, cudaStream_t stream) noexcept
{
    if (!A || !fragW || !scales || !Out || N <= 0 || K <= 0 || K % 128 != 0 || smCount <= 0)
    {
        return -1;
    }
    if (((reinterpret_cast<uintptr_t>(A) | reinterpret_cast<uintptr_t>(fragW)) & 15) != 0
        || ((reinterpret_cast<uintptr_t>(scales) | reinterpret_cast<uintptr_t>(Out)) & 1) != 0)
    {
        return -1;
    }
    int64_t const blocks = launchBlocks(N);
    if (blocks * (K / kTileWidth) > INT_MAX)
    {
        return -1;
    }
    auto const* input = static_cast<half const*>(A);
    auto const* weights = static_cast<uint32_t const*>(fragW);
    auto const* groupScales = static_cast<half const*>(scales);
    auto* output = static_cast<half*>(Out);
    if (selectInt4GemvAmpereVariant(N, smCount) == Int4GemvAmpereVariant::kTc128W4)
    {
        int4GemvAmpereTc128W4Kernel<<<blocks, 128, 0, stream>>>(input, weights, groupScales, output, N, K);
    }
    else
    {
        int4GemvAmpereCudaCoreW8CsKernel<<<blocks, 256, 0, stream>>>(input, weights, groupScales, output, N, K);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
} // namespace trt_edgellm::kernel
