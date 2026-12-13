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

#include "gdnPrefillAmpereKernels.h"
#include <cstdint>

namespace trt_edgellm::kernel
{
namespace
{
constexpr int width = 128;
constexpr float qscale = 0.08838834764831845f;

__device__ __forceinline__ float sum_warp(float x)
{
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        x += __shfl_xor_sync(0xffffffff, x, offset);
    return x;
}
__device__ __forceinline__ float sum_column(float x)
{
    x += __shfl_xor_sync(0xffffffff, x, 16);
    x += __shfl_xor_sync(0xffffffff, x, 8);
    return x + __shfl_xor_sync(0xffffffff, x, 4);
}
__device__ __forceinline__ float4 unpack_four(half const* data)
{
    uint2 const words = *reinterpret_cast<uint2 const*>(data);
    return make_float4(__half2float(__ushort_as_half(words.x & 0xffff)), __half2float(__ushort_as_half(words.x >> 16)),
        __half2float(__ushort_as_half(words.y & 0xffff)), __half2float(__ushort_as_half(words.y >> 16)));
}
template <bool Norm>
__device__ __forceinline__ float4 normalized(half const* src, float scale)
{
    float4 x = unpack_four(src);
    if constexpr (Norm)
    {
        float norm = sum_warp(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
        scale *= rsqrtf(norm + 1e-6f);
    }
    return make_float4(x.x * scale, x.y * scale, x.z * scale, x.w * scale);
}
__device__ __forceinline__ float2 gates(GdnPrefillAmpereParams const& p, size_t pos, size_t head)
{
    float const x = __half2float(p.a[pos]) + __half2float(p.bias[head]);
    return make_float2(
        expf(-expf(p.log_a[head]) * (x <= 20.0f ? log1pf(expf(x)) : x)), 1.0f / (1.0f + expf(-__half2float(p.b[pos]))));
}

constexpr int kValueTiles = 4;

struct PrefillBlock
{
    int batch, head, tile;
};

__host__ __device__ constexpr PrefillBlock decodePrefillBlock(uint32_t block, int heads)
{
    uint32_t const bh = block >> 2;
    return {int(bh / heads), int(bh % heads), int(block & 3)};
}

constexpr uint32_t prefillGrid(int batch, int heads)
{
    if (batch <= 0 || heads <= 0 || batch > (INT32_MAX / kValueTiles) / heads)
        return 0;
    return uint32_t(batch) * uint32_t(heads) * kValueTiles;
}

__device__ __forceinline__ int swizzle_state_vec(int row, int vec_col)
{
    // Permute vector columns without changing 16-byte alignment.
    return vec_col ^ ((row >> 2) & 7);
}

template <bool Packed, bool Norm>
__global__ __launch_bounds__(256, 4) void gdnPrefillAmpereKernel(GdnPrefillAmpereParams p)
{
    constexpr int TileT = 16;
    constexpr int TileV = 32;
    struct Tokens
    {
        float4 q[TileT][32], k[TileT][32];
        float v[TileT][TileV];
        float2 gate[TileT];
    };
    union Buffers
    {
        float4 state[width][TileV / 4];
        Tokens tokens;
    };
    __shared__ Buffers sm;
    // Each CTA owns 32 independent value columns of one resident state head.
    auto const block = decodePrefillBlock(blockIdx.x, p.value_heads);
    int const batch = block.batch;
    int const head = block.head;
    int const col = block.tile * TileV;
    int const qhead = head / (p.value_heads / p.heads);
    int32_t first = 0;
    int32_t valid;
    if constexpr (Packed)
    {
        first = max(0, min(p.lengths[batch], p.steps));
        valid = max(first, min(p.lengths[batch + 1], p.steps)) - first;
    }
    else
    {
        valid = max(0, min(p.lengths[batch], p.steps));
        int64_t const tail = int64_t(p.steps - valid) * TileV;
        int64_t const base = int64_t(batch) * p.steps;
        for (int64_t i = threadIdx.x; i < tail; i += blockDim.x)
        {
            int64_t const token = base + valid + i / TileV;
            p.out[(token * p.value_heads + head) * width + col + i % TileV] = __float2half(0.0f);
        }
    }
    if (valid == 0)
        return;
    int const slot = p.slots ? p.slots[batch] : batch;
    if (slot < 0 || slot >= p.pool)
        return;
    int64_t const state = (int64_t(slot) * p.value_heads + head) * width * width;
    int64_t const firstToken = Packed ? int64_t(first) : int64_t(batch) * p.steps;
    constexpr int warps = TileV / 4;
    constexpr int vecs = width * TileV / 4;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int v = warp * 4 + (lane & 3), kl = lane >> 2;
    for (int i = threadIdx.x; i < vecs; i += blockDim.x)
        sm.state[i / warps][swizzle_state_vec(i / warps, i % warps)]
            = *reinterpret_cast<float4 const*>(p.state + state + (i / warps) * width + col + (i % warps) * 4);
    __syncthreads();
    // Keep the recurrent state in registers across the token tiles.
    float4 h[4];
#pragma unroll
    for (int m = 0; m < 4; ++m)
    {
        int row = m * 32 + kl * 4;
        h[m] = make_float4(reinterpret_cast<float*>(&sm.state[row][swizzle_state_vec(row, warp)])[lane & 3],
            reinterpret_cast<float*>(&sm.state[row + 1][swizzle_state_vec(row + 1, warp)])[lane & 3],
            reinterpret_cast<float*>(&sm.state[row + 2][swizzle_state_vec(row + 2, warp)])[lane & 3],
            reinterpret_cast<float*>(&sm.state[row + 3][swizzle_state_vec(row + 3, warp)])[lane & 3]);
    }
    __syncthreads();
    // Reuse shared storage for token tiles after unpacking the state.
    int64_t const outTokenStride = int64_t(p.value_heads) * width;
    for (int start = 0; start < valid;)
    {
        int const count = min(TileT, valid - start);
        half* const tileOutBase = p.out + (((firstToken + start) * p.value_heads + head) * width + col + v);
        for (int t = warp; t < count; t += warps)
        {
            size_t src = ((firstToken + start + t) * p.heads + qhead) * width + lane * 4;
            sm.tokens.q[t][lane] = normalized<Norm>(p.q + src, qscale);
            sm.tokens.k[t][lane] = normalized<Norm>(p.k + src, 1.0f);
        }
        if (threadIdx.x < count)
            sm.tokens.gate[threadIdx.x] = gates(p, (firstToken + start + threadIdx.x) * p.value_heads + head, head);
        for (int i = threadIdx.x; i < count * TileV; i += blockDim.x)
            sm.tokens.v[i / TileV][i % TileV] = __half2float(
                p.v[((firstToken + start + i / TileV) * p.value_heads + head) * width + col + i % TileV]);
        __syncthreads();
        for (int t = 0; t < count; ++t)
        {
            float2 g = sm.tokens.gate[t];
            float4 k[4];
            float hk = 0;
#pragma unroll
            for (int m = 0; m < 4; ++m)
            {
                k[m] = sm.tokens.k[t][m * 8 + kl];
                auto& x = h[m];
                auto const z = k[m];
                x.x *= g.x;
                x.y *= g.x;
                x.z *= g.x;
                x.w *= g.x;
                hk = fmaf(x.x, z.x, hk);
                hk = fmaf(x.y, z.y, hk);
                hk = fmaf(x.z, z.z, hk);
                hk = fmaf(x.w, z.w, hk);
            }
            float const dv = (sm.tokens.v[t][v] - sum_column(hk)) * g.y;
            float hq = 0;
#pragma unroll
            for (int m = 0; m < 4; ++m)
            {
                auto const z = k[m], q = sm.tokens.q[t][m * 8 + kl];
                auto& x = h[m];
                x.x = fmaf(z.x, dv, x.x);
                x.y = fmaf(z.y, dv, x.y);
                x.z = fmaf(z.z, dv, x.z);
                x.w = fmaf(z.w, dv, x.w);
                hq = fmaf(x.x, q.x, hq);
                hq = fmaf(x.y, q.y, hq);
                hq = fmaf(x.z, q.z, hq);
                hq = fmaf(x.w, q.w, hq);
            }
            hq = sum_column(hq);
            if (kl == 0)
                tileOutBase[int64_t(t) * outTokenStride] = __float2half_rn(hq);
        }
        __syncthreads();
        start += count;
    }
#pragma unroll
    for (int m = 0; m < 4; ++m)
    {
        int row = m * 32 + kl * 4;
        reinterpret_cast<float*>(&sm.state[row][swizzle_state_vec(row, warp)])[lane & 3] = h[m].x;
        reinterpret_cast<float*>(&sm.state[row + 1][swizzle_state_vec(row + 1, warp)])[lane & 3] = h[m].y;
        reinterpret_cast<float*>(&sm.state[row + 2][swizzle_state_vec(row + 2, warp)])[lane & 3] = h[m].z;
        reinterpret_cast<float*>(&sm.state[row + 3][swizzle_state_vec(row + 3, warp)])[lane & 3] = h[m].w;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < vecs; i += blockDim.x)
        *reinterpret_cast<float4*>(p.state + state + (i / warps) * width + col + (i % warps) * 4)
            = sm.state[i / warps][swizzle_state_vec(i / warps, i % warps)];
}

} // namespace

cudaError_t launchGdnPrefillAmpere(GdnPrefillAmpereParams const& p, cudaStream_t stream)
{
    uint32_t const grid = prefillGrid(p.batch, p.value_heads);
    if (!grid || p.steps < 0 || p.heads < 1 || p.value_heads < p.heads || p.value_heads % p.heads || p.pool < 1
        || (!p.slots && p.pool < p.batch))
        return cudaErrorInvalidValue;

    int64_t const tokens = p.packed ? int64_t(p.steps) : int64_t(p.batch) * p.steps;
    int64_t const stateStride = int64_t(p.value_heads) * width * width * sizeof(float);
    int64_t const tokenStride = int64_t(p.value_heads) * width * sizeof(half);
    if (p.pool > INT64_MAX / stateStride || tokens > INT64_MAX / tokenStride)
        return cudaErrorInvalidValue;
    if (p.steps == 0 || (p.packed && stream == nullptr))
        return cudaErrorInvalidValue;
    if (!p.q || !p.k || !p.v || !p.a || !p.b || !p.bias || !p.log_a || !p.out || !p.state || !p.lengths
        || (reinterpret_cast<uintptr_t>(p.state) % 16) || (reinterpret_cast<uintptr_t>(p.q) % 8)
        || (reinterpret_cast<uintptr_t>(p.k) % 8))
        return cudaErrorInvalidValue;

    if (p.packed)
    {
        if (p.norm)
            gdnPrefillAmpereKernel<true, true><<<grid, 256, 0, stream>>>(p);
        else
            gdnPrefillAmpereKernel<true, false><<<grid, 256, 0, stream>>>(p);
    }
    else
    {
        if (p.norm)
            gdnPrefillAmpereKernel<false, true><<<grid, 256, 0, stream>>>(p);
        else
            gdnPrefillAmpereKernel<false, false><<<grid, 256, 0, stream>>>(p);
    }
    return cudaGetLastError();
}
} // namespace trt_edgellm::kernel
