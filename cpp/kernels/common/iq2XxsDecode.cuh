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

// Device helpers shared by the small-M IQ2_XXS GEMM and MoE kernels, which contract unscaled signed grid magnitudes
// with BF16 tensor cores and apply the FP32 sub-block scale afterwards.

#include <cstdint>
#include <cuda_runtime.h>

namespace trt_edgellm
{
namespace kernel
{

//! One warp-wide mma.sync.m16n8k16: d = a[16x16] * b[16x8] + c with BF16 operands and FP32 accumulation.
static __device__ __forceinline__ void mmaBf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, float c0, float c1, float c2, float c3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%10, %11, %12, %13};"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#endif
}

//! Signed magnitudes of one grid entry: seven stored sign bits plus an even-parity eighth; word w holds elements 2w
//! (bits 0-15) and 2w+1 (bits 16-31).
static __device__ __forceinline__ void signedMagnitudes(uint4 const& magnitude, uint32_t signs7, uint32_t (&w)[4])
{
    uint32_t const signs = signs7 | ((__popc(signs7) & 1U) << 7);
    // Each multiplier moves sign bits 2w and 2w+1 to bits 15 and 31 without overlapping partial products.
    w[0] = magnitude.x ^ ((signs * 0x40008000U) & 0x80008000U);
    w[1] = magnitude.y ^ ((signs * 0x10002000U) & 0x80008000U);
    w[2] = magnitude.z ^ ((signs * 0x04000800U) & 0x80008000U);
    w[3] = magnitude.w ^ ((signs * 0x01000200U) & 0x80008000U);
}

} // namespace kernel
} // namespace trt_edgellm
