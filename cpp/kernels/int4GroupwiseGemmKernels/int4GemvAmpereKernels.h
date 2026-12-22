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

#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace trt_edgellm::kernel
{
enum class Int4GemvAmpereVariant
{
    kTc128W4,
    kCudaCoreW8Cs
};

//! Select the M=1 backend from positive output width and device SM count.
Int4GemvAmpereVariant selectInt4GemvAmpereVariant(int32_t N, int32_t smCount) noexcept;

/*!
 * @brief Compute one FP16 output row on SM87 from V2 INT4 fragments without repacking.
 *
 * A is [K] FP16 and fragW uses the CuTe DSL bN=128, bK=64 layout with padded N tiles.
 * Both require 16-byte alignment. The FP16 scales [K/128, N] and Out [N] require
 * two-byte alignment. M=1, group size=128, N>0 and K must be a positive multiple of 128.
 * The caller supplies the cached SM count and execution stream.
 * @return 0 on successful submission, -1 for invalid arguments or launch failure.
 */
int32_t launchInt4GemvAmpereM1(void const* A, void const* fragW, void const* scales, void* Out, int32_t N, int32_t K,
    int32_t smCount, cudaStream_t stream) noexcept;
} // namespace trt_edgellm::kernel
