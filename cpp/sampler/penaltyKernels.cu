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

#include "sampler/penaltyKernels.h"

#include "common/checkMacros.h"
#include "common/cudaUtils.h"

namespace trt_edgellm
{

bool operator==(PenaltyParams const& lhs, PenaltyParams const& rhs) noexcept
{
    return lhs.presence == rhs.presence && lhs.frequency == rhs.frequency && lhs.repetition == rhs.repetition;
}

bool operator!=(PenaltyParams const& lhs, PenaltyParams const& rhs) noexcept
{
    return !(lhs == rhs);
}

bool penaltyIsActive(PenaltyParams const& params) noexcept
{
    return params != PenaltyParams{};
}

namespace
{

constexpr int32_t kPENALTY_BLOCK_SIZE = 256;
static_assert(kPENALTY_BLOCK_SIZE >= kMaxPenaltyPathTokens, "one thread per path token");

constexpr int32_t kPRESENCE = 0;
constexpr int32_t kFREQUENCY = 1;
constexpr int32_t kREPETITION = 2;
constexpr int32_t kPARAMS_PER_SLOT = 3;

__device__ __forceinline__ float penalize(float logit, int32_t count, float presence, float frequency, float repetition)
{
    if (repetition != 1.0F)
    {
        logit = logit > 0.0F ? logit / repetition : logit * repetition;
    }
    return fminf(fmaxf(logit - frequency * static_cast<float>(count) - (count > 0 ? presence : 0.0F),
                     -kMaxPenalizedLogitMagnitude),
        kMaxPenalizedLogitMagnitude);
}

//! One block per logits row. Path tokens are gathered first so the table pass can add their counts; a path token the
//! table lacks is then penalized once, at its first position on the path.
__global__ void applyPenaltiesKernel(float* logits, int32_t vocabSize, int32_t rowsPerSlot, int32_t const* offsets,
    int32_t const* entries, float const* params, int32_t const* nodeTokenIds, int32_t const* parentIds,
    int32_t const* validCounts, int32_t const* fullToOutputVocab, int32_t fullVocabSize)
{
    __shared__ int32_t pathTokens[kMaxPenaltyPathTokens];
    __shared__ int32_t pathCounts[kMaxPenaltyPathTokens]; //!< Occurrences, at a token's first position only
    __shared__ int32_t pathInTable[kMaxPenaltyPathTokens];
    __shared__ int32_t pathLength;

    int32_t const row = static_cast<int32_t>(blockIdx.x);
    int32_t const slot = row / rowsPerSlot;
    int32_t const node = row - slot * rowsPerSlot;
    float const presence = params[slot * kPARAMS_PER_SLOT + kPRESENCE];
    float const frequency = params[slot * kPARAMS_PER_SLOT + kFREQUENCY];
    float const repetition = params[slot * kPARAMS_PER_SLOT + kREPETITION];
    if (presence == 0.0F && frequency == 0.0F && repetition == 1.0F)
    {
        return;
    }
    if (validCounts != nullptr && node >= validCounts[slot])
    {
        return;
    }

    int32_t const tid = static_cast<int32_t>(threadIdx.x);
    if (tid == 0)
    {
        int32_t length = 0;
        bool reachable = true;
        if (nodeTokenIds != nullptr)
        {
            int64_t const slotBase = static_cast<int64_t>(slot) * rowsPerSlot;
            int32_t current = node;
            while (current > 0)
            {
                if (length == kMaxPenaltyPathTokens)
                {
                    reachable = false;
                    break;
                }
                int32_t token = nodeTokenIds[slotBase + current];
                if (fullToOutputVocab != nullptr)
                {
                    token = token >= 0 && token < fullVocabSize ? fullToOutputVocab[token] : -1;
                }
                pathTokens[length++] = token >= 0 && token < vocabSize ? token : -1;
                int32_t const parent = parentIds == nullptr ? current - 1 : parentIds[slotBase + current];
                if (parent >= current)
                {
                    reachable = false;
                    break;
                }
                current = parent;
            }
        }
        pathLength = reachable ? length : -1;
    }
    __syncthreads();
    int32_t const length = pathLength;
    if (length < 0)
    {
        return;
    }

    if (tid < length)
    {
        int32_t const token = pathTokens[tid];
        int32_t count = 0;
        bool first = token >= 0;
        for (int32_t i = 0; i < length; ++i)
        {
            if (pathTokens[i] == token)
            {
                ++count;
                first = first && i >= tid;
            }
        }
        pathCounts[tid] = first ? count : 0;
        pathInTable[tid] = 0;
    }
    __syncthreads();

    float* rowLogits = logits + static_cast<int64_t>(row) * vocabSize;
    int32_t const end = offsets[slot + 1];
    for (int32_t entry = offsets[slot] + tid; entry < end; entry += kPENALTY_BLOCK_SIZE)
    {
        int32_t const token = entries[2 * entry];
        if (token < 0 || token >= vocabSize)
        {
            continue;
        }
        int32_t count = entries[2 * entry + 1];
        for (int32_t i = 0; i < length; ++i)
        {
            if (pathCounts[i] > 0 && pathTokens[i] == token)
            {
                count += pathCounts[i];
                pathInTable[i] = 1;
            }
        }
        rowLogits[token] = penalize(rowLogits[token], count, presence, frequency, repetition);
    }
    __syncthreads();

    if (tid < length && pathCounts[tid] > 0 && pathInTable[tid] == 0)
    {
        int32_t const token = pathTokens[tid];
        rowLogits[token] = penalize(rowLogits[token], pathCounts[tid], presence, frequency, repetition);
    }
}

} // namespace

void applyPenalties(rt::Tensor& logits, PenaltyTableView const& table, int32_t rowsPerSlot,
    PenaltyPathView const* paths, cudaStream_t stream)
{
    check::check(logits.getDeviceType() == rt::DeviceType::kGPU && logits.getDataType() == DataType::kFLOAT,
        "Penalized logits must be a GPU FP32 tensor");
    auto const shape = logits.getShape();
    check::check(shape.getNumDims() == 2, "Penalized logits must be [rows, vocab]");
    check::check(
        rowsPerSlot > 0 && table.slotCount >= 0 && shape[0] == static_cast<int64_t>(table.slotCount) * rowsPerSlot,
        "Penalized logits rows must be the table's slots times rowsPerSlot");
    check::check(table.offsets != nullptr && table.entries != nullptr && table.params != nullptr,
        "Penalty table pointers must be set");
    check::check(paths == nullptr || paths->nodeTokenIds != nullptr, "Penalty paths need their node tokens");
    check::check(paths == nullptr || paths->fullToOutputVocab == nullptr || paths->fullVocabSize > 0,
        "Penalty path vocabulary map needs its size");
    int32_t const rows = static_cast<int32_t>(shape[0]);
    if (rows == 0)
    {
        return;
    }

    applyPenaltiesKernel<<<rows, kPENALTY_BLOCK_SIZE, 0, stream>>>(logits.dataPointer<float>(),
        static_cast<int32_t>(shape[1]), rowsPerSlot, table.offsets, table.entries, table.params,
        paths == nullptr ? nullptr : paths->nodeTokenIds, paths == nullptr ? nullptr : paths->parentIds,
        paths == nullptr ? nullptr : paths->validCounts, paths == nullptr ? nullptr : paths->fullToOutputVocab,
        paths == nullptr ? 0 : paths->fullVocabSize);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace trt_edgellm
