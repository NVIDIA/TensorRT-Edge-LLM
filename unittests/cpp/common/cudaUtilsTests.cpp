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
#include "common/tensor.h"
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <numeric>
#include <vector>

using namespace trt_edgellm;

//! getDeviceMultiProcessorCount() must match a direct attribute query of the
//! current device and always be a usable persistent-grid size (>= 1).
//! The second call exercises the warm process cache path and must return
//! the same value.
TEST(CudaUtilsTest, MultiProcessorCountMatchesDeviceAttribute)
{
    int device = -1;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    int expected = 0;
    ASSERT_EQ(cudaDeviceGetAttribute(&expected, cudaDevAttrMultiProcessorCount, device), cudaSuccess);

    int32_t const cold = getDeviceMultiProcessorCount();
    EXPECT_EQ(cold, expected);
    EXPECT_GE(cold, 1);
    EXPECT_EQ(getDeviceMultiProcessorCount(), expected); // cached path
}

// Given ten device rows that hold their own indices and a three-row scratch
// When eight rows move up by one row
// Then every destination row holds its source row's original index and every other row keeps its own
TEST(CudaUtilsTest, MoveRowsUpCopiesOverlappingRowsThroughASmallerScratch)
{
    constexpr int32_t kRows = 10;
    constexpr int64_t kScratchRows = 3;
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    rt::Tensor rows({kRows}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32, "rows");
    rt::Tensor scratch({kScratchRows}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32, "scratch");
    rt::Tensor host({kRows}, rt::DeviceType::kCPU, trt_edgellm::DataType::kINT32, "host");
    int32_t* const hostRows = host.dataPointer<int32_t>();
    std::iota(hostRows, hostRows + kRows, 0);
    ASSERT_EQ(cudaMemcpyAsync(rows.rawPointer(), hostRows, kRows * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
        cudaSuccess);

    moveRowsUp(rows.dataPointer<int32_t>() + 1, rows.rawPointer(), 8, sizeof(int32_t), scratch.rawPointer(),
        kScratchRows, stream);

    ASSERT_EQ(cudaMemcpyAsync(hostRows, rows.rawPointer(), kRows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
        cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(std::vector<int32_t>(hostRows, hostRows + kRows), (std::vector<int32_t>{0, 0, 1, 2, 3, 4, 5, 6, 7, 9}));

    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}
