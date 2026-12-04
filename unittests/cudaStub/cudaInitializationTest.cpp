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
#include "errorInjectionApi.h"

#include <gtest/gtest.h>
#include <stdexcept>
#include <string>

namespace
{

using trt_edgellm::getSMVersion;
using trt_edgellm::rt::DeviceType;
using trt_edgellm::rt::Tensor;

class CudaStubInitializationTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        // Injection must not overlap another host thread's CUDA calls. These
        // cases execute one operation at a time in a dedicated runner process.
        clearCudaError();
        int deviceCount{0};
        ASSERT_EQ(cudaSuccess, cudaGetDeviceCount(&deviceCount));
        ASSERT_GT(deviceCount, 0) << "These tests require a working standard CUDA GPU backend";
        ASSERT_EQ(cudaSuccess, cudaSetDevice(0));
        ASSERT_EQ(cudaSuccess, cudaFree(nullptr));
        // Keep getSMVersion's process-local cache cold until the injected operation.
        cudaDeviceProp properties{};
        ASSERT_EQ(cudaSuccess, cudaGetDeviceProperties(&properties, 0));
        mSMVersion = properties.major * 10 + properties.minor;
        ASSERT_GT(mSMVersion, 0);
    }

    void TearDown() override
    {
        clearCudaError();
    }

    static void recordInjection(char const* api, char const* error, int nthCall)
    {
        // The process runner checks these properties against the checker log.
        // A passing exception assertion alone cannot prove injection occurred.
        RecordProperty("cuda_stub_api", api);
        RecordProperty("cuda_stub_error", error);
        RecordProperty("cuda_stub_n", nthCall);
        RecordProperty("cuda_stub_expected_hits", 1);
    }

    template <typename Operation>
    static void expectCudaFailure(
        Operation&& operation, char const* api, cudaError_t error, char const* expressionFragment = nullptr)
    {
        try
        {
            operation();
            ADD_FAILURE() << "Expected injected failure from " << api
                          << "; run this executable through the CUDA stub runner";
        }
        catch (std::runtime_error const& exception)
        {
            std::string const message{exception.what()};
            EXPECT_NE(message.find("CUDA runtime error in "), std::string::npos) << message;
            EXPECT_NE(message.find(api), std::string::npos) << message;
            EXPECT_NE(message.find(cudaGetErrorString(error)), std::string::npos) << message;
            if (expressionFragment != nullptr)
            {
                EXPECT_NE(message.find(expressionFragment), std::string::npos) << message;
            }
        }
        catch (...)
        {
            ADD_FAILURE() << "Expected std::runtime_error from Edge-LLM CUDA_CHECK";
        }
    }

    static void expectTensorInitialization(DeviceType deviceType)
    {
        // Run after the injection scope has ended, including resource cleanup.
        Tensor tensor({16}, deviceType, trt_edgellm::DataType::kFLOAT, "cuda_stub_recovery");
        EXPECT_NE(tensor.rawPointer(), nullptr);
        EXPECT_TRUE(tensor.getOwnMemory());
        EXPECT_EQ(tensor.getMemoryCapacity(), static_cast<int64_t>(16 * sizeof(float)));
        EXPECT_EQ(tensor.getDeviceType(), deviceType);
    }

    int mSMVersion{0};
};

TEST_F(CudaStubInitializationTest, DeviceQueryFailure)
{
    // Given a ready device and a one-shot cudaErrorInitializationError on the first cudaGetDevice,
    // When getSMVersion() queries the device,
    // Then it throws a CUDA_CHECK runtime_error naming cudaGetDevice and that error, and the next query in and after
    // the injection scope returns the true SM version.
    recordInjection("cudaGetDevice", "cudaErrorInitializationError", 1);
    {
        ScopedCudaError injection("cudaGetDevice", "cudaErrorInitializationError", "1");
        expectCudaFailure([] { (void) getSMVersion(); }, "cudaGetDevice", cudaErrorInitializationError);
        // Positive N means one failure, not a repeating error every N calls.
        EXPECT_EQ(getSMVersion(), mSMVersion);
    }
    EXPECT_EQ(getSMVersion(), mSMVersion);
}

TEST_F(CudaStubInitializationTest, SecondCapabilityQueryFailure)
{
    // Given a ready device and a one-shot cudaErrorInvalidValue on the second cudaDeviceGetAttribute call,
    // When getSMVersion() queries the major and then minor compute capability,
    // Then it throws a CUDA_CHECK runtime_error from the smMinor query, and the next query in and after the injection
    // scope returns the true SM version.
    recordInjection("cudaDeviceGetAttribute", "cudaErrorInvalidValue", 2);
    {
        ScopedCudaError injection("cudaDeviceGetAttribute", "cudaErrorInvalidValue", "2");
        // getSMVersion queries major first, then minor. Verify the second call
        // failed rather than merely accepting any initialization exception.
        expectCudaFailure([] { (void) getSMVersion(); }, "cudaDeviceGetAttribute", cudaErrorInvalidValue, "smMinor");
        EXPECT_EQ(getSMVersion(), mSMVersion);
    }
    EXPECT_EQ(getSMVersion(), mSMVersion);
}

TEST_F(CudaStubInitializationTest, DeviceTensorAllocationFailure)
{
    // Given a ready device and a one-shot cudaErrorMemoryAllocation on the first cudaMalloc,
    // When a GPU Tensor is constructed,
    // Then construction throws a CUDA_CHECK runtime_error naming cudaMalloc and that error, and a GPU Tensor
    // constructed after the injection scope owns a non-null allocation of the requested capacity.
    recordInjection("cudaMalloc", "cudaErrorMemoryAllocation", 1);
    {
        ScopedCudaError injection("cudaMalloc", "cudaErrorMemoryAllocation", "1");
        expectCudaFailure([] { Tensor tensor({16}, DeviceType::kGPU, trt_edgellm::DataType::kFLOAT); }, "cudaMalloc",
            cudaErrorMemoryAllocation);
    }
    EXPECT_NO_THROW(expectTensorInitialization(DeviceType::kGPU));
}

TEST_F(CudaStubInitializationTest, HostTensorAllocationFailure)
{
    // Given a ready device and a one-shot cudaErrorMemoryAllocation on the first cudaMallocHost,
    // When a CPU Tensor is constructed,
    // Then construction throws a CUDA_CHECK runtime_error naming cudaMallocHost and that error, and a CPU Tensor
    // constructed after the injection scope owns a non-null pinned allocation of the requested capacity.
    recordInjection("cudaMallocHost", "cudaErrorMemoryAllocation", 1);
    {
        ScopedCudaError injection("cudaMallocHost", "cudaErrorMemoryAllocation", "1");
        expectCudaFailure([] { Tensor tensor({16}, DeviceType::kCPU, trt_edgellm::DataType::kFLOAT); },
            "cudaMallocHost", cudaErrorMemoryAllocation);
    }
    EXPECT_NO_THROW(expectTensorInitialization(DeviceType::kCPU));
}

} // namespace
