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

// A standalone library-contract probe, independent of Edge-LLM/GTest.
#include "errorInjectionApi.h"
#include <cstdio>
#include <cstring>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <initializer_list>
#include <thread>

namespace
{
int failures = 0;
void check(bool condition, char const* message)
{
    if (!condition)
    {
        std::fprintf(stderr, "PROBE_FAIL %s\n", message);
        ++failures;
    }
}
cudaError_t count()
{
    int count = -1;
    return cudaGetDeviceCount(&count);
}
void basic()
{
    clearCudaError();
    check(count() == cudaSuccess, "real CUDA baseline");
    {
        ScopedCudaError rule("cudaGetDeviceCount", "cudaErrorInvalidValue", "0");
        check(count() == cudaSuccess, "N0 disables injection");
    }
    for (char const* n : {"1", "2"})
    {
        ScopedCudaError rule("cudaGetDeviceCount", "cudaErrorInvalidValue", n);
        for (int call = 1; call <= 4; ++call)
            check(count() == (call == n[0] - '0' ? cudaErrorInvalidValue : cudaSuccess), "positive N is once only");
    }
    setCudaError("cudaGetDeviceCount", "cudaErrorInvalidValue", "2");
    check(count() == cudaSuccess, "N2 first success");
    setCudaError("cudaGetDeviceCount", "cudaErrorInvalidValue", "2");
    check(count() == cudaSuccess, "identical rearm resets before hit");
    check(count() == cudaErrorInvalidValue, "rearmed N2 hit");
    setCudaError("cudaGetDeviceCount", "cudaErrorInvalidValue", "2");
    check(count() == cudaSuccess, "identical rearm resets after hit");
    check(count() == cudaErrorInvalidValue, "rearmed N2 hit again");
    clearCudaError();
    setCudaError("cudaGetDeviceCount", "cudaErrorInvalidValue", "2");
    check(count() == cudaSuccess, "clear and immediate same set resets");
    check(count() == cudaErrorInvalidValue, "post-clear N2 hit");
    clearCudaError();
    check(count() == cudaSuccess, "clear forwards normally");
    {
        ScopedCudaError rule("cudaGetDeviceCount", "cudaErrorInvalidValue", "-1");
        for (int i = 0; i < 3; ++i)
            check(count() == cudaErrorInvalidValue, "-1 always fails");
    }
    check(count() == cudaSuccess, "scope clears");
    {
        ScopedCudaError rule("cuInit", "CUDA_ERROR_INVALID_VALUE", "1");
        check(cuInit(0) == CUDA_ERROR_INVALID_VALUE, "Driver injection");
        check(cuInit(0) == CUDA_SUCCESS, "Driver recovery");
    }
    {
        ScopedCudaError rule("cuModuleGetGlobal", "CUDA_ERROR_INVALID_VALUE", "1");
        CUdeviceptr ptr{};
        size_t size{};
        check(cuModuleGetGlobal(&ptr, &size, nullptr, "unused") == CUDA_ERROR_INVALID_VALUE, "Driver _v2 alias hit");
    }
    clearCudaError();
    cudaGetLastError();
    {
        ScopedCudaError rule("cudaGetDeviceCount", "cudaErrorInvalidValue", "1");
        check(count() == cudaErrorInvalidValue, "shadow injection");
        check(cudaPeekAtLastError() == cudaErrorInvalidValue, "peek shadow");
        check(cudaPeekAtLastError() == cudaErrorInvalidValue, "peek retains shadow");
        bool otherThreadSucceeded = false;
        std::thread other([&] { otherThreadSucceeded = cudaPeekAtLastError() == cudaSuccess; });
        other.join();
        check(otherThreadSucceeded, "shadow is thread local");
        check(cudaGetLastError() == cudaErrorInvalidValue, "get consumes shadow");
        check(cudaPeekAtLastError() == cudaSuccess, "get cleared shadow");
    }
    {
        ScopedCudaError rule("cudaGetDeviceCount", "cudaErrorInvalidValue", "1");
        check(cudaSetDevice(-1) == cudaErrorInvalidDevice, "safe real error");
        check(count() == cudaErrorInvalidValue, "synthetic error over real error");
        check(cudaGetLastError() == cudaErrorInvalidValue, "consume synthetic error first");
        check(cudaGetLastError() == cudaErrorInvalidDevice, "real last error survives shadow");
    }
    {
        ScopedCudaError rule("cudaGetDeviceCount", "cudaErrorInvalidValue", "-2");
        check(count() == cudaErrorInvalidValue, "-2 initial injection");
        check(cudaPeekAtLastError() == cudaErrorInvalidValue, "-2 diagnostic peek");
        check(cudaGetLastError() == cudaErrorInvalidValue, "-2 diagnostic get");
        check(cudaGetErrorName(cudaErrorInvalidValue) != nullptr, "-2 Runtime error name");
        check(cudaGetErrorString(cudaErrorInvalidValue) != nullptr, "-2 Runtime error string");
        char const* text{};
        check(cuGetErrorName(CUDA_ERROR_INVALID_VALUE, &text) == CUDA_SUCCESS, "-2 Driver error name");
        check(cuGetErrorString(CUDA_ERROR_INVALID_VALUE, &text) == CUDA_SUCCESS, "-2 Driver error string");
    }
    check(count() == cudaSuccess, "clear releases -2 latch");
    {
        ScopedCudaError rule("cudaGetLastError", "cudaErrorInvalidValue", "-2");
        check(cudaGetLastError() == cudaErrorInvalidValue, "diagnostic target first -2 injection");
        check(cudaGetLastError() == cudaSuccess, "diagnostic target -2 only injects once");
    }
    {
        ScopedCudaError rule("cuGetErrorName", "CUDA_ERROR_INVALID_VALUE", "-2");
        char const* text{};
        check(cuGetErrorName(CUDA_ERROR_INVALID_VALUE, &text) == CUDA_ERROR_INVALID_VALUE,
            "Driver diagnostic target first -2 injection");
        check(cuGetErrorName(CUDA_ERROR_INVALID_VALUE, &text) == CUDA_SUCCESS,
            "Driver diagnostic target -2 only injects once");
    }
    check(count() == cudaSuccess, "clear releases diagnostic -2 latch");
}
} // namespace

int main(int argc, char** argv)
{
    if (argc == 2 && std::strcmp(argv[1], "abort") == 0)
    {
        setCudaError("cudaGetDeviceCount", "cudaErrorInvalidValue", "-2");
        check(count() == cudaErrorInvalidValue, "-2 initial injection");
        cudaGetLastError(); // Consuming the shadow must not clear the global latch.
        int device{};
        cudaGetDevice(&device);
        std::fputs("PROBE_FAIL abort did not occur\n", stderr);
        return 1;
    }
    if (argc == 2 && std::strcmp(argv[1], "invalid") == 0)
    {
        count(); // The runner provides malformed configuration.
        return 1;
    }
    basic();
    std::printf("PROBE_RESULT failures=%d\n", failures);
    return failures != 0;
}
