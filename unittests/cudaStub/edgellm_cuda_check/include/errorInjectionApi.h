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

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <unistd.h>

struct CudaNegativeTestCase
{
    char const* cudaErrFunc;
    char const* cudaErrVal;
    char const* cudaErrNum;
};

namespace edgellm_cuda_check_detail
{
// An environment generation lets the interposer see two identical consecutive
// rules, including clear/set when no CUDA call occurred in between.
inline void nextGeneration() noexcept
{
    static std::atomic<unsigned long long> sequence{0};
    timespec now{};
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0)
    {
        std::fputs("[EDGELLM_CUDA_CHECK] CONFIG_ERROR clock_gettime failed\n", stderr);
        std::abort();
    }
    char generation[128];
    std::snprintf(generation, sizeof(generation), "%ld:%lld:%ld:%llu", static_cast<long>(getpid()),
        static_cast<long long>(now.tv_sec), now.tv_nsec, ++sequence);
    if (setenv("EDGELLM_CUDA_CHECK_GENERATION", generation, 1) != 0)
    {
        std::fputs("[EDGELLM_CUDA_CHECK] CONFIG_ERROR setenv failed\n", stderr);
        std::abort();
    }
}

inline void setEnvironment(char const* key, char const* value) noexcept
{
    int result = value != nullptr && value[0] != '\0' ? setenv(key, value, 1) : unsetenv(key);
    if (result != 0)
    {
        std::fputs("[EDGELLM_CUDA_CHECK] CONFIG_ERROR environment update failed\n", stderr);
        std::abort();
    }
}
} // namespace edgellm_cuda_check_detail

// Updates are allowed only while no other host thread is calling CUDA.
// N = 0: disabled; N > 0: fail only call N; -1: always fail; -2: fail once, then abort on
// non-diagnostic CUDA calls. A fresh set always starts counting from zero.
inline void setCudaError(char const* function, char const* error, char const* number) noexcept
{
    if (function == nullptr || function[0] == '\0' || number == nullptr || number[0] == '\0')
    {
        std::fputs("[EDGELLM_CUDA_CHECK] CONFIG_ERROR function and number must be nonempty\n", stderr);
        std::abort();
    }
    using edgellm_cuda_check_detail::setEnvironment;
    setEnvironment("CUD_ERR_FUNC", function);
    setEnvironment("CUD_ERR_VAL", error);
    setEnvironment("CUD_ERR_NUM", number);
    edgellm_cuda_check_detail::nextGeneration();
}

inline void setCudaError(CudaNegativeTestCase const& testCase) noexcept
{
    setCudaError(testCase.cudaErrFunc, testCase.cudaErrVal, testCase.cudaErrNum);
}

inline void clearCudaError() noexcept
{
    using edgellm_cuda_check_detail::setEnvironment;
    setEnvironment("CUD_ERR_FUNC", nullptr);
    setEnvironment("CUD_ERR_VAL", nullptr);
    setEnvironment("CUD_ERR_NUM", nullptr);
    setEnvironment("CUD_ERR_FUNC_BAK", nullptr);
    edgellm_cuda_check_detail::nextGeneration();
}

// Single scope: destruction clears configuration; it does not restore an
// enclosing rule. Helpers must not replace another active scope's rule.
class ScopedCudaError
{
public:
    explicit ScopedCudaError(char const* function, char const* error, char const* number) noexcept
    {
        setCudaError(function, error, number);
    }
    explicit ScopedCudaError(CudaNegativeTestCase const& testCase) noexcept
    {
        setCudaError(testCase);
    }
    ~ScopedCudaError() noexcept
    {
        clearCudaError();
    }
    ScopedCudaError(ScopedCudaError const&) = delete;
    ScopedCudaError& operator=(ScopedCudaError const&) = delete;
    ScopedCudaError(ScopedCudaError&&) = delete;
    ScopedCudaError& operator=(ScopedCudaError&&) = delete;
};
