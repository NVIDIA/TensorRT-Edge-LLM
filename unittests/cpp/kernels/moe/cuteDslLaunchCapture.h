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

#include <cuda_runtime.h>

#if defined(EDGELLM_TEST_WRAP_CUTEDSL_LAUNCH) && CUDART_VERSION >= 12080

#include <vector>

namespace cutedsl_launch_capture
{

//! One launch a CuTe DSL AOT wrapper made through _cudaLaunchKernelEx, which the test binary wraps.
struct LaunchConfigSnapshot
{
    dim3 gridDim;
    dim3 blockDim;
    size_t dynamicSmemBytes;
    std::vector<cudaLaunchAttribute> attrs;
};

//! Records the launches the calling thread makes until finish() or destruction.
class ScopedLaunchConfigCapture
{
public:
    ScopedLaunchConfigCapture();
    ScopedLaunchConfigCapture(ScopedLaunchConfigCapture const&) = delete;
    ScopedLaunchConfigCapture& operator=(ScopedLaunchConfigCapture const&) = delete;
    ~ScopedLaunchConfigCapture();

    std::vector<LaunchConfigSnapshot> finish();

private:
    bool mActive{true};
};

cudaLaunchAttribute const* findLaunchAttribute(LaunchConfigSnapshot const& config, cudaLaunchAttributeID id);

} // namespace cutedsl_launch_capture

#endif // defined(EDGELLM_TEST_WRAP_CUTEDSL_LAUNCH) && CUDART_VERSION >= 12080
