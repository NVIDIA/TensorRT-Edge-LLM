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

#include "cuteDslLaunchCapture.h"

#if defined(EDGELLM_TEST_WRAP_CUTEDSL_LAUNCH) && CUDART_VERSION >= 12080

#include <algorithm>
#include <utility>

namespace cutedsl_launch_capture
{
namespace
{

thread_local bool gCaptureLaunchConfigs{false};
thread_local std::vector<LaunchConfigSnapshot> gLaunchConfigs;

std::vector<LaunchConfigSnapshot> endLaunchConfigCapture()
{
    gCaptureLaunchConfigs = false;
    std::vector<LaunchConfigSnapshot> result = std::move(gLaunchConfigs);
    gLaunchConfigs.clear();
    return result;
}

void captureLaunchConfig(cudaLaunchConfig_t const* config)
{
    if (!gCaptureLaunchConfigs)
    {
        return;
    }

    LaunchConfigSnapshot snapshot{config->gridDim, config->blockDim, config->dynamicSmemBytes, {}};
    snapshot.attrs.assign(config->attrs, config->attrs + config->numAttrs);
    gLaunchConfigs.emplace_back(std::move(snapshot));
}

} // namespace

ScopedLaunchConfigCapture::ScopedLaunchConfigCapture()
{
    gLaunchConfigs.clear();
    gCaptureLaunchConfigs = true;
}

ScopedLaunchConfigCapture::~ScopedLaunchConfigCapture()
{
    if (mActive)
    {
        (void) endLaunchConfigCapture();
    }
}

std::vector<LaunchConfigSnapshot> ScopedLaunchConfigCapture::finish()
{
    mActive = false;
    return endLaunchConfigCapture();
}

cudaLaunchAttribute const* findLaunchAttribute(LaunchConfigSnapshot const& config, cudaLaunchAttributeID const id)
{
    auto const it = std::find_if(
        config.attrs.begin(), config.attrs.end(), [id](cudaLaunchAttribute const& attr) { return attr.id == id; });
    return it == config.attrs.end() ? nullptr : &*it;
}

} // namespace cutedsl_launch_capture

extern "C" cudaError_t __real__cudaLaunchKernelEx(
    cudaLaunchConfig_t const* config, cudaKernel_t kernel, void** kernelParams);

extern "C" cudaError_t __wrap__cudaLaunchKernelEx(
    cudaLaunchConfig_t const* config, cudaKernel_t kernel, void** kernelParams)
{
    cutedsl_launch_capture::captureLaunchConfig(config);
    return __real__cudaLaunchKernelEx(config, kernel, kernelParams);
}

#endif // defined(EDGELLM_TEST_WRAP_CUTEDSL_LAUNCH) && CUDART_VERSION >= 12080
