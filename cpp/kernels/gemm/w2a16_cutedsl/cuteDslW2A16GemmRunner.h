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
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

#if defined(CUTE_DSL_W2A16_GEMM_ENABLED)
namespace trt_edgellm
{
//! Contiguous current-device buffers; all pointers must be 16-byte aligned.
struct CuteDslW2A16GemmParams
{
    int32_t m{};
    int32_t n{};
    int32_t k{};
    void const* input{};  //!< BF16 [M,K].
    void const* values{}; //!< Byte payload [N/B,K/256,B,64], B=128 when N%128=0, otherwise 8.
    void const* bases{};  //!< FP16 bases [K/256,N], stored without N padding.
    void const* lookup{}; //!< BF16 [256,8] IQ2_XXS magnitude table (4096 bytes, prepare.make_lookup_table).
    void* output{};       //!< BF16 [M,N]; must not overlap inputs or workspace.
};

//! Standalone IQ2_XXS dense runner for the Blackwell family (SM100/103/110: B200, GB300, Thor) and Blackwell
//! GeForce/GB10 (SM120/121). CMake defines CUTE_DSL_W2A16_GEMM_BLACKWELL and/or CUTE_DSL_W2A16_GEMM_BLACKWELL_GEFORCE
//! from the families the linked CuTe DSL artifact was built for; the artifact must hold the object of the running SM. M
//! <= 8 runs the CUDA small-M kernel unless a route measured faster on Thor exists. Kernel modules remain resident for
//! the process lifetime.
class CuteDslW2A16GemmRunner
{
public:
    //! Admission: 1 <= M <= 65536, N % 8 == 0, N <= 65535 * 64, K % 256 == 0, and smVersion of a family the linked
    //! artifact was built for; any SM count. No CUDA calls or pointer access. The dispatch was measured on Thor and
    //! stays correct elsewhere.
    static bool canImplement(int32_t m, int32_t n, int32_t k, int32_t smVersion) noexcept;
    //! FP32 split-K scratch bytes for the current device, zero for no split or unsupported shapes.
    //! Allocate 256-byte aligned scratch; concurrent calls require disjoint scratch/output.
    static size_t getWorkspaceSize(int32_t m, int32_t n, int32_t k) noexcept;
    //! Preload before capture: loads the selected variant's module (the first call for each variant must be uncaptured)
    //! and resolves the selector table of the small-M MMA routes.
    static bool ensureKernelModules(CuteDslW2A16GemmParams const& params, cudaStream_t stream) noexcept;
    //! Enqueue into `stream`; requires prior preload. Rejects null pointers and undersized workspace; alignment,
    //! non-overlap and device ownership are caller preconditions. No allocation, compilation, module loading or host
    //! synchronization during run/replay. Returns a CUDA error code, zero on success.
    int32_t run(CuteDslW2A16GemmParams const& params, void* workspace, size_t workspaceBytes,
        cudaStream_t stream) const noexcept;
};
} // namespace trt_edgellm
#endif
