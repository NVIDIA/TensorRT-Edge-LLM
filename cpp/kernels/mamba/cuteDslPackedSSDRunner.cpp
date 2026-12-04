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

#if defined(CUTE_DSL_SSD_ENABLED)

#include "cuteDslSSDRunner.h"

#include "common/logger.h"

#include <array>
#include <limits>
#include <type_traits>

namespace trt_edgellm
{
namespace
{
constexpr size_t kALIGNMENT{256};
constexpr int32_t kCHUNK_SIZE{128};
constexpr int32_t kMAX_GRID_DIM{65535};

bool isPackedArtifactSm([[maybe_unused]] int32_t smVersion)
{
#if defined(CUTE_DSL_SSD_ARTIFACT_SMS)
    return detail::isArtifactSm(smVersion, {CUTE_DSL_SSD_ARTIFACT_SMS});
#endif
    return false;
}

struct PackedWorkspace
{
    size_t prefix{};
    size_t delta{};
    size_t states{};
    size_t previous{};
    size_t cb{};
    size_t bytes{};
    int32_t chunks{};
};

PackedWorkspace packedWorkspace(
    int32_t batch, int32_t tokens, int32_t heads, int32_t dim, int32_t state, int32_t groups)
{
    PackedWorkspace result{};
    if (batch <= 0 || batch > kMAX_GRID_DIM || tokens <= 0 || heads <= 0 || heads > kMAX_GRID_DIM || groups <= 0
        || heads % groups != 0 || (dim != 64 && dim != 80 && dim != 128) || (state != 64 && state != 128))
    {
        LOG_ERROR(
            "CuTe DSL packed SSD: invalid workspace dimensions: batch=%d tokens=%d heads=%d dim=%d state=%d "
            "groups=%d; require batch and heads in [1, %d], tokens > 0, groups > 0, heads divisible by groups, "
            "dim in {64, 80, 128}, and state in {64, 128}",
            batch, tokens, heads, dim, state, groups, kMAX_GRID_DIM);
        return result;
    }
    int64_t const chunks = static_cast<int64_t>(tokens) / kCHUNK_SIZE + batch;
    result.chunks = static_cast<int32_t>(chunks);
    auto reserve = [&](size_t elements) {
        size_t const offset = result.bytes;
        result.bytes += (elements * sizeof(float) + kALIGNMENT - 1) / kALIGNMENT * kALIGNMENT;
        return offset;
    };
    size_t const scanElements = static_cast<size_t>(chunks) * heads * kCHUNK_SIZE;
    size_t const stateElements = static_cast<size_t>(chunks) * heads * dim * state;
    result.prefix = reserve(scanElements);
    result.delta = reserve(scanElements);
    result.states = reserve(stateElements);
    result.previous = reserve(stateElements);
    result.cb = reserve(static_cast<size_t>(chunks) * groups * kCHUNK_SIZE * kCHUNK_SIZE);
    return result;
}

size_t packedScratchBytes(int32_t totalTokens, int32_t nheads)
{
    size_t const elements = static_cast<size_t>(totalTokens) * nheads;
    if (elements > (std::numeric_limits<size_t>::max() / 2 - kALIGNMENT) / sizeof(float))
    {
        return 0;
    }
    size_t const bytes = elements * sizeof(float);
    return (bytes + kALIGNMENT - 1) / kALIGNMENT * kALIGNMENT;
}

bool alignedPointer(void const* pointer)
{
    return pointer != nullptr && reinterpret_cast<uintptr_t>(pointer) % 16 == 0;
}
} // namespace

bool CuteDslSSDRunner::canImplementPackedStatePool(
    [[maybe_unused]] int32_t dim, [[maybe_unused]] int32_t dstate, int32_t smVersion, [[maybe_unused]] bool dtSoftplus)
{
    if (!isPackedArtifactSm(smVersion))
    {
        return false;
    }
#if defined(CUTE_DSL_SSD_PACKED_ENABLED)
    if (smVersion == 80 || smVersion == 86 || smVersion == 87 || smVersion == 89 || smVersion == 90)
    {
#if !defined(CUTE_DSL_SSD_PACKED_NO_SOFTPLUS_ENABLED)
        if (!dtSoftplus)
        {
            return false;
        }
#endif
        return (dim == 64 || dim == 80 || dim == 128) && (dstate == 64 || dstate == 128);
    }
#endif
#if defined(CUTE_DSL_SSD_SM12X_ENABLED)
#if !defined(CUTE_DSL_SSD_SM12X_NO_SOFTPLUS_ENABLED)
    if (!dtSoftplus)
    {
        return false;
    }
#endif
    return (smVersion == 120 || smVersion == 121) && (dim == 64 || dim == 80 || dim == 128)
        && (dstate == 64 || dstate == 128);
#else
    return false;
#endif
}

size_t CuteDslSSDRunner::getPackedWorkspaceSize(
    int32_t batch, int32_t totalTokens, int32_t nheads, int32_t dim, int32_t dstate, int32_t ngroups, int32_t smVersion)
{
    if (smVersion == 120 || smVersion == 121)
    {
        return getPackedWorkspaceSize(totalTokens, nheads);
    }
    return packedWorkspace(batch, totalTokens, nheads, dim, dstate, ngroups).bytes;
}

size_t CuteDslSSDRunner::getPackedWorkspaceSize(int32_t totalTokens, int32_t nheads)
{
    if (totalTokens <= 0 || nheads <= 0)
    {
        return 0;
    }
    return 2 * packedScratchBytes(totalTokens, nheads);
}

#if defined(CUTE_DSL_SSD_SM12X_ENABLED) || defined(CUTE_DSL_SSD_PACKED_ENABLED)
namespace
{
// All descriptor dimensions are dynamic; only the innermost stride is implicit.
template <typename Tensor, size_t Rank>
Tensor makePackedTensor(void* pointer, std::array<int32_t, Rank> const& shape)
{
    static_assert(Rank == std::extent_v<decltype(Tensor::dynamic_shapes)>);
    Tensor tensor{};
    tensor.data = pointer;
    for (size_t i = 0; i < Rank; ++i)
    {
        tensor.dynamic_shapes[i] = shape[i];
    }
    if constexpr (Rank > 1)
    {
        static_assert(Rank - 1 == std::extent_v<decltype(Tensor::dynamic_strides)>);
        int64_t stride{1};
        for (size_t i = Rank - 1; i > 0; --i)
        {
            stride *= shape[i];
            tensor.dynamic_strides[i - 1] = stride;
        }
    }
    return tensor;
}

#if defined(CUTE_DSL_SSD_PACKED_ENABLED)
template <typename ModuleT, typename XT, typename DtT, typename AT, typename BT, typename CT, typename DT,
    typename BiasT, typename CuT, typename IndicesT, typename StateT, typename OutputT, typename PrefixT,
    typename DeltaT, typename StatesT, typename PreviousT, typename CBT>
auto makePackedSSDLaunch(int32_t (*launchFunction)(ModuleT*, XT*, DtT*, AT*, BT*, CT*, DT*, BiasT*, CuT*, IndicesT*,
    StateT*, OutputT*, PrefixT*, DeltaT*, StatesT*, PreviousT*, CBT*, cudaStream_t))
{
    struct Wrapper
    {
        using Module [[maybe_unused]] = ModuleT;
        using X [[maybe_unused]] = XT;
        using Dt [[maybe_unused]] = DtT;
        using A [[maybe_unused]] = AT;
        using B [[maybe_unused]] = BT;
        using C [[maybe_unused]] = CT;
        using D [[maybe_unused]] = DT;
        using Bias [[maybe_unused]] = BiasT;
        using Cu [[maybe_unused]] = CuT;
        using Indices [[maybe_unused]] = IndicesT;
        using State [[maybe_unused]] = StateT;
        using Output [[maybe_unused]] = OutputT;
        using Prefix [[maybe_unused]] = PrefixT;
        using Delta [[maybe_unused]] = DeltaT;
        using States [[maybe_unused]] = StatesT;
        using Previous [[maybe_unused]] = PreviousT;
        using CB [[maybe_unused]] = CBT;

        decltype(launchFunction) const function;
    };
    return Wrapper{launchFunction};
}

template <auto Load, auto Unload, typename Launch>
int32_t runPackedFiveKernelVariant(
    PackedSSDParams const& params, cudaStream_t stream, char const* moduleName, Launch launch)
{
    auto const layout
        = packedWorkspace(params.batch, params.totalTokens, params.nheads, params.dim, params.dstate, params.ngroups);
    if (layout.bytes == 0 || layout.chunks > kMAX_GRID_DIM || params.workspaceSize < layout.bytes)
    {
        return -1;
    }
    static detail::LazyKernelModule<typename Launch::Module> sModule;
    if (!detail::ensureModuleLoaded<Load, Unload>(sModule, moduleName, stream))
    {
        return -1;
    }
    auto x = makePackedTensor<typename Launch::X>(params.x, std::array{params.totalTokens, params.nheads, params.dim});
    auto dt = makePackedTensor<typename Launch::Dt>(params.dt, std::array{params.totalTokens, params.nheads});
    auto a = makePackedTensor<typename Launch::A>(params.A, std::array{params.nheads});
    auto b
        = makePackedTensor<typename Launch::B>(params.B, std::array{params.totalTokens, params.ngroups, params.dstate});
    auto c
        = makePackedTensor<typename Launch::C>(params.C, std::array{params.totalTokens, params.ngroups, params.dstate});
    auto d = makePackedTensor<typename Launch::D>(params.D, std::array{params.nheads});
    auto bias = makePackedTensor<typename Launch::Bias>(params.dtBias, std::array{params.nheads});
    auto cu = makePackedTensor<typename Launch::Cu>(params.cuSeqlens, std::array{params.batch + 1});
    auto indices = makePackedTensor<typename Launch::Indices>(params.stateIndices, std::array{params.batch});
    auto state = makePackedTensor<typename Launch::State>(
        params.state, std::array{params.stateSlots, params.nheads, params.dim, params.dstate});
    auto output = makePackedTensor<typename Launch::Output>(
        params.output, std::array{params.totalTokens, params.nheads, params.dim});
    auto* scratch = static_cast<char*>(params.workspace);
    auto prefix = makePackedTensor<typename Launch::Prefix>(
        scratch + layout.prefix, std::array{1, params.nheads, layout.chunks, kCHUNK_SIZE});
    auto delta = makePackedTensor<typename Launch::Delta>(
        scratch + layout.delta, std::array{1, params.nheads, layout.chunks, kCHUNK_SIZE});
    auto states = makePackedTensor<typename Launch::States>(
        scratch + layout.states, std::array{1, layout.chunks, params.nheads, params.dim, params.dstate});
    auto previous = makePackedTensor<typename Launch::Previous>(
        scratch + layout.previous, std::array{1, layout.chunks, params.nheads, params.dim, params.dstate});
    auto cb = makePackedTensor<typename Launch::CB>(
        scratch + layout.cb, std::array{1, layout.chunks, params.ngroups, kCHUNK_SIZE, kCHUNK_SIZE});
    return launch.function(&sModule.module, &x, &dt, &a, &b, &c, &d, &bias, &cu, &indices, &state, &output, &prefix,
        &delta, &states, &previous, &cb, stream);
}
#endif

#if defined(CUTE_DSL_SSD_SM12X_ENABLED)
template <auto Load, auto Unload, int32_t ScanGroupSize, typename Module, typename X, typename Dt, typename A,
    typename B, typename C, typename D, typename Bias, typename CuSeqlens, typename StateIndices, typename State,
    typename Output, typename Delta, typename Prefix>
int32_t runPackedVariant(PackedSSDParams const& params, cudaStream_t stream, size_t scratchBytes,
    char const* moduleName,
    int32_t (*launch)(Module*, X*, Dt*, A*, B*, C*, D*, Bias*, CuSeqlens*, StateIndices*, State*, Output*, Delta*,
        Prefix*, cudaStream_t))
{
    static_assert(ScanGroupSize > 0);
    if (params.totalTokens / ScanGroupSize + params.batch > kMAX_GRID_DIM)
    {
        return -1;
    }
    static detail::LazyKernelModule<Module> sModule;
    if (!detail::ensureModuleLoaded<Load, Unload>(sModule, moduleName, stream))
    {
        return -1;
    }
    auto x = makePackedTensor<X>(params.x, std::array{params.totalTokens, params.nheads, params.dim});
    auto dt = makePackedTensor<Dt>(params.dt, std::array{params.totalTokens, params.nheads});
    auto a = makePackedTensor<A>(params.A, std::array{params.nheads});
    auto b = makePackedTensor<B>(params.B, std::array{params.totalTokens, params.ngroups, params.dstate});
    auto c = makePackedTensor<C>(params.C, std::array{params.totalTokens, params.ngroups, params.dstate});
    auto d = makePackedTensor<D>(params.D, std::array{params.nheads});
    auto bias = makePackedTensor<Bias>(params.dtBias, std::array{params.nheads});
    auto cu = makePackedTensor<CuSeqlens>(params.cuSeqlens, std::array{params.batch + 1});
    auto indices = makePackedTensor<StateIndices>(params.stateIndices, std::array{params.batch});
    auto state = makePackedTensor<State>(
        params.state, std::array{params.stateSlots, params.nheads, params.dim, params.dstate});
    auto output = makePackedTensor<Output>(params.output, std::array{params.totalTokens, params.nheads, params.dim});
    auto delta = makePackedTensor<Delta>(params.workspace, std::array{params.totalTokens, params.nheads});
    auto prefix = makePackedTensor<Prefix>(
        static_cast<char*>(params.workspace) + scratchBytes, std::array{params.totalTokens, params.nheads});
    return launch(
        &sModule.module, &x, &dt, &a, &b, &c, &d, &bias, &cu, &indices, &state, &output, &delta, &prefix, stream);
}

#endif
} // namespace
#endif

int32_t CuteDslSSDRunner::runPacked(PackedSSDParams const& params, cudaStream_t stream)
{
    if (!canImplementPackedStatePool(params.dim, params.dstate, params.smVersion, params.dtSoftplus)
        || stream == nullptr || params.totalTokens < 0 || params.batch < 0 || params.batch > kMAX_GRID_DIM
        || params.stateSlots < params.batch || params.nheads <= 0 || params.nheads > kMAX_GRID_DIM
        || params.ngroups <= 0 || params.nheads % params.ngroups != 0)
    {
        return -1;
    }
    if (params.totalTokens == 0)
    {
        return 0;
    }
    size_t const scratchBytes = packedScratchBytes(params.totalTokens, params.nheads);
    if (params.batch == 0 || scratchBytes == 0 || params.workspaceSize < 2 * scratchBytes || !alignedPointer(params.x)
        || !alignedPointer(params.dt) || !alignedPointer(params.A) || !alignedPointer(params.B)
        || !alignedPointer(params.C) || !alignedPointer(params.D) || !alignedPointer(params.dtBias)
        || !alignedPointer(params.cuSeqlens) || !alignedPointer(params.stateIndices) || !alignedPointer(params.state)
        || !alignedPointer(params.output) || !alignedPointer(params.workspace))
    {
        return -1;
    }
#if defined(CUTE_DSL_SSD_PACKED_ENABLED)
    if (params.smVersion <= 90)
    {
        if (params.dim == 64 && params.dstate == 64)
        {
#if defined(CUTE_DSL_SSD_PACKED_NO_SOFTPLUS_ENABLED)
            if (!params.dtSoftplus)
            {
                return runPackedFiveKernelVariant<ssd_prefill_packed_d64_n64_no_softplus_Kernel_Module_Load,
                    ssd_prefill_packed_d64_n64_no_softplus_Kernel_Module_Unload>(params, stream,
                    "ssd_prefill_packed_d64_n64_no_softplus",
                    makePackedSSDLaunch(cute_dsl_ssd_prefill_packed_d64_n64_no_softplus_wrapper));
            }
#endif
            return runPackedFiveKernelVariant<ssd_prefill_packed_d64_n64_Kernel_Module_Load,
                ssd_prefill_packed_d64_n64_Kernel_Module_Unload>(params, stream, "ssd_prefill_packed_d64_n64",
                makePackedSSDLaunch(cute_dsl_ssd_prefill_packed_d64_n64_wrapper));
        }
        if (params.dim == 64 && params.dstate == 128)
        {
#if defined(CUTE_DSL_SSD_PACKED_NO_SOFTPLUS_ENABLED)
            if (!params.dtSoftplus)
            {
                return runPackedFiveKernelVariant<ssd_prefill_packed_d64_n128_no_softplus_Kernel_Module_Load,
                    ssd_prefill_packed_d64_n128_no_softplus_Kernel_Module_Unload>(params, stream,
                    "ssd_prefill_packed_d64_n128_no_softplus",
                    makePackedSSDLaunch(cute_dsl_ssd_prefill_packed_d64_n128_no_softplus_wrapper));
            }
#endif
            return runPackedFiveKernelVariant<ssd_prefill_packed_d64_n128_Kernel_Module_Load,
                ssd_prefill_packed_d64_n128_Kernel_Module_Unload>(params, stream, "ssd_prefill_packed_d64_n128",
                makePackedSSDLaunch(cute_dsl_ssd_prefill_packed_d64_n128_wrapper));
        }
        if (params.dim == 80 && params.dstate == 64)
        {
#if defined(CUTE_DSL_SSD_PACKED_NO_SOFTPLUS_ENABLED)
            if (!params.dtSoftplus)
            {
                return runPackedFiveKernelVariant<ssd_prefill_packed_d80_n64_no_softplus_Kernel_Module_Load,
                    ssd_prefill_packed_d80_n64_no_softplus_Kernel_Module_Unload>(params, stream,
                    "ssd_prefill_packed_d80_n64_no_softplus",
                    makePackedSSDLaunch(cute_dsl_ssd_prefill_packed_d80_n64_no_softplus_wrapper));
            }
#endif
            return runPackedFiveKernelVariant<ssd_prefill_packed_d80_n64_Kernel_Module_Load,
                ssd_prefill_packed_d80_n64_Kernel_Module_Unload>(params, stream, "ssd_prefill_packed_d80_n64",
                makePackedSSDLaunch(cute_dsl_ssd_prefill_packed_d80_n64_wrapper));
        }
        if (params.dim == 80 && params.dstate == 128)
        {
#if defined(CUTE_DSL_SSD_PACKED_NO_SOFTPLUS_ENABLED)
            if (!params.dtSoftplus)
            {
                return runPackedFiveKernelVariant<ssd_prefill_packed_d80_n128_no_softplus_Kernel_Module_Load,
                    ssd_prefill_packed_d80_n128_no_softplus_Kernel_Module_Unload>(params, stream,
                    "ssd_prefill_packed_d80_n128_no_softplus",
                    makePackedSSDLaunch(cute_dsl_ssd_prefill_packed_d80_n128_no_softplus_wrapper));
            }
#endif
            return runPackedFiveKernelVariant<ssd_prefill_packed_d80_n128_Kernel_Module_Load,
                ssd_prefill_packed_d80_n128_Kernel_Module_Unload>(params, stream, "ssd_prefill_packed_d80_n128",
                makePackedSSDLaunch(cute_dsl_ssd_prefill_packed_d80_n128_wrapper));
        }
        if (params.dim == 128 && params.dstate == 64)
        {
#if defined(CUTE_DSL_SSD_PACKED_NO_SOFTPLUS_ENABLED)
            if (!params.dtSoftplus)
            {
                return runPackedFiveKernelVariant<ssd_prefill_packed_d128_n64_no_softplus_Kernel_Module_Load,
                    ssd_prefill_packed_d128_n64_no_softplus_Kernel_Module_Unload>(params, stream,
                    "ssd_prefill_packed_d128_n64_no_softplus",
                    makePackedSSDLaunch(cute_dsl_ssd_prefill_packed_d128_n64_no_softplus_wrapper));
            }
#endif
            return runPackedFiveKernelVariant<ssd_prefill_packed_d128_n64_Kernel_Module_Load,
                ssd_prefill_packed_d128_n64_Kernel_Module_Unload>(params, stream, "ssd_prefill_packed_d128_n64",
                makePackedSSDLaunch(cute_dsl_ssd_prefill_packed_d128_n64_wrapper));
        }
        if (params.dim == 128 && params.dstate == 128)
        {
#if defined(CUTE_DSL_SSD_PACKED_NO_SOFTPLUS_ENABLED)
            if (!params.dtSoftplus)
            {
                return runPackedFiveKernelVariant<ssd_prefill_packed_d128_n128_no_softplus_Kernel_Module_Load,
                    ssd_prefill_packed_d128_n128_no_softplus_Kernel_Module_Unload>(params, stream,
                    "ssd_prefill_packed_d128_n128_no_softplus",
                    makePackedSSDLaunch(cute_dsl_ssd_prefill_packed_d128_n128_no_softplus_wrapper));
            }
#endif
            return runPackedFiveKernelVariant<ssd_prefill_packed_d128_n128_Kernel_Module_Load,
                ssd_prefill_packed_d128_n128_Kernel_Module_Unload>(params, stream, "ssd_prefill_packed_d128_n128",
                makePackedSSDLaunch(cute_dsl_ssd_prefill_packed_d128_n128_wrapper));
        }
    }
#endif
#if defined(CUTE_DSL_SSD_SM12X_ENABLED)
    if (params.dim == 64 && params.dstate == 64)
    {
#if defined(CUTE_DSL_SSD_SM12X_NO_SOFTPLUS_ENABLED)
        if (!params.dtSoftplus)
        {
            return runPackedVariant<ssd_prefill_sm12x_d64_n64_no_softplus_Kernel_Module_Load,
                ssd_prefill_sm12x_d64_n64_no_softplus_Kernel_Module_Unload,
                ssd_prefill_sm12x_d64_n64_no_softplus_kSCAN_GROUP_SIZE>(params, stream, scratchBytes,
                "ssd_prefill_sm12x_d64_n64_no_softplus", cute_dsl_ssd_prefill_sm12x_d64_n64_no_softplus_wrapper);
        }
#endif
        return runPackedVariant<ssd_prefill_sm12x_d64_n64_Kernel_Module_Load,
            ssd_prefill_sm12x_d64_n64_Kernel_Module_Unload, ssd_prefill_sm12x_d64_n64_kSCAN_GROUP_SIZE>(
            params, stream, scratchBytes, "ssd_prefill_sm12x_d64_n64", cute_dsl_ssd_prefill_sm12x_d64_n64_wrapper);
    }
    if (params.dim == 64 && params.dstate == 128)
    {
#if defined(CUTE_DSL_SSD_SM12X_NO_SOFTPLUS_ENABLED)
        if (!params.dtSoftplus)
        {
            return runPackedVariant<ssd_prefill_sm12x_d64_n128_no_softplus_Kernel_Module_Load,
                ssd_prefill_sm12x_d64_n128_no_softplus_Kernel_Module_Unload,
                ssd_prefill_sm12x_d64_n128_no_softplus_kSCAN_GROUP_SIZE>(params, stream, scratchBytes,
                "ssd_prefill_sm12x_d64_n128_no_softplus", cute_dsl_ssd_prefill_sm12x_d64_n128_no_softplus_wrapper);
        }
#endif
        return runPackedVariant<ssd_prefill_sm12x_d64_n128_Kernel_Module_Load,
            ssd_prefill_sm12x_d64_n128_Kernel_Module_Unload, ssd_prefill_sm12x_d64_n128_kSCAN_GROUP_SIZE>(
            params, stream, scratchBytes, "ssd_prefill_sm12x_d64_n128", cute_dsl_ssd_prefill_sm12x_d64_n128_wrapper);
    }
    if (params.dim == 80 && params.dstate == 64)
    {
#if defined(CUTE_DSL_SSD_SM12X_NO_SOFTPLUS_ENABLED)
        if (!params.dtSoftplus)
        {
            return runPackedVariant<ssd_prefill_sm12x_d80_n64_no_softplus_Kernel_Module_Load,
                ssd_prefill_sm12x_d80_n64_no_softplus_Kernel_Module_Unload,
                ssd_prefill_sm12x_d80_n64_no_softplus_kSCAN_GROUP_SIZE>(params, stream, scratchBytes,
                "ssd_prefill_sm12x_d80_n64_no_softplus", cute_dsl_ssd_prefill_sm12x_d80_n64_no_softplus_wrapper);
        }
#endif
        return runPackedVariant<ssd_prefill_sm12x_d80_n64_Kernel_Module_Load,
            ssd_prefill_sm12x_d80_n64_Kernel_Module_Unload, ssd_prefill_sm12x_d80_n64_kSCAN_GROUP_SIZE>(
            params, stream, scratchBytes, "ssd_prefill_sm12x_d80_n64", cute_dsl_ssd_prefill_sm12x_d80_n64_wrapper);
    }
    if (params.dim == 80 && params.dstate == 128)
    {
#if defined(CUTE_DSL_SSD_SM12X_NO_SOFTPLUS_ENABLED)
        if (!params.dtSoftplus)
        {
            return runPackedVariant<ssd_prefill_sm12x_d80_n128_no_softplus_Kernel_Module_Load,
                ssd_prefill_sm12x_d80_n128_no_softplus_Kernel_Module_Unload,
                ssd_prefill_sm12x_d80_n128_no_softplus_kSCAN_GROUP_SIZE>(params, stream, scratchBytes,
                "ssd_prefill_sm12x_d80_n128_no_softplus", cute_dsl_ssd_prefill_sm12x_d80_n128_no_softplus_wrapper);
        }
#endif
        return runPackedVariant<ssd_prefill_sm12x_d80_n128_Kernel_Module_Load,
            ssd_prefill_sm12x_d80_n128_Kernel_Module_Unload, ssd_prefill_sm12x_d80_n128_kSCAN_GROUP_SIZE>(
            params, stream, scratchBytes, "ssd_prefill_sm12x_d80_n128", cute_dsl_ssd_prefill_sm12x_d80_n128_wrapper);
    }
    if (params.dim == 128 && params.dstate == 64)
    {
#if defined(CUTE_DSL_SSD_SM12X_NO_SOFTPLUS_ENABLED)
        if (!params.dtSoftplus)
        {
            return runPackedVariant<ssd_prefill_sm12x_d128_n64_no_softplus_Kernel_Module_Load,
                ssd_prefill_sm12x_d128_n64_no_softplus_Kernel_Module_Unload,
                ssd_prefill_sm12x_d128_n64_no_softplus_kSCAN_GROUP_SIZE>(params, stream, scratchBytes,
                "ssd_prefill_sm12x_d128_n64_no_softplus", cute_dsl_ssd_prefill_sm12x_d128_n64_no_softplus_wrapper);
        }
#endif
        return runPackedVariant<ssd_prefill_sm12x_d128_n64_Kernel_Module_Load,
            ssd_prefill_sm12x_d128_n64_Kernel_Module_Unload, ssd_prefill_sm12x_d128_n64_kSCAN_GROUP_SIZE>(
            params, stream, scratchBytes, "ssd_prefill_sm12x_d128_n64", cute_dsl_ssd_prefill_sm12x_d128_n64_wrapper);
    }
    if (params.dim == 128 && params.dstate == 128)
    {
#if defined(CUTE_DSL_SSD_SM12X_NO_SOFTPLUS_ENABLED)
        if (!params.dtSoftplus)
        {
            return runPackedVariant<ssd_prefill_sm12x_d128_n128_no_softplus_Kernel_Module_Load,
                ssd_prefill_sm12x_d128_n128_no_softplus_Kernel_Module_Unload,
                ssd_prefill_sm12x_d128_n128_no_softplus_kSCAN_GROUP_SIZE>(params, stream, scratchBytes,
                "ssd_prefill_sm12x_d128_n128_no_softplus", cute_dsl_ssd_prefill_sm12x_d128_n128_no_softplus_wrapper);
        }
#endif
        return runPackedVariant<ssd_prefill_sm12x_d128_n128_Kernel_Module_Load,
            ssd_prefill_sm12x_d128_n128_Kernel_Module_Unload, ssd_prefill_sm12x_d128_n128_kSCAN_GROUP_SIZE>(
            params, stream, scratchBytes, "ssd_prefill_sm12x_d128_n128", cute_dsl_ssd_prefill_sm12x_d128_n128_wrapper);
    }
#endif
    return -1;
}

} // namespace trt_edgellm
#endif // CUTE_DSL_SSD_ENABLED
