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

#if defined(CUTE_DSL_W2A16_GEMM_ENABLED)
#include "cuteDslW2A16GemmRunner.h"
#include "common/cudaUtils.h"
#include "kernels/contextAttentionKernels/cuteDslTensorDescriptors.h"
#include "kernels/cuteDslModuleLoader.h"
#include "w2a16SelectorTable.h"
#include "w2a16SmallMGemm.h"
#define CUTE_DSL_CUDA_ERROR_CHECK(error) ::trt_edgellm::detail::recordCuteDslCudaError(static_cast<cudaError_t>(error))
#include "cutedsl_w2a16_gemm_all.h"
#undef CUTE_DSL_CUDA_ERROR_CHECK
#include <cstdint>

namespace trt_edgellm
{
namespace
{
//! Two kernel families. cmake/CuteDsl.cmake defines CUTE_DSL_W2A16_GEMM_BLACKWELL when the artifact carries SM100,
//! SM103 or SM110 (B200, GB300, Thor: tcgen05 kernels and the Thor-measured dispatch) and
//! CUTE_DSL_W2A16_GEMM_BLACKWELL_GEFORCE when it carries SM120 or SM121 (GeForce, GB10: warp-MMA kernels). The artifact
//! must hold the object of the running SM (a multi-SM artifact dispatches by device); a family the artifact was not
//! built for is refused by canImplement().
constexpr bool blackwell(int32_t sm) noexcept
{
    return sm == 100 || sm == 103 || sm == 110;
}
constexpr bool blackwellGeforce(int32_t sm) noexcept
{
    return sm == 120 || sm == 121;
}
constexpr bool supported(int32_t sm) noexcept
{
#ifdef CUTE_DSL_W2A16_GEMM_BLACKWELL
    if (blackwell(sm))
    {
        return true;
    }
#endif
#ifdef CUTE_DSL_W2A16_GEMM_BLACKWELL_GEFORCE
    if (blackwellGeforce(sm))
    {
        return true;
    }
#endif
    return false;
}

constexpr int32_t kMAX_M = 65536;
constexpr int32_t kSMALL_M = kernel::kW2A16_SMALL_M_MAX_TOKENS;
constexpr int32_t kPACKING_SMALL = 8;
constexpr int32_t kPACKING_LARGE = 128;
constexpr int32_t kQUANT_BLOCK_SIZE = 256;
constexpr int32_t kMAX_GRID_Z = 65535;
constexpr int32_t kMIN_TENSOR_CORE_N = 64;
constexpr int32_t kTENSOR_CORE_M = 16;
// Prefill rows reuse each decoded weight tile across a taller M tile.
constexpr int32_t kWIDE_M = 64;
constexpr int32_t kWIDEST_M = 128;
constexpr int32_t kWIDEST_M_MIN_ROWS = 1024;

bool shapeSupported(int32_t m, int32_t n, int32_t k) noexcept
{
    // The GEMM N tile occupies grid.z, which is limited to 65535.
    return m >= 1 && m <= kMAX_M && n > 0 && n % kPACKING_SMALL == 0 && n <= kMAX_GRID_Z * kMIN_TENSOR_CORE_N && k > 0
        && k % kQUANT_BLOCK_SIZE == 0;
}

template <typename Module>
struct ModuleState
{
    static inline detail::LazyKernelModule<Module> state{};
};

template <typename Module, auto Load, auto Unload>
bool preload(cudaStream_t stream) noexcept
{
    return detail::ensureModuleLoaded<Load, Unload>(ModuleState<Module>::state, "w2a16_gemm", stream);
}

//! Resolves the selector table's device address before capture; afterwards the lookup is host-only.
bool selectorTableReady() noexcept
{
    try
    {
        return kernel::w2a16SelectorTable() != nullptr;
    }
    catch (...)
    {
        return false;
    }
}

template <typename Module, auto Launch, bool SelectorLut>
int32_t launch(CuteDslW2A16GemmParams const& p, void* scratch, cudaStream_t stream) noexcept
{
    auto& state = ModuleState<Module>::state;
    if (state.status.load(std::memory_order_acquire) != detail::LazyKernelModuleStatus::kLoaded)
    {
        return static_cast<int32_t>(cudaErrorInitializationError);
    }
    int32_t const packing = p.n % kPACKING_LARGE == 0 ? kPACKING_LARGE : kPACKING_SMALL;
    try
    {
        void* lookup = const_cast<void*>(SelectorLut ? kernel::w2a16SelectorTable() : p.lookup);
        return Launch(&state.module, const_cast<void*>(p.input), const_cast<void*>(p.values),
            const_cast<void*>(p.bases), lookup, p.output, scratch, p.m, p.n / packing, p.k / kQUANT_BLOCK_SIZE, stream);
    }
    catch (...)
    {
        return static_cast<int32_t>(cudaErrorUnknown);
    }
}

//! A kernel the dispatch can name: how to load it, how to launch it, and its split-K slice count (FP32 scratch of
//! slices x M x N when > 1).
struct Variant
{
    int32_t slices;
    bool (*load)(cudaStream_t) noexcept;
    int32_t (*run)(CuteDslW2A16GemmParams const&, void*, cudaStream_t) noexcept;
    bool selectorLut;
};

template <auto Wrapper, auto Load, auto Unload, bool SelectorLut = false>
constexpr Variant variant(int32_t slices) noexcept
{
    using Module = cutedsl::WrapperArgT<0, decltype(Wrapper)>;
    return {slices, preload<Module, Load, Unload>, launch<Module, Wrapper, SelectorLut>, SelectorLut};
}
#define W2A16_KERNEL(symbol, slices)                                                                                   \
    variant<cute_dsl_##symbol##_wrapper, symbol##_Kernel_Module_Load, symbol##_Kernel_Module_Unload>(slices)
#define W2A16_SELECTOR_KERNEL(symbol, slices)                                                                          \
    variant<cute_dsl_##symbol##_wrapper, symbol##_Kernel_Module_Load, symbol##_Kernel_Module_Unload, true>(slices)

// The CUDA small-M kernel (w2a16SmallMGemm.cu): M <= 8 on every family unless a measured route below beats it. No
// module to load, no workspace.
bool loadNothing(cudaStream_t) noexcept
{
    return true;
}
int32_t runSmallM(CuteDslW2A16GemmParams const& p, void*, cudaStream_t stream) noexcept
{
    return static_cast<int32_t>(
        kernel::launchW2A16SmallMGemm(p.input, p.values, p.bases, p.lookup, p.output, p.m, p.n, p.k, stream));
}
constexpr Variant kSmallM{1, loadNothing, runSmallM, false};

// Portable warp-MMA kernels (built for every SM): 16-row tiles with split-K 1/2/4/8, then 64- and 128-row tiles,
// one set per payload packing.
struct PortableSet
{
    Variant tile16x64x128[4]; //!< index log2(slices)
    Variant tile16x128x256[4];
    Variant tile64x128x128;
    Variant tile128x128x64;
};
constexpr PortableSet kPortableP8{
    {W2A16_KERNEL(w2a16_gemm_blackwell_geforce_m16_n64_k128_s1_p8, 1),
        W2A16_KERNEL(w2a16_gemm_blackwell_geforce_m16_n64_k128_s2_p8, 2),
        W2A16_KERNEL(w2a16_gemm_blackwell_geforce_m16_n64_k128_s4_p8, 4),
        W2A16_KERNEL(w2a16_gemm_blackwell_geforce_m16_n64_k128_s8_p8, 8)},
    {W2A16_KERNEL(w2a16_gemm_blackwell_geforce_m16_n128_k256_s1_p8, 1),
        W2A16_KERNEL(w2a16_gemm_blackwell_geforce_m16_n128_k256_s2_p8, 2),
        W2A16_KERNEL(w2a16_gemm_blackwell_geforce_m16_n128_k256_s4_p8, 4),
        W2A16_KERNEL(w2a16_gemm_blackwell_geforce_m16_n128_k256_s8_p8, 8)},
    W2A16_KERNEL(w2a16_gemm_blackwell_geforce_m64_n128_k128_s1_p8, 1),
    W2A16_KERNEL(w2a16_gemm_blackwell_geforce_m128_n128_k64_s1_p8, 1),
};
constexpr PortableSet kPortableP128{
    {W2A16_KERNEL(w2a16_gemm_blackwell_geforce_m16_n64_k128_s1_p128, 1),
        W2A16_KERNEL(w2a16_gemm_blackwell_geforce_m16_n64_k128_s2_p128, 2),
        W2A16_KERNEL(w2a16_gemm_blackwell_geforce_m16_n64_k128_s4_p128, 4),
        W2A16_KERNEL(w2a16_gemm_blackwell_geforce_m16_n64_k128_s8_p128, 8)},
    {W2A16_KERNEL(w2a16_gemm_blackwell_geforce_m16_n128_k256_s1_p128, 1),
        W2A16_KERNEL(w2a16_gemm_blackwell_geforce_m16_n128_k256_s2_p128, 2),
        W2A16_KERNEL(w2a16_gemm_blackwell_geforce_m16_n128_k256_s4_p128, 4),
        W2A16_KERNEL(w2a16_gemm_blackwell_geforce_m16_n128_k256_s8_p128, 8)},
    W2A16_KERNEL(w2a16_gemm_blackwell_geforce_m64_n128_k128_s1_p128, 1),
    W2A16_KERNEL(w2a16_gemm_blackwell_geforce_m128_n128_k64_s1_p128, 1),
};

//! Portable policy for M > 8 (GeForce/GB10, and 8-channel packing on the Blackwell family): taller tiles for prefill
//! rows (measured on SM120 for the Bolt shared-expert shapes), otherwise 16-row tiles with split-K 2/4/8 when the grid
//! does not fill the device (upstream's grid-wave cost, at least 512 of K per partition).
Variant const* selectPortable(int32_t m, int32_t n, int32_t k, int32_t numSms) noexcept
{
    PortableSet const& set = n % kPACKING_LARGE == 0 ? kPortableP128 : kPortableP8;
    if (m >= kWIDEST_M_MIN_ROWS)
    {
        return &set.tile128x128x64;
    }
    if (m >= kWIDE_M)
    {
        return &set.tile64x128x128;
    }
    bool const wide = m > kTENSOR_CORE_M;
    Variant const* tiles = wide ? set.tile16x128x256 : set.tile16x64x128;
    int32_t const tileN = wide ? 128 : kMIN_TENSOR_CORE_N;
    int64_t const grid = ((m + kTENSOR_CORE_M - 1) / kTENSOR_CORE_M) * ((int64_t{n} + tileN - 1) / tileN);
    double best = (grid + numSms - 1) / numSms;
    int32_t choice = 0;
    if (grid < numSms)
    {
        for (int32_t log2Split = 1; log2Split <= 3; ++log2Split)
        {
            int32_t const split = 1 << log2Split;
            if (k / split >= 512)
            {
                double const cost
                    = static_cast<double>((grid * split + numSms - 1) / numSms) / split + 0.005 * (split - 1);
                if (cost < best)
                {
                    best = cost;
                    choice = log2Split;
                }
            }
        }
    }
    return &tiles[choice];
}

#ifdef CUTE_DSL_W2A16_GEMM_BLACKWELL
// Blackwell-family kernels (tcgen05 transposed UMMA): the small-K GEMVs and mma.sync small-M routes, the TMA-staged
// small tiles, the cooperative and normal large tiles, and the transposed-UMMA tiles of the generic policy.
constexpr Variant kSmallKPairK1024 = W2A16_KERNEL(w2a16_gemm_thor_smallk_m1_k1024_pair, 1);
constexpr Variant kSmallKPrefetchK768 = W2A16_KERNEL(w2a16_gemm_thor_smallk_m1_k768_prefetch, 1);
constexpr Variant kSmallKPrefetchK1024 = W2A16_KERNEL(w2a16_gemm_thor_smallk_m1_k1024_prefetch, 1);
constexpr Variant kSmallKPrefetchK1280 = W2A16_KERNEL(w2a16_gemm_thor_smallk_m1_k1280_prefetch, 1);
constexpr Variant kMmaM8K6144 = W2A16_SELECTOR_KERNEL(w2a16_gemm_thor_mma_m8_k6144, 8);
constexpr Variant kMmaM8K4096 = W2A16_SELECTOR_KERNEL(w2a16_gemm_thor_mma_m8_k4096, 1);
constexpr Variant kTma2 = W2A16_KERNEL(w2a16_gemm_thor_tma_2, 1); // 128 rows
constexpr Variant kTma3 = W2A16_KERNEL(w2a16_gemm_thor_tma_3, 4); // 32 rows
constexpr Variant kTma4 = W2A16_KERNEL(w2a16_gemm_thor_tma_4, 8); // 32 rows
constexpr Variant kTma5 = W2A16_KERNEL(w2a16_gemm_thor_tma_5, 4); // 64 rows
constexpr Variant kNormal1 = W2A16_KERNEL(w2a16_gemm_thor_normal_1, 1);
constexpr Variant kNormal2 = W2A16_KERNEL(w2a16_gemm_thor_normal_2, 1);
constexpr Variant kCooperative11 = W2A16_KERNEL(w2a16_gemm_thor_cooperative_11, 1); // 512x64
constexpr Variant kCooperative12 = W2A16_KERNEL(w2a16_gemm_thor_cooperative_12, 1); // 512x64
constexpr Variant kCooperative13 = W2A16_KERNEL(w2a16_gemm_thor_cooperative_13, 1); // 512x64
constexpr Variant kCooperative15 = W2A16_KERNEL(w2a16_gemm_thor_cooperative_15, 1); // 512x64
constexpr Variant kCooperative22 = W2A16_KERNEL(w2a16_gemm_thor_cooperative_22, 1); // 512x128
constexpr Variant kCooperative23 = W2A16_KERNEL(w2a16_gemm_thor_cooperative_23, 1); // 512x128
constexpr Variant kCooperative24 = W2A16_KERNEL(w2a16_gemm_thor_cooperative_24, 1); // 512x128
constexpr Variant kCooperative25 = W2A16_KERNEL(w2a16_gemm_thor_cooperative_25, 1); // 512x128
constexpr Variant kCooperative26 = W2A16_KERNEL(w2a16_gemm_thor_cooperative_26, 1); // 256x64
constexpr Variant kCooperative27 = W2A16_KERNEL(w2a16_gemm_thor_cooperative_27, 1); // 256x64
constexpr Variant kCooperative28 = W2A16_KERNEL(w2a16_gemm_thor_cooperative_28, 1); // 256x64
constexpr Variant kCooperative29 = W2A16_KERNEL(w2a16_gemm_thor_cooperative_29, 1); // 256x64
constexpr Variant kCooperative31 = W2A16_KERNEL(w2a16_gemm_thor_cooperative_31, 1); // 256x64
constexpr Variant kCooperative32 = W2A16_KERNEL(w2a16_gemm_thor_cooperative_32, 1); // 256x64
constexpr Variant kCooperative33 = W2A16_KERNEL(w2a16_gemm_thor_cooperative_33, 1); // 256x64
constexpr Variant kCooperative34 = W2A16_KERNEL(w2a16_gemm_thor_cooperative_34, 1); // 128x64
constexpr Variant kCooperative35 = W2A16_KERNEL(w2a16_gemm_thor_cooperative_35, 1); // 128x64
constexpr Variant kCooperative36 = W2A16_KERNEL(w2a16_gemm_thor_cooperative_36, 1); // 64x64
constexpr Variant kUmma16S4 = W2A16_KERNEL(w2a16_gemm_thor_umma_m16_n128_k64_s4_p128, 4);
constexpr Variant kUmma16S8 = W2A16_KERNEL(w2a16_gemm_thor_umma_m16_n128_k64_s8_p128, 8);
constexpr Variant kUmma32S4 = W2A16_KERNEL(w2a16_gemm_thor_umma_m32_n128_k64_s4_p128, 4);
constexpr Variant kUmma32S8 = W2A16_KERNEL(w2a16_gemm_thor_umma_m32_n128_k64_s8_p128, 8);
constexpr Variant kUmma64S4 = W2A16_KERNEL(w2a16_gemm_thor_umma_m64_n128_k64_s4_p128, 4);
constexpr Variant kUmma64S8 = W2A16_KERNEL(w2a16_gemm_thor_umma_m64_n128_k64_s8_p128, 8);
constexpr Variant kUmma128S1 = W2A16_KERNEL(w2a16_gemm_thor_umma_m128_n128_k64_s1_p128, 1);
constexpr Variant kUmma128S4 = W2A16_KERNEL(w2a16_gemm_thor_umma_m128_n128_k64_s4_p128, 4);
constexpr Variant kUmma128S4Ragged = W2A16_KERNEL(w2a16_gemm_thor_umma_m128_n128_k64_s4_p128_ragged, 4);
constexpr Variant kUmma192S1 = W2A16_KERNEL(w2a16_gemm_thor_umma_m192_n128_k64_s1_p128, 1);
constexpr Variant kUmma192S1Ragged = W2A16_KERNEL(w2a16_gemm_thor_umma_m192_n128_k64_s1_p128_ragged, 1);
constexpr Variant kUmma192S4 = W2A16_KERNEL(w2a16_gemm_thor_umma_m192_n128_k64_s4_p128, 4);
constexpr Variant kUmma192S4Ragged = W2A16_KERNEL(w2a16_gemm_thor_umma_m192_n128_k64_s4_p128_ragged, 4);
constexpr Variant kUmma256S1 = W2A16_KERNEL(w2a16_gemm_thor_umma_m256_n128_k64_s1_p128, 1);
constexpr Variant kUmma256S1Ragged = W2A16_KERNEL(w2a16_gemm_thor_umma_m256_n128_k64_s1_p128_ragged, 1);
constexpr Variant kUmma384S1 = W2A16_KERNEL(w2a16_gemm_thor_umma_m384_n128_k64_s1_p128, 1);
constexpr Variant kUmma512S1 = W2A16_KERNEL(w2a16_gemm_thor_umma_m512_n128_k64_s1_p128, 1);

//! Ragged UMMA tiles round the final instruction width to 16 useful rows when the M tail would waste most of a tile.
bool ragged(int32_t tile, int32_t m) noexcept
{
    int32_t const padding = (tile - m % tile) % tile;
    return padding >= 16 && padding * 8 > m;
}

//! Blackwell-family shapes with 128-channel packing outside the measured families: transposed-UMMA tiles by M (split-K
//! 8 for deep K), then the cheapest of the 128/192/256-row tiles by measured relative cost (decode and epilogue
//! included) and double-buffered 384/512-row tiles for intermediate M at deep K.
Variant const* genericBlackwell(int32_t m, int32_t n, int32_t k) noexcept
{
    if (m <= kSMALL_M)
    {
        return &kSmallM;
    }
    bool const deepK = k >= 2048 && k % 512 == 0 && n < k;
    if (m <= 16)
    {
        return deepK ? &kUmma16S8 : &kUmma16S4;
    }
    if (m <= 32)
    {
        return deepK ? &kUmma32S8 : &kUmma32S4;
    }
    if (m <= 64)
    {
        return deepK ? &kUmma64S8 : &kUmma64S4;
    }
    if (m <= 128)
    {
        return ragged(128, m) ? &kUmma128S4Ragged : &kUmma128S4;
    }
    int32_t tile = 256;
    int32_t cost = ((m + 255) / 256) * 6;
    for (auto const candidate : {128, 192})
    {
        int32_t const candidateCost = ((m + candidate - 1) / candidate) * (candidate == 128 ? 4 : 5);
        if (candidateCost < cost)
        {
            tile = candidate;
            cost = candidateCost;
        }
    }
    bool const splitK = tile == 192 && m <= 192 && n > k;
    if (m <= 2048 && k >= 4096)
    {
        for (auto const candidate : {384, 512})
        {
            int32_t const candidateCost = ((m + candidate - 1) / candidate) * (candidate == 384 ? 9 : 10);
            if (candidateCost * 100 <= cost * 95)
            {
                tile = candidate;
                cost = candidateCost;
            }
        }
    }
    switch (tile)
    {
    case 128: return &kUmma128S1;
    case 192:
        return ragged(192, m) ? (splitK ? &kUmma192S4Ragged : &kUmma192S1Ragged) : (splitK ? &kUmma192S4 : &kUmma192S1);
    case 256: return ragged(256, m) ? &kUmma256S1Ragged : &kUmma256S1;
    case 384: return &kUmma384S1;
    default: return &kUmma512S1;
    }
}

//! An M range of a measured family and its kernel (the range ends at maxM, inclusive).
struct Range
{
    int32_t maxM;
    Variant const* kernel;
};

// Routes measured on Thor (20 SMs) for the projection families of the target models: range bounds at powers of two and,
// from 128 up, at 1.5 x 2^k (screen 1405). M <= 8 was compared against the CUDA small-M kernel (experiment 1484), which
// serves it unless the route listed here beat it.
constexpr Range kN4096K6144[] = {{8, &kMmaM8K6144}, {32, &kTma4}, {64, &kTma5}, {192, &kCooperative33},
    {256, &kCooperative31}, {512, &kCooperative24}, {768, &kCooperative31}, {1024, &kCooperative25},
    {1536, &kCooperative23}, {2048, &kCooperative22}, {3072, &kCooperative13}, {4096, &kCooperative11},
    {8192, &kCooperative12}, {kMAX_M, &kCooperative23}};
constexpr Range kN6144K4096[] = {{8, &kMmaM8K4096}, {32, &kTma3}, {64, &kTma5}, {128, &kTma2}, {384, &kCooperative29},
    {512, &kCooperative23}, {768, &kNormal1}, {1536, &kCooperative26}, {2048, &kNormal2}, {4096, &kCooperative13},
    {16384, &kCooperative15}, {kMAX_M, &kCooperative22}};
constexpr Range kN2432K1024[] = {{1, &kSmallKPairK1024}, {8, &kSmallM}, {16, &kUmma16S4}, {32, &kUmma32S4},
    {64, &kCooperative36}, {128, &kCooperative34}, {6144, &kCooperative29}, {kMAX_M, &kCooperative28}};
constexpr Range kN2560K768[] = {{1, &kSmallKPrefetchK768}, {8, &kSmallM}, {16, &kUmma16S4}, {32, &kUmma32S4},
    {64, &kCooperative36}, {128, &kCooperative34}, {256, &kCooperative29}, {512, &kCooperative32},
    {6144, &kCooperative29}, {kMAX_M, &kCooperative28}};
constexpr Range kN2560K1024[] = {{1, &kSmallKPrefetchK1024}, {8, &kSmallM}, {16, &kUmma16S4}, {32, &kUmma32S4},
    {64, &kCooperative36}, {128, &kCooperative34}, {6144, &kCooperative29}, {kMAX_M, &kCooperative28}};
constexpr Range kN2688K1280[] = {{1, &kSmallKPrefetchK1280}, {8, &kSmallM}, {16, &kUmma16S4}, {32, &kUmma32S4},
    {64, &kUmma64S4}, {128, &kCooperative35}, {256, &kCooperative33}, {kMAX_M, &kCooperative29}};
constexpr Range kN2432K4096[]
    = {{8, &kSmallM}, {768, &kCooperative29}, {1536, &kCooperative31}, {2048, &kUmma512S1}, {kMAX_M, &kCooperative26}};
constexpr Range kN2560K3840[] = {
    {8, &kSmallM}, {384, &kCooperative29}, {512, &kCooperative27}, {2048, &kCooperative29}, {kMAX_M, &kCooperative26}};
constexpr Range kN2560K4096[] = {{8, &kSmallM}, {384, &kCooperative29}, {512, &kCooperative27}, {768, &kCooperative29},
    {1536, &kCooperative31}, {2048, &kUmma512S1}, {kMAX_M, &kCooperative26}};

template <size_t N>
Variant const* byRange(Range const (&ranges)[N], int32_t m) noexcept
{
    for (auto const& range : ranges)
    {
        if (m <= range.maxM)
        {
            return range.kernel;
        }
    }
    return ranges[N - 1].kernel;
}

//! Blackwell family: the measured families above, genericBlackwell() for every other 128-channel shape, and the CUDA
//! small-M kernel or the portable tiles for 8-channel packing (no tcgen05 kernels there).
Variant const* selectBlackwell(int32_t m, int32_t n, int32_t k, int32_t numSms) noexcept
{
    if (n % kPACKING_LARGE != 0)
    {
        return m <= kSMALL_M ? &kSmallM : selectPortable(m, n, k, numSms);
    }
    if (n == 4096 && k == 6144)
    {
        return byRange(kN4096K6144, m);
    }
    if (n == 6144 && k == 4096)
    {
        return byRange(kN6144K4096, m);
    }
    if (n == 2432 && k == 1024)
    {
        return byRange(kN2432K1024, m);
    }
    if (n == 2560 && k == 768)
    {
        return byRange(kN2560K768, m);
    }
    if (n == 2560 && k == 1024)
    {
        return byRange(kN2560K1024, m);
    }
    if (n == 2688 && k == 1280)
    {
        return byRange(kN2688K1280, m);
    }
    if (n == 2432 && k == 4096)
    {
        return byRange(kN2432K4096, m);
    }
    if (n == 2560 && k == 3840)
    {
        return byRange(kN2560K3840, m);
    }
    if (n == 2560 && k == 4096)
    {
        return byRange(kN2560K4096, m);
    }
    return genericBlackwell(m, n, k);
}
#endif
#undef W2A16_KERNEL
#undef W2A16_SELECTOR_KERNEL

//! The kernel for a shape on a device of `sm` with `numSms` multiprocessors, or nullptr when the artifact does not
//! carry the device's family.
Variant const* select(int32_t m, int32_t n, int32_t k, int32_t sm, int32_t numSms) noexcept
{
#ifdef CUTE_DSL_W2A16_GEMM_BLACKWELL
    if (blackwell(sm))
    {
        return selectBlackwell(m, n, k, numSms);
    }
#endif
#ifdef CUTE_DSL_W2A16_GEMM_BLACKWELL_GEFORCE
    if (blackwellGeforce(sm))
    {
        return m <= kSMALL_M ? &kSmallM : selectPortable(m, n, k, numSms);
    }
#endif
    return nullptr;
}

//! The kernel for a shape on the process's device: common/cudaUtils.h queries the SM version and the SM count once per
//! process, as the plugin and the other runners do.
Variant const* select(int32_t m, int32_t n, int32_t k) noexcept
{
    try
    {
        return select(m, n, k, getSMVersion(), getDeviceMultiProcessorCount());
    }
    catch (...)
    {
        return nullptr;
    }
}

size_t scratchBytes(Variant const& v, int32_t m, int32_t n) noexcept
{
    return v.slices == 1 ? 0 : static_cast<size_t>(v.slices) * m * n * sizeof(float);
}

} // namespace

bool CuteDslW2A16GemmRunner::canImplement(int32_t m, int32_t n, int32_t k, int32_t smVersion) noexcept
{
    return supported(smVersion) && shapeSupported(m, n, k);
}

size_t CuteDslW2A16GemmRunner::getWorkspaceSize(int32_t m, int32_t n, int32_t k) noexcept
{
    if (!shapeSupported(m, n, k))
    {
        return 0;
    }
    auto const* v = select(m, n, k);
    return v == nullptr ? 0 : scratchBytes(*v, m, n);
}

bool CuteDslW2A16GemmRunner::ensureKernelModules(CuteDslW2A16GemmParams const& p, cudaStream_t stream) noexcept
{
    if (!shapeSupported(p.m, p.n, p.k))
    {
        return false;
    }
    auto const* v = select(p.m, p.n, p.k);
    return v != nullptr && v->load(stream) && (!v->selectorLut || selectorTableReady());
}

int32_t CuteDslW2A16GemmRunner::run(
    CuteDslW2A16GemmParams const& p, void* workspace, size_t workspaceBytes, cudaStream_t stream) const noexcept
{
    if (!shapeSupported(p.m, p.n, p.k) || p.input == nullptr || p.values == nullptr || p.bases == nullptr
        || p.lookup == nullptr || p.output == nullptr)
    {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    auto const* v = select(p.m, p.n, p.k);
    if (v == nullptr)
    {
        return static_cast<int32_t>(cudaErrorNotSupported);
    }
    size_t const required = scratchBytes(*v, p.m, p.n);
    if (workspaceBytes < required || (required != 0 && workspace == nullptr))
    {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    return v->run(p, workspace, stream);
}
} // namespace trt_edgellm
#endif
