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

#ifdef CUTE_DSL_GDN_ENABLED

#include "cuteDslGDNRunner.h"
#include "gdnKernelUtils.cuh"
#include "gdnPdlConfig.h"
#include "gdnPrefillAmpereKernels.h"

#include "common/cudaUtils.h"
#include "common/logger.h"

#include <cmath>

namespace trt_edgellm
{

namespace
{

bool isAmperePrefillSm(int32_t smVersion) noexcept
{
    // Validated on Jetson AGX Orin. Extend to other SM80-SM90 targets after hardware coverage.
    return smVersion == 87;
}

bool useAmpereGdnPrefill(GDNParams const& params) noexcept
{
    return isAmperePrefillSm(params.smVersion) && params.h > 0 && params.hv >= params.h && params.hv % params.h == 0;
}

int runPrefillAmpere(GDNParams const& p, cudaStream_t stream, bool packed)
{
    if (p.k_dim != 128 || p.v_dim != 128)
    {
        LOG_ERROR("Ampere GDN prefill requires K = V = 128.");
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto const asHalf = [](void const* ptr) { return static_cast<half const*>(ptr); };
    kernel::GdnPrefillAmpereParams const args{asHalf(p.q), asHalf(p.k), asHalf(p.v), asHalf(p.a), asHalf(p.b),
        asHalf(p.dt_bias), static_cast<float const*>(p.A_log), static_cast<float*>(p.h0_source),
        static_cast<half*>(p.o), static_cast<int const*>(packed ? p.cu_seqlens : p.context_lengths),
        static_cast<int const*>(p.state_indices), p.n, p.h, p.hv, packed ? p.total_tokens : p.seq_len,
        p.state_pool_rows > 0 ? p.state_pool_rows : p.n, packed, true};
    auto const status = kernel::launchGdnPrefillAmpere(args, stream);
    if (status != cudaSuccess)
    {
        LOG_ERROR("Ampere GDN prefill launch failed: %s", cudaGetErrorString(status));
    }
    return static_cast<int>(status);
}

#ifdef CUTE_DSL_GDN_BLACKWELL_ENABLED
bool isBlackwellSm(int32_t smVersion)
{
    return smVersion == 100 || smVersion == 101 || smVersion == 103 || smVersion == 110;
}
#endif

#ifdef CUTE_DSL_GDN_BLACKWELL_GEFORCE_ENABLED
bool isBlackwellGeforceSm(int32_t smVersion)
{
    return smVersion == 120 || smVersion == 121;
}
#endif

} // namespace

detail::LazyKernelModule<gdn_decode_Kernel_Module_t> CuteDslGDNRunner::sDecodeModule{};
detail::LazyKernelModule<gdn_prefill_Kernel_Module_t> CuteDslGDNRunner::sPrefillModule{};
detail::LazyKernelModule<gdn_prefill_varlen_Kernel_Module_t> CuteDslGDNRunner::sVarlenPrefillModule{};
#ifdef CUTE_DSL_GDN_BLACKWELL_ENABLED
detail::LazyKernelModule<gdn_prefill_blackwell_Kernel_Module_t> CuteDslGDNRunner::sBlackwellPrefillModule{};
detail::LazyKernelModule<gdn_prefill_blackwell_varlen_Kernel_Module_t>
    CuteDslGDNRunner::sBlackwellVarlenPrefillModule{};
#endif
#ifdef CUTE_DSL_GDN_BLACKWELL_GEFORCE_ENABLED
detail::LazyKernelModule<gdn_prefill_blackwell_geforce_Kernel_Module_t>
    CuteDslGDNRunner::sBlackwellGeforcePrefillModule{};
#endif
#ifdef CUTE_DSL_GDN_BLACKWELL_GEFORCE_ENABLED
detail::LazyKernelModule<gdn_prefill_blackwell_geforce_varlen_Kernel_Module_t>
    CuteDslGDNRunner::sBlackwellGeforceVarlenPrefillModule{};
#endif
detail::LazyKernelModule<gdn_decode_mtp_cache_Kernel_Module_t> CuteDslGDNRunner::sMTPDecodeCacheModule{};

#define SET_4D_TENSOR(tensor, data_ptr, dim0, dim1, dim2, dim3)                                                        \
    do                                                                                                                 \
    {                                                                                                                  \
        (tensor).data = (data_ptr);                                                                                    \
        (tensor).dynamic_shapes[0] = (dim0);                                                                           \
        (tensor).dynamic_shapes[1] = (dim1);                                                                           \
        (tensor).dynamic_shapes[2] = (dim2);                                                                           \
        (tensor).dynamic_shapes[3] = (dim3);                                                                           \
        (tensor).dynamic_strides[0] = static_cast<int64_t>(dim1) * (dim2) * (dim3);                                    \
        (tensor).dynamic_strides[1] = static_cast<int64_t>(dim2) * (dim3);                                             \
        (tensor).dynamic_strides[2] = static_cast<int64_t>(dim3);                                                      \
    } while (0)

#define SET_3D_TENSOR(tensor, data_ptr, dim0, dim1, dim2)                                                              \
    do                                                                                                                 \
    {                                                                                                                  \
        (tensor).data = (data_ptr);                                                                                    \
        (tensor).dynamic_shapes[0] = (dim0);                                                                           \
        (tensor).dynamic_shapes[1] = (dim1);                                                                           \
        (tensor).dynamic_shapes[2] = (dim2);                                                                           \
        (tensor).dynamic_strides[0] = static_cast<int64_t>(dim1) * (dim2);                                             \
        (tensor).dynamic_strides[1] = static_cast<int64_t>(dim2);                                                      \
    } while (0)

#define SET_2D_TENSOR(tensor, data_ptr, dim0, dim1)                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        (tensor).data = (data_ptr);                                                                                    \
        (tensor).dynamic_shapes[0] = (dim0);                                                                           \
        (tensor).dynamic_shapes[1] = (dim1);                                                                           \
        (tensor).dynamic_strides[0] = static_cast<int64_t>(dim1);                                                      \
    } while (0)

#define SET_1D_TENSOR(tensor, data_ptr, dim0)                                                                          \
    do                                                                                                                 \
    {                                                                                                                  \
        (tensor).data = (data_ptr);                                                                                    \
        (tensor).dynamic_shapes[0] = (dim0);                                                                           \
    } while (0)

bool CuteDslGDNRunner::canImplement(int32_t kDim, int32_t vDim, int32_t smVersion)
{
    return (smVersion >= 80) && (kDim == 128) && (vDim == 128);
}

bool CuteDslGDNRunner::canImplementPackedVarlen(
    [[maybe_unused]] int32_t kDim, [[maybe_unused]] int32_t vDim, [[maybe_unused]] int32_t smVersion)
{
    if (kDim != 128 || vDim != 128)
    {
        return false;
    }
    if (smVersion >= 80 && smVersion < 100)
    {
        return true;
    }
#ifdef CUTE_DSL_GDN_BLACKWELL_ENABLED
    if (isBlackwellSm(smVersion))
    {
        int32_t const smCount = getDeviceMultiProcessorCount();
        return smCount > 0 && smCount <= kBlackwellRaggedMaxSMCount;
    }
#endif
#ifdef CUTE_DSL_GDN_BLACKWELL_GEFORCE_ENABLED
    if (isBlackwellGeforceSm(smVersion))
    {
        int32_t const smCount = getDeviceMultiProcessorCount();
        return smCount > 0 && smCount <= kBlackwellGeforceMaxSMCount;
    }
#endif
    return false;
}

GDNBackend CuteDslGDNRunner::selectBackend(GDNParams const& params)
{
    if (params.use_mtp)
    {
        return GDNBackend::kDecodeMTP;
    }
    if (params.packed_varlen)
    {
        if (params.smVersion >= 80 && params.smVersion < 100)
        {
            return useAmpereGdnPrefill(params) ? GDNBackend::kPrefillAmpereVarlen : GDNBackend::kPrefillPackedVarlen;
        }
#ifdef CUTE_DSL_GDN_BLACKWELL_GEFORCE_ENABLED
        if (isBlackwellGeforceSm(params.smVersion))
        {
            return GDNBackend::kPrefillBlackwellGeforceVarlen;
        }
#endif
        return GDNBackend::kPrefillBlackwellVarlen;
    }
    if (!params.use_prefill)
    {
        return GDNBackend::kDecode;
    }
#ifdef CUTE_DSL_GDN_BLACKWELL_GEFORCE_ENABLED
    if (isBlackwellGeforceSm(params.smVersion) && params.h > 0 && params.hv % params.h == 0)
    {
        return GDNBackend::kPrefillBlackwellGeforce;
    }
#endif
#ifdef CUTE_DSL_GDN_BLACKWELL_ENABLED
    if (isBlackwellSm(params.smVersion))
    {
        return GDNBackend::kPrefillBlackwell;
    }
#endif
    return useAmpereGdnPrefill(params) ? GDNBackend::kPrefillAmpere : GDNBackend::kPrefill;
}

bool CuteDslGDNRunner::ensureKernelModules(GDNParams const& params, cudaStream_t stream)
{
    switch (selectBackend(params))
    {
    case GDNBackend::kPrefillAmpere:
    case GDNBackend::kPrefillAmpereVarlen: return true;
    case GDNBackend::kPrefillPackedVarlen:
        return detail::ensureModuleLoaded<gdn_prefill_varlen_Kernel_Module_Load,
            gdn_prefill_varlen_Kernel_Module_Unload>(sVarlenPrefillModule, "gdn_prefill_varlen", stream);
    case GDNBackend::kDecodeMTP:
        return detail::ensureModuleLoaded<gdn_decode_mtp_cache_Kernel_Module_Load,
            gdn_decode_mtp_cache_Kernel_Module_Unload>(sMTPDecodeCacheModule, "gdn_decode_mtp_cache", stream);
    case GDNBackend::kDecode:
        return detail::ensureModuleLoaded<gdn_decode_Kernel_Module_Load, gdn_decode_Kernel_Module_Unload>(
            sDecodeModule, "gdn_decode", stream);
    case GDNBackend::kPrefillBlackwellGeforce:
#ifdef CUTE_DSL_GDN_BLACKWELL_GEFORCE_ENABLED
        return detail::ensureModuleLoaded<gdn_prefill_blackwell_geforce_Kernel_Module_Load,
            gdn_prefill_blackwell_geforce_Kernel_Module_Unload>(
            sBlackwellGeforcePrefillModule, "gdn_prefill_blackwell_geforce", stream);
#else
        return false;
#endif
    case GDNBackend::kPrefillBlackwellGeforceVarlen:
#ifdef CUTE_DSL_GDN_BLACKWELL_GEFORCE_ENABLED
        return detail::ensureModuleLoaded<gdn_prefill_blackwell_geforce_varlen_Kernel_Module_Load,
            gdn_prefill_blackwell_geforce_varlen_Kernel_Module_Unload>(
            sBlackwellGeforceVarlenPrefillModule, "gdn_prefill_blackwell_geforce_varlen", stream);
#else
        return false;
#endif
    case GDNBackend::kPrefillBlackwell:
#ifdef CUTE_DSL_GDN_BLACKWELL_ENABLED
        return detail::ensureModuleLoaded<gdn_prefill_blackwell_Kernel_Module_Load,
            gdn_prefill_blackwell_Kernel_Module_Unload>(sBlackwellPrefillModule, "gdn_prefill_blackwell", stream);
#else
        return false;
#endif
    case GDNBackend::kPrefillBlackwellVarlen:
#ifdef CUTE_DSL_GDN_BLACKWELL_ENABLED
        if (isBlackwellSm(params.smVersion))
        {
            return detail::ensureModuleLoaded<gdn_prefill_blackwell_varlen_Kernel_Module_Load,
                gdn_prefill_blackwell_varlen_Kernel_Module_Unload>(
                sBlackwellVarlenPrefillModule, "gdn_prefill_blackwell_varlen", stream);
        }
#endif
        LOG_ERROR("Packed-varlen GDN prefill requires the SM100/101/110 Blackwell variant.");
        return false;
    case GDNBackend::kPrefill:
        return detail::ensureModuleLoaded<gdn_prefill_Kernel_Module_Load, gdn_prefill_Kernel_Module_Unload>(
            sPrefillModule, "gdn_prefill", stream);
    }
    return false;
}

int CuteDslGDNRunner::run(GDNParams const& params, cudaStream_t stream)
{
    if (params.state_indices != nullptr && params.state_pool_rows <= 0)
    {
        LOG_ERROR("Indexed GDN dispatch requires a non-empty resident state pool.");
        return -1;
    }
    if (!ensureKernelModules(params, stream))
    {
        return -1;
    }

    switch (selectBackend(params))
    {
    case GDNBackend::kPrefillAmpere: return runPrefillAmpere(params, stream, false);
    case GDNBackend::kPrefillAmpereVarlen: return runPrefillAmpere(params, stream, true);
    case GDNBackend::kPrefillPackedVarlen: return runPrefillPackedVarlen(params, stream);
    case GDNBackend::kDecodeMTP: return runDecodeMTP(params, stream);
    case GDNBackend::kDecode: return runDecode(params, stream);
    case GDNBackend::kPrefillBlackwellVarlen: return runPrefillBlackwellVarlen(params, stream);
    case GDNBackend::kPrefillBlackwellGeforce:
#ifdef CUTE_DSL_GDN_BLACKWELL_GEFORCE_ENABLED
        return runPrefillBlackwellGeforce(params, stream);
#else
        return -1;
#endif
    case GDNBackend::kPrefillBlackwellGeforceVarlen: return runPrefillBlackwellGeforceVarlen(params, stream);
    case GDNBackend::kPrefillBlackwell:
#ifdef CUTE_DSL_GDN_BLACKWELL_ENABLED
        return runPrefillBlackwell(params, stream);
#else
        return -1;
#endif
    case GDNBackend::kPrefill: return runPrefill(params, stream);
    }
    return -1;
}

int CuteDslGDNRunner::runPrefillPackedVarlen(GDNParams const& params, cudaStream_t stream)
{
    if (params.q == nullptr || params.k == nullptr || params.v == nullptr || params.a == nullptr || params.b == nullptr
        || params.A_log == nullptr || params.dt_bias == nullptr || params.o == nullptr || params.h0_source == nullptr
        || params.cu_seqlens == nullptr || params.n <= 0 || params.total_tokens <= 0)
    {
        LOG_ERROR("Packed-varlen GDN requires packed tensors, cu_seqlens, states, and positive dimensions.");
        return -1;
    }
    if (params.k_dim != 128 || params.v_dim != 128 || params.h <= 0 || params.hv < params.h
        || params.hv % params.h != 0)
    {
        LOG_ERROR("Packed-varlen GDN requires K = V = 128 and hv to be a positive multiple of h.");
        return -1;
    }
    if (stream == nullptr)
    {
        LOG_ERROR("Packed-varlen GDN requires an explicit CUDA stream.");
        return -1;
    }
    if (params.state_indices == nullptr && params.state_pool_rows > 0 && params.state_pool_rows < params.n)
    {
        LOG_ERROR("Packed-varlen GDN requires at least n state rows without state_indices.");
        return -1;
    }
    gdn_prefill_varlen_Tensor_q_t qTensor{};
    SET_3D_TENSOR(qTensor, params.q, params.total_tokens, params.h, params.k_dim);
    gdn_prefill_varlen_Tensor_k_t kTensor{};
    SET_3D_TENSOR(kTensor, params.k, params.total_tokens, params.h, params.k_dim);
    gdn_prefill_varlen_Tensor_v_t vTensor{};
    SET_3D_TENSOR(vTensor, params.v, params.total_tokens, params.hv, params.v_dim);
    gdn_prefill_varlen_Tensor_a_t aTensor{};
    SET_2D_TENSOR(aTensor, params.a, params.total_tokens, params.hv);
    gdn_prefill_varlen_Tensor_b_t bTensor{};
    SET_2D_TENSOR(bTensor, params.b, params.total_tokens, params.hv);
    gdn_prefill_varlen_Tensor_A_log_t aLogTensor{};
    SET_1D_TENSOR(aLogTensor, params.A_log, params.hv);
    gdn_prefill_varlen_Tensor_dt_bias_t dtBiasTensor{};
    SET_1D_TENSOR(dtBiasTensor, params.dt_bias, params.hv);
    gdn_prefill_varlen_Tensor_h0_source_t h0Tensor{};
    h0Tensor.data = params.h0_source;
    h0Tensor.dynamic_shapes[0] = params.state_pool_rows > 0 ? params.state_pool_rows : params.n;
    h0Tensor.dynamic_shapes[1] = params.hv;
    h0Tensor.dynamic_strides[0] = static_cast<int64_t>(params.hv) * params.k_dim * params.v_dim;
    gdn_prefill_varlen_Tensor_state_indices_t stateIndicesTensor{};
    SET_1D_TENSOR(
        stateIndicesTensor, params.state_indices != nullptr ? params.state_indices : params.cu_seqlens, params.n);
    gdn_prefill_varlen_Tensor_context_lengths_t cuSeqlensTensor{};
    SET_1D_TENSOR(cuSeqlensTensor, params.cu_seqlens, params.n + 1);
    gdn_prefill_varlen_Tensor_o_t oTensor{};
    SET_3D_TENSOR(oTensor, params.o, params.total_tokens, params.hv, params.v_dim);
    return cute_dsl_gdn_prefill_varlen_wrapper(&sVarlenPrefillModule.module, &qTensor, &kTensor, &vTensor, &aTensor,
        &bTensor, &aLogTensor, &dtBiasTensor, &h0Tensor, &stateIndicesTensor, params.state_indices != nullptr,
        &cuSeqlensTensor, &oTensor, params.total_tokens, stream);
}

int CuteDslGDNRunner::runDecode(GDNParams const& params, cudaStream_t stream)
{
    int32_t const n = params.n;
    int32_t const h = params.h;
    int32_t const hv = params.hv;
    int32_t const k = params.k_dim;
    int32_t const v = params.v_dim;

    if (params.seq_len != 1)
    {
        LOG_ERROR("CuTe DSL GDN decode requires seq_len == 1, got %d", params.seq_len);
        return -1;
    }

    gdn_decode_Tensor_q_t qTensor{};
    SET_4D_TENSOR(qTensor, params.q, n, 1, h, k);

    gdn_decode_Tensor_k_t kTensor{};
    SET_4D_TENSOR(kTensor, params.k, n, 1, h, k);

    gdn_decode_Tensor_v_t vTensor{};
    SET_4D_TENSOR(vTensor, params.v, n, 1, hv, v);

    gdn_decode_Tensor_a_t aTensor{};
    SET_3D_TENSOR(aTensor, params.a, n, 1, hv);

    gdn_decode_Tensor_b_t bTensor{};
    SET_3D_TENSOR(bTensor, params.b, n, 1, hv);

    gdn_decode_Tensor_A_log_t A_logTensor{};
    SET_1D_TENSOR(A_logTensor, params.A_log, hv);

    gdn_decode_Tensor_dt_bias_t dt_biasTensor{};
    SET_1D_TENSOR(dt_biasTensor, params.dt_bias, hv);

    gdn_decode_Tensor_h0_source_t h0_sourceTensor{};
    h0_sourceTensor.data = params.h0_source;
    h0_sourceTensor.dynamic_shapes[0] = params.state_pool_rows > 0 ? params.state_pool_rows : n;
    h0_sourceTensor.dynamic_shapes[1] = params.hv;
    h0_sourceTensor.dynamic_strides[0] = static_cast<int64_t>(params.hv) * params.k_dim * params.v_dim;

    gdn_decode_Tensor_context_lengths_t contextLengthsTensor{};
    SET_1D_TENSOR(contextLengthsTensor, params.context_lengths, n);

    gdn_decode_Tensor_state_indices_t stateIndicesTensor{};
    SET_1D_TENSOR(
        stateIndicesTensor, params.state_indices != nullptr ? params.state_indices : params.context_lengths, n);

    gdn_decode_Tensor_o_t oTensor{};
    SET_4D_TENSOR(oTensor, params.o, n, 1, hv, v);

    return cute_dsl_gdn_decode_wrapper(&sDecodeModule.module, &qTensor, &kTensor, &vTensor, &aTensor, &bTensor,
        &A_logTensor, &dt_biasTensor, &h0_sourceTensor, &stateIndicesTensor, params.state_indices != nullptr,
        &contextLengthsTensor, &oTensor, stream);
}

int CuteDslGDNRunner::runPrefill(GDNParams const& params, cudaStream_t stream)
{
    int32_t const n = params.n;
    int32_t const seq_len = params.seq_len;
    int32_t const h = params.h;
    int32_t const hv = params.hv;
    int32_t const k = params.k_dim;
    int32_t const v = params.v_dim;

    gdn_prefill_Tensor_q_t qTensor{};
    SET_4D_TENSOR(qTensor, params.q, n, seq_len, h, k);

    gdn_prefill_Tensor_k_t kTensor{};
    SET_4D_TENSOR(kTensor, params.k, n, seq_len, h, k);

    gdn_prefill_Tensor_v_t vTensor{};
    SET_4D_TENSOR(vTensor, params.v, n, seq_len, hv, v);

    gdn_prefill_Tensor_a_t aTensor{};
    SET_3D_TENSOR(aTensor, params.a, n, seq_len, hv);

    gdn_prefill_Tensor_b_t bTensor{};
    SET_3D_TENSOR(bTensor, params.b, n, seq_len, hv);

    gdn_prefill_Tensor_A_log_t A_logTensor{};
    SET_1D_TENSOR(A_logTensor, params.A_log, hv);

    gdn_prefill_Tensor_dt_bias_t dt_biasTensor{};
    SET_1D_TENSOR(dt_biasTensor, params.dt_bias, hv);

    gdn_prefill_Tensor_h0_source_t h0_sourceTensor{};
    h0_sourceTensor.data = params.h0_source;
    h0_sourceTensor.dynamic_shapes[0] = params.state_pool_rows > 0 ? params.state_pool_rows : n;
    h0_sourceTensor.dynamic_shapes[1] = params.hv;
    h0_sourceTensor.dynamic_strides[0] = static_cast<int64_t>(params.hv) * params.k_dim * params.v_dim;

    gdn_prefill_Tensor_context_lengths_t contextLengthsTensor{};
    SET_1D_TENSOR(contextLengthsTensor, params.context_lengths, n);

    gdn_prefill_Tensor_state_indices_t stateIndicesTensor{};
    SET_1D_TENSOR(
        stateIndicesTensor, params.state_indices != nullptr ? params.state_indices : params.context_lengths, n);

    gdn_prefill_Tensor_o_t oTensor{};
    SET_4D_TENSOR(oTensor, params.o, n, seq_len, hv, v);

    return cute_dsl_gdn_prefill_wrapper(&sPrefillModule.module, &qTensor, &kTensor, &vTensor, &aTensor, &bTensor,
        &A_logTensor, &dt_biasTensor, &h0_sourceTensor, &stateIndicesTensor, params.state_indices != nullptr,
        &contextLengthsTensor, &oTensor, seq_len, stream);
}

int CuteDslGDNRunner::runPrefillBlackwell(GDNParams const& params, cudaStream_t stream)
{
#ifdef CUTE_DSL_GDN_BLACKWELL_ENABLED
    int32_t const n = params.n;
    int32_t const seq_len = params.seq_len;
    int32_t const h = params.h;
    int32_t const hv = params.hv;
    int32_t const k = params.k_dim;
    int32_t const v = params.v_dim;

    // L2-normalize Q and K in-place.  The Blackwell kernel expects pre-normalized
    // Q/K so that QK^T, KK^T, state update, and output paths are all consistent.
    launchGdnL2NormQK(params.q, params.k, n, seq_len, h, k, stream);

    // Set up tensor structs for fused Blackwell kernel (g/beta computed inline in warp 7)
    gdn_prefill_blackwell_Tensor_q_t qTensor{};
    SET_4D_TENSOR(qTensor, params.q, n, seq_len, h, k);

    gdn_prefill_blackwell_Tensor_k_t kTensor{};
    SET_4D_TENSOR(kTensor, params.k, n, seq_len, h, k);

    gdn_prefill_blackwell_Tensor_v_t vTensor{};
    SET_4D_TENSOR(vTensor, params.v, n, seq_len, hv, v);

    gdn_prefill_blackwell_Tensor_a_t aTensor{};
    SET_3D_TENSOR(aTensor, params.a, n, seq_len, hv);

    gdn_prefill_blackwell_Tensor_b_t bTensor{};
    SET_3D_TENSOR(bTensor, params.b, n, seq_len, hv);

    // A_log and dt_bias are constant-shape tensors in the Blackwell kernel — data pointer only.
    gdn_prefill_blackwell_Tensor_A_log_t A_logTensor{};
    A_logTensor.data = params.A_log;

    gdn_prefill_blackwell_Tensor_dt_bias_t dt_biasTensor{};
    dt_biasTensor.data = params.dt_bias;

    // The Blackwell MMA computes state = V^T * K in V-major (d_v, d_k) order,
    // while sequential/decode kernels use K-major (d_k, d_v).  We transpose
    // h0 before and after the kernel to bridge this convention mismatch.
    // The kernel is not in-place safe, so we ping-pong between h0_source and h0_scratch.
    size_t const h0ScratchBytes = static_cast<size_t>(n) * hv * k * v * sizeof(float);
    if (params.h0_scratch == nullptr)
    {
        LOG_WARNING(
            "GDN Blackwell prefill: h0_scratch not provided in GDNParams — "
            "caller must allocate [n=%d, hv=%d, k=%d, v=%d] f32 scratch and set params.h0_scratch.",
            n, hv, k, v);
        return -1;
    }

    int32_t const numStateBlocks = n * hv;

    // Step 1: Gather selected resident rows, if needed, and transpose K-major state into dense V-major scratch.
    if (params.state_indices != nullptr)
    {
        launchGdnStateGatherTranspose(
            params.h0_source, params.h0_scratch, params.state_indices, n, params.state_pool_rows, hv, k, stream);
    }
    else
    {
        launchGdnStateTranspose(params.h0_source, params.h0_scratch, numStateBlocks, k, stream);
    }

    gdn_prefill_blackwell_Tensor_h0_in_t h0InTensor{};
    h0InTensor.data = params.h0_scratch; // V-major initial state
    h0InTensor.dynamic_shapes[0] = n;
    h0InTensor.dynamic_shapes[1] = hv;
    h0InTensor.dynamic_strides[0] = static_cast<int64_t>(hv) * k * v;

    gdn_prefill_blackwell_Tensor_h0_out_t h0OutTensor{};
    h0OutTensor.data = params.h0_source; // V-major output written here
    h0OutTensor.dynamic_shapes[0] = params.state_pool_rows > 0 ? params.state_pool_rows : n;
    h0OutTensor.dynamic_shapes[1] = hv;
    h0OutTensor.dynamic_strides[0] = static_cast<int64_t>(hv) * k * v;

    gdn_prefill_blackwell_Tensor_state_indices_t stateIndicesTensor{};
    SET_1D_TENSOR(
        stateIndicesTensor, params.state_indices != nullptr ? params.state_indices : params.context_lengths, n);

    // cu_seqlens [N+1]: prefix-sum of context_lengths, computed by the plugin before launch.
    gdn_prefill_blackwell_Tensor_cu_seqlens_t cuSeqLensTensor{};
    SET_1D_TENSOR(cuSeqLensTensor, params.cu_seqlens, n + 1);

    gdn_prefill_blackwell_Tensor_o_t oTensor{};
    SET_4D_TENSOR(oTensor, params.o, n, seq_len, hv, v);

    // Step 2: Run the Blackwell prefill kernel.
    int32_t const result = cute_dsl_gdn_prefill_blackwell_wrapper(&sBlackwellPrefillModule.module, &qTensor, &kTensor,
        &vTensor, &aTensor, &bTensor, &A_logTensor, &dt_biasTensor, &h0InTensor, &h0OutTensor, &stateIndicesTensor,
        params.state_indices != nullptr, &oTensor, &cuSeqLensTensor, getDeviceMultiProcessorCount(), stream);
    if (result != 0)
    {
        return result;
    }

    if (params.state_indices != nullptr)
    {
        launchGdnStateIndexedTransposeInPlace(
            params.h0_source, params.state_indices, n, params.state_pool_rows, hv, k, stream);
    }
    else
    {
        launchGdnStateTranspose(params.h0_source, params.h0_scratch, numStateBlocks, k, stream);
        CUDA_CHECK(
            cudaMemcpyAsync(params.h0_source, params.h0_scratch, h0ScratchBytes, cudaMemcpyDeviceToDevice, stream));
    }
    return 0;
#else
    static_cast<void>(params);
    static_cast<void>(stream);
    LOG_ERROR("Blackwell GDN prefill not compiled in this build.");
    return -1;
#endif
}

int CuteDslGDNRunner::runPrefillBlackwellVarlen(
    [[maybe_unused]] GDNParams const& params, [[maybe_unused]] cudaStream_t stream)
{
#ifdef CUTE_DSL_GDN_BLACKWELL_ENABLED
    int32_t const n = params.n;
    int32_t const totalTokens = params.total_tokens > 0 ? params.total_tokens : params.seq_len;
    int32_t const h = params.h;
    int32_t const hv = params.hv;
    int32_t const k = params.k_dim;
    int32_t const v = params.v_dim;
    if (n <= 0 || totalTokens <= 0)
    {
        LOG_ERROR("Packed-varlen GDN prefill requires positive batch and total token counts.");
        return -1;
    }
    if (h <= 0 || hv < h || hv % h != 0)
    {
        LOG_ERROR("Packed-varlen GDN prefill requires hv to be a positive multiple of h, got h=%d, hv=%d.", h, hv);
        return -1;
    }
    if (k != 128 || v != 128)
    {
        LOG_ERROR("Packed-varlen GDN prefill requires k_dim == v_dim == 128, got k_dim=%d, v_dim=%d.", k, v);
        return -1;
    }
    if (params.q == nullptr || params.k == nullptr || params.v == nullptr || params.a == nullptr || params.b == nullptr
        || params.A_log == nullptr || params.dt_bias == nullptr || params.h0_source == nullptr || params.o == nullptr)
    {
        LOG_ERROR("Packed-varlen GDN prefill requires all input, state, and output pointers.");
        return -1;
    }
    if (stream == nullptr)
    {
        LOG_ERROR("Packed-varlen GDN prefill requires an explicit CUDA stream.");
        return -1;
    }
    if (params.h0_scratch == nullptr)
    {
        LOG_ERROR("Packed-varlen GDN prefill requires h0_scratch.");
        return -1;
    }
    if (params.cu_seqlens == nullptr)
    {
        LOG_ERROR("Packed-varlen GDN prefill requires cu_seqlens.");
        return -1;
    }
    if (params.tensormap_scratch == nullptr)
    {
        LOG_ERROR("Packed-varlen GDN prefill requires tensor-map scratch.");
        return -1;
    }
    bool const useStateIndices = params.state_indices != nullptr;
    if (useStateIndices && params.h0_out_scratch == nullptr)
    {
        LOG_ERROR("Packed-varlen GDN prefill with state_indices requires h0_out_scratch.");
        return -1;
    }
    int32_t const smCount = getDeviceMultiProcessorCount();
    if (smCount <= 0 || smCount > kBlackwellRaggedMaxSMCount)
    {
        LOG_ERROR("Packed-varlen GDN prefill supports 1 to %d SMs, got %d.", kBlackwellRaggedMaxSMCount, smCount);
        return -1;
    }
    launchGdnL2NormQK(params.q, params.k, 1, totalTokens, h, k, stream);

    // The ragged kernel maps s_in and s_out identically and s_out is stored without a transpose, so the initial
    // state keeps the resident K-major layout.
    if (useStateIndices)
    {
        launchGdnStateGather(
            params.h0_source, params.h0_scratch, params.state_indices, n, hv, params.state_pool_rows, k, v, stream);
    }
    else
    {
        CUDA_CHECK(cudaMemcpyAsync(params.h0_scratch, params.h0_source,
            static_cast<size_t>(n) * hv * k * v * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }

    gdn_prefill_blackwell_varlen_Tensor_q_t qTensor{};
    SET_3D_TENSOR(qTensor, params.q, totalTokens, h, k);

    gdn_prefill_blackwell_varlen_Tensor_k_t kTensor{};
    SET_3D_TENSOR(kTensor, params.k, totalTokens, h, k);

    gdn_prefill_blackwell_varlen_Tensor_v_t vTensor{};
    SET_3D_TENSOR(vTensor, params.v, totalTokens, hv, v);

    gdn_prefill_blackwell_varlen_Tensor_a_t aTensor{};
    SET_2D_TENSOR(aTensor, params.a, totalTokens, hv);

    gdn_prefill_blackwell_varlen_Tensor_b_t bTensor{};
    SET_2D_TENSOR(bTensor, params.b, totalTokens, hv);

    gdn_prefill_blackwell_varlen_Tensor_A_log_t ALogTensor{};
    SET_1D_TENSOR(ALogTensor, params.A_log, hv);

    gdn_prefill_blackwell_varlen_Tensor_dt_bias_t dtBiasTensor{};
    SET_1D_TENSOR(dtBiasTensor, params.dt_bias, hv);

    gdn_prefill_blackwell_varlen_Tensor_s_in_t h0InTensor{};
    SET_4D_TENSOR(h0InTensor, params.h0_scratch, n, hv, k, v);

    gdn_prefill_blackwell_varlen_Tensor_s_out_t h0OutTensor{};
    SET_4D_TENSOR(h0OutTensor, useStateIndices ? params.h0_out_scratch : params.h0_source, n, hv, k, v);

    gdn_prefill_blackwell_varlen_Tensor_o_t oTensor{};
    SET_3D_TENSOR(oTensor, params.o, totalTokens, hv, v);

    gdn_prefill_blackwell_varlen_Tensor_cu_seqlens_t cuSeqLensTensor{};
    SET_1D_TENSOR(cuSeqLensTensor, params.cu_seqlens, n + 1);

    gdn_prefill_blackwell_varlen_Tensor_tensormap_workspace_t tensormapWorkspaceTensor{};
    tensormapWorkspaceTensor.data = params.tensormap_scratch;

    float const scale = 1.0F / std::sqrt(static_cast<float>(k));
    int32_t const result = cute_dsl_gdn_prefill_blackwell_varlen_wrapper(&sBlackwellVarlenPrefillModule.module,
        &qTensor, &kTensor, &vTensor, &aTensor, &bTensor, &ALogTensor, &dtBiasTensor, &oTensor, &cuSeqLensTensor,
        &h0InTensor, &h0OutTensor, scale, &tensormapWorkspaceTensor, smCount, stream);
    if (result != 0)
    {
        return result;
    }

    if (useStateIndices)
    {
        launchGdnStateScatter(
            params.h0_out_scratch, params.h0_source, params.state_indices, n, params.state_pool_rows, hv, k, v, stream);
    }
    return 0;
#else
    LOG_ERROR("Packed-varlen Blackwell GDN prefill not compiled in this build.");
    return -1;
#endif
}

int CuteDslGDNRunner::runPrefillBlackwellGeforce(GDNParams const& params, cudaStream_t stream)
{
#ifdef CUTE_DSL_GDN_BLACKWELL_GEFORCE_ENABLED
    if (params.tensormap_scratch == nullptr)
    {
        LOG_ERROR("GDN Blackwell GeForce prefill requires tensor-map scratch.");
        return -1;
    }

    int32_t const n = params.n;
    int32_t const seqLen = params.seq_len;
    int32_t const h = params.h;
    int32_t const hv = params.hv;
    int32_t const k = params.k_dim;
    int32_t const v = params.v_dim;
    int32_t const smCount = getDeviceMultiProcessorCount();
    if (smCount > kBlackwellGeforceMaxSMCount)
    {
        LOG_ERROR(
            "GDN Blackwell GeForce prefill supports at most %d SMs, got %d.", kBlackwellGeforceMaxSMCount, smCount);
        return -1;
    }

    // Match the existing optimized Blackwell path: all consumers must observe
    // the same normalized Q/K values. The effective PDL value is shared by the
    // dual-role combined Q/K and generated fused GDN launches.
    int32_t const enablePdl = useGdnPdl(params.enablePdl, seqLen, params.smVersion) ? 1 : 0;
    cudaError_t const qkNormResult
        = launchGdnL2NormQKFusedSm12x(params.q, params.k, n, seqLen, h, k, enablePdl != 0, stream);
    if (qkNormResult != cudaSuccess)
    {
        LOG_ERROR("GDN Blackwell GeForce Q/K normalization launch failed: %s", cudaGetErrorString(qkNormResult));
        return -1;
    }

    gdn_prefill_blackwell_geforce_Tensor_q_t qTensor{};
    SET_4D_TENSOR(qTensor, params.q, n, seqLen, h, k);
    gdn_prefill_blackwell_geforce_Tensor_k_t kTensor{};
    SET_4D_TENSOR(kTensor, params.k, n, seqLen, h, k);
    gdn_prefill_blackwell_geforce_Tensor_v_t vTensor{};
    SET_4D_TENSOR(vTensor, params.v, n, seqLen, hv, v);
    gdn_prefill_blackwell_geforce_Tensor_a_t aTensor{};
    SET_3D_TENSOR(aTensor, params.a, n, seqLen, hv);
    gdn_prefill_blackwell_geforce_Tensor_b_t bTensor{};
    SET_3D_TENSOR(bTensor, params.b, n, seqLen, hv);

    gdn_prefill_blackwell_geforce_Tensor_A_log_t ALogTensor{};
    SET_1D_TENSOR(ALogTensor, params.A_log, hv);
    gdn_prefill_blackwell_geforce_Tensor_dt_bias_t dtBiasTensor{};
    SET_1D_TENSOR(dtBiasTensor, params.dt_bias, hv);

    // Active resident rows are unique, so each CTA exclusively owns one
    // state slice until its register-resident update is written back.
    gdn_prefill_blackwell_geforce_Tensor_h0_in_t h0InTensor{};
    h0InTensor.data = params.h0_source;
    h0InTensor.dynamic_shapes[0] = params.state_pool_rows > 0 ? params.state_pool_rows : n;
    h0InTensor.dynamic_shapes[1] = hv;
    h0InTensor.dynamic_strides[0] = static_cast<int64_t>(hv) * k * v;

    gdn_prefill_blackwell_geforce_Tensor_h0_out_t h0OutTensor{};
    h0OutTensor.data = params.h0_source;
    h0OutTensor.dynamic_shapes[0] = params.state_pool_rows > 0 ? params.state_pool_rows : n;
    h0OutTensor.dynamic_shapes[1] = hv;
    h0OutTensor.dynamic_strides[0] = static_cast<int64_t>(hv) * k * v;

    gdn_prefill_blackwell_geforce_Tensor_state_indices_t stateIndicesTensor{};
    SET_1D_TENSOR(
        stateIndicesTensor, params.state_indices != nullptr ? params.state_indices : params.context_lengths, n);

    gdn_prefill_blackwell_geforce_Tensor_context_lengths_t contextLengthsTensor{};
    SET_1D_TENSOR(contextLengthsTensor, params.context_lengths, n);
    gdn_prefill_blackwell_geforce_Tensor_o_t oTensor{};
    SET_4D_TENSOR(oTensor, params.o, n, seqLen, hv, v);

    gdn_prefill_blackwell_geforce_Tensor_tensormap_scratch_t tensormapScratchTensor{};
    SET_1D_TENSOR(tensormapScratchTensor, params.tensormap_scratch,
        kBlackwellGeforceMaxSMCount * kBlackwellGeforceTensorMapDescriptorBytes);

    return cute_dsl_gdn_prefill_blackwell_geforce_wrapper(&sBlackwellGeforcePrefillModule.module, &qTensor, &kTensor,
        &vTensor, &aTensor, &bTensor, &ALogTensor, &dtBiasTensor, &h0InTensor, &h0OutTensor, &stateIndicesTensor,
        params.state_indices != nullptr, &contextLengthsTensor, &oTensor, &tensormapScratchTensor, enablePdl, stream);
#else
    static_cast<void>(params);
    static_cast<void>(stream);
    LOG_ERROR("Blackwell GeForce GDN prefill not compiled in this build.");
    return -1;
#endif
}

int CuteDslGDNRunner::runPrefillBlackwellGeforceVarlen(GDNParams const& params, cudaStream_t stream)
{
#ifdef CUTE_DSL_GDN_BLACKWELL_GEFORCE_ENABLED
    int32_t const n = params.n;
    int32_t const totalTokens = params.total_tokens;
    int32_t const h = params.h;
    int32_t const hv = params.hv;
    int32_t const k = params.k_dim;
    int32_t const v = params.v_dim;
    if (!params.packed_varlen || params.cu_seqlens == nullptr || params.tensormap_scratch == nullptr
        || params.q == nullptr || params.k == nullptr || params.v == nullptr || params.a == nullptr
        || params.b == nullptr || params.A_log == nullptr || params.dt_bias == nullptr || params.o == nullptr
        || params.h0_source == nullptr || n <= 0 || totalTokens <= 0)
    {
        LOG_ERROR("Packed-varlen GeForce GDN requires packed tensors, cu_seqlens, states, and positive dimensions.");
        return -1;
    }
    if (h <= 0 || hv < h || hv % h != 0)
    {
        LOG_ERROR("Packed-varlen GeForce GDN requires hv to be a positive multiple of h, got h=%d, hv=%d.", h, hv);
        return -1;
    }
    if (k != 128 || v != 128)
    {
        LOG_ERROR("Packed-varlen GeForce GDN requires k_dim == v_dim == 128, got k_dim=%d, v_dim=%d.", k, v);
        return -1;
    }
    if (stream == nullptr)
    {
        LOG_ERROR("Packed-varlen GeForce GDN requires an explicit CUDA stream.");
        return -1;
    }
    if (params.state_indices != nullptr && params.state_pool_rows <= 0)
    {
        LOG_ERROR("Packed-varlen GeForce GDN with state_indices requires a state pool.");
        return -1;
    }
    int32_t const smCount = getDeviceMultiProcessorCount();
    if (smCount <= 0 || smCount > kBlackwellGeforceMaxSMCount)
    {
        LOG_ERROR("Packed-varlen GeForce GDN supports 1 to %d SMs, got %d.", kBlackwellGeforceMaxSMCount, smCount);
        return -1;
    }
    int32_t const enablePdl = useGdnPdl(params.enablePdl, totalTokens, params.smVersion) ? 1 : 0;
    cudaError_t const qkNormResult
        = launchGdnL2NormQKFusedSm12x(params.q, params.k, 1, totalTokens, h, k, enablePdl != 0, stream);
    if (qkNormResult != cudaSuccess)
    {
        LOG_ERROR("GDN Blackwell GeForce Q/K normalization launch failed: %s", cudaGetErrorString(qkNormResult));
        return -1;
    }

    gdn_prefill_blackwell_geforce_varlen_Tensor_q_t qTensor{};
    SET_3D_TENSOR(qTensor, params.q, totalTokens, h, k);
    gdn_prefill_blackwell_geforce_varlen_Tensor_k_t kTensor{};
    SET_3D_TENSOR(kTensor, params.k, totalTokens, h, k);
    gdn_prefill_blackwell_geforce_varlen_Tensor_v_t vTensor{};
    SET_3D_TENSOR(vTensor, params.v, totalTokens, hv, v);
    gdn_prefill_blackwell_geforce_varlen_Tensor_o_t oTensor{};
    SET_3D_TENSOR(oTensor, params.o, totalTokens, hv, v);
    gdn_prefill_blackwell_geforce_varlen_Tensor_a_t aTensor{};
    SET_2D_TENSOR(aTensor, params.a, totalTokens, hv);
    gdn_prefill_blackwell_geforce_varlen_Tensor_b_t bTensor{};
    SET_2D_TENSOR(bTensor, params.b, totalTokens, hv);
    gdn_prefill_blackwell_geforce_varlen_Tensor_A_log_t ALogTensor{};
    SET_1D_TENSOR(ALogTensor, params.A_log, hv);
    gdn_prefill_blackwell_geforce_varlen_Tensor_dt_bias_t dtBiasTensor{};
    SET_1D_TENSOR(dtBiasTensor, params.dt_bias, hv);
    int32_t const stateRows = params.state_pool_rows > 0 ? params.state_pool_rows : n;
    gdn_prefill_blackwell_geforce_varlen_Tensor_h0_in_t h0InTensor{};
    h0InTensor.data = params.h0_source;
    h0InTensor.dynamic_shapes[0] = stateRows;
    h0InTensor.dynamic_shapes[1] = hv;
    h0InTensor.dynamic_strides[0] = static_cast<int64_t>(hv) * k * v;
    gdn_prefill_blackwell_geforce_varlen_Tensor_h0_out_t h0OutTensor{};
    h0OutTensor.data = params.h0_source;
    h0OutTensor.dynamic_shapes[0] = stateRows;
    h0OutTensor.dynamic_shapes[1] = hv;
    h0OutTensor.dynamic_strides[0] = static_cast<int64_t>(hv) * k * v;
    gdn_prefill_blackwell_geforce_varlen_Tensor_state_indices_t stateIndicesTensor{};
    SET_1D_TENSOR(stateIndicesTensor, params.state_indices != nullptr ? params.state_indices : params.cu_seqlens, n);
    gdn_prefill_blackwell_geforce_varlen_Tensor_cu_seqlens_t cuSeqlensTensor{};
    SET_1D_TENSOR(cuSeqlensTensor, params.cu_seqlens, n + 1);
    gdn_prefill_blackwell_geforce_varlen_Tensor_tensormap_scratch_t tensormapScratchTensor{};
    SET_1D_TENSOR(tensormapScratchTensor, params.tensormap_scratch,
        kBlackwellGeforceMaxSMCount * kBlackwellGeforceTensorMapDescriptorBytes);
    return cute_dsl_gdn_prefill_blackwell_geforce_varlen_wrapper(&sBlackwellGeforceVarlenPrefillModule.module, &qTensor,
        &kTensor, &vTensor, &aTensor, &bTensor, &ALogTensor, &dtBiasTensor, &h0InTensor, &h0OutTensor,
        &stateIndicesTensor, params.state_indices != nullptr, &cuSeqlensTensor, n, &oTensor, &tensormapScratchTensor,
        enablePdl, stream);
#else
    static_cast<void>(params);
    static_cast<void>(stream);
    LOG_ERROR("Packed-varlen Blackwell GeForce GDN prefill not compiled in this build.");
    return -1;
#endif
}

int CuteDslGDNRunner::runDecodeMTP(GDNParams const& params, cudaStream_t stream)
{
    int32_t const n = params.n;
    int32_t const seq_len = params.seq_len;
    int32_t const h = params.h;
    int32_t const hv = params.hv;
    int32_t const k = params.k_dim;
    int32_t const v = params.v_dim;

    if (seq_len < 1)
    {
        LOG_ERROR("CuTe DSL GDN MTP decode requires seq_len >= 1, got %d", seq_len);
        return -1;
    }

    // Must match T_MAX_AOT in gdn_decode_mtp.py.
    constexpr int32_t kMTPMaxSeqLen = 16;
    if (seq_len > kMTPMaxSeqLen)
    {
        LOG_ERROR("CuTe DSL GDN MTP decode requires seq_len <= %d, got %d", kMTPMaxSeqLen, seq_len);
        return -1;
    }

    // q / k : [n, seq_len, h, k]
    gdn_decode_mtp_cache_Tensor_q_t qTensor{};
    SET_4D_TENSOR(qTensor, params.q, n, seq_len, h, k);

    gdn_decode_mtp_cache_Tensor_k_t kTensor{};
    SET_4D_TENSOR(kTensor, params.k, n, seq_len, h, k);

    // v : [n, seq_len, hv, v]
    gdn_decode_mtp_cache_Tensor_v_t vTensor{};
    SET_4D_TENSOR(vTensor, params.v, n, seq_len, hv, v);

    // a / b : [n, seq_len, hv]
    gdn_decode_mtp_cache_Tensor_a_t aTensor{};
    SET_3D_TENSOR(aTensor, params.a, n, seq_len, hv);

    gdn_decode_mtp_cache_Tensor_b_t bTensor{};
    SET_3D_TENSOR(bTensor, params.b, n, seq_len, hv);

    // A_log / dt_bias : [hv]
    gdn_decode_mtp_cache_Tensor_A_log_t A_logTensor{};
    SET_1D_TENSOR(A_logTensor, params.A_log, hv);

    gdn_decode_mtp_cache_Tensor_dt_bias_t dt_biasTensor{};
    SET_1D_TENSOR(dt_biasTensor, params.dt_bias, hv);

    // h0_source : [n, hv, k, v]  (batch-dense, in-place updated)
    gdn_decode_mtp_cache_Tensor_h0_source_t h0Tensor{};
    h0Tensor.data = params.h0_source;
    h0Tensor.dynamic_shapes[0] = n;
    h0Tensor.dynamic_shapes[1] = hv;
    h0Tensor.dynamic_strides[0] = static_cast<int64_t>(hv) * k * v;

    // o : [n, seq_len, hv, v]
    gdn_decode_mtp_cache_Tensor_o_t oTensor{};
    SET_4D_TENSOR(oTensor, params.o, n, seq_len, hv, v);

    if (params.intermediate_states == nullptr)
    {
        LOG_ERROR("CuTe DSL GDN MTP: intermediate_states is null.");
        return -1;
    }

    // intermediate_states : [n, seq_len, hv, k, v]
    gdn_decode_mtp_cache_Tensor_intermediate_states_t intermTensor{};
    intermTensor.data = params.intermediate_states;
    intermTensor.dynamic_shapes[0] = n;
    intermTensor.dynamic_shapes[1] = seq_len;
    intermTensor.dynamic_shapes[2] = hv;
    intermTensor.dynamic_strides[0] = static_cast<int64_t>(seq_len) * hv * k * v;
    intermTensor.dynamic_strides[1] = static_cast<int64_t>(hv) * k * v;
    intermTensor.dynamic_strides[2] = static_cast<int64_t>(k) * v;
    intermTensor.dynamic_strides[3] = static_cast<int64_t>(v);

    return cute_dsl_gdn_decode_mtp_cache_wrapper(&sMTPDecodeCacheModule.module, &h0Tensor, &qTensor, &kTensor, &vTensor,
        &aTensor, &bTensor, &A_logTensor, &dt_biasTensor, &oTensor, &intermTensor, seq_len, stream);
}

} // namespace trt_edgellm

#endif // CUTE_DSL_GDN_ENABLED
