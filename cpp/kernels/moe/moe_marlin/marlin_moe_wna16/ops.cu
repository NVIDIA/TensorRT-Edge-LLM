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

/* Adapted from https://github.com/vllm-project/vllm/blob/v0.14.0/csrc/moe/marlin_moe_wna16/ops.cu
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 */
/*
 * Modified by Neural Magic
 * Copyright (C) Marlin.2024 Elias Frantar
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *         http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * Adapted from https://github.com/IST-DASLab/marlin
 */
#include <cuda_runtime.h>

#ifndef MARLIN_NAMESPACE_NAME
#define MARLIN_NAMESPACE_NAME marlin_moe_wna16
#endif

#include "kernel.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

// Simple check macros - no framework dependencies
#define MARLIN_CHECK(cond, msg)                                                                                        \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(cond))                                                                                                   \
        {                                                                                                              \
            throw std::runtime_error(std::string("Marlin kernel error: ") + (msg));                                    \
        }                                                                                                              \
    } while (0)

#define MARLIN_CHECK_FMT(cond, fmt, ...)                                                                               \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(cond))                                                                                                   \
        {                                                                                                              \
            char buf[512];                                                                                             \
            snprintf(buf, sizeof(buf), fmt, ##__VA_ARGS__);                                                            \
            throw std::runtime_error(std::string("Marlin kernel error: ") + buf);                                      \
        }                                                                                                              \
    } while (0)

#define STATIC_ASSERT_SCALAR_TYPE_VALID(scalar_t)                                                                      \
    static_assert(std::is_same<scalar_t, half>::value || std::is_same<scalar_t, nv_bfloat16>::value,                   \
        "only float16 and bfloat16 is supported");

namespace MARLIN_NAMESPACE_NAME
{

__global__ void MarlinDefault(MARLIN_KERNEL_PARAMS){};

using MarlinFuncPtr = void (*)(MARLIN_KERNEL_PARAMS);

// For a given "a" of size [M,K] performs a permutation of the K columns based
// on the given "perm" indices.
template <int moe_block_size>
__global__ void permute_cols_kernel(int4 const* __restrict__ a_int4_ptr, int const* __restrict__ perm_int_ptr,
    int4* __restrict__ out_int4_ptr, int32_t const* __restrict__ sorted_token_ids_ptr,
    int32_t const* __restrict__ expert_ids_ptr, int32_t const* __restrict__ num_tokens_past_padded_ptr, int size_m,
    int size_k, int top_k)
{
    int num_tokens_past_padded = num_tokens_past_padded_ptr[0];
    int num_moe_blocks = div_ceil(num_tokens_past_padded, moe_block_size);
    int32_t block_sorted_ids[moe_block_size];
    int block_num_valid_tokens = 0;
    int64_t old_expert_id = 0;
    int64_t expert_id = 0;
    int row_stride = size_k * sizeof(half) / 16;

    auto read_moe_block_data = [&](int block_id) {
        block_num_valid_tokens = moe_block_size;
        int4* tmp_block_sorted_ids = reinterpret_cast<int4*>(block_sorted_ids);
        for (int i = 0; i < moe_block_size / 4; i++)
        {
            tmp_block_sorted_ids[i] = ((int4*) sorted_token_ids_ptr)[block_id * moe_block_size / 4 + i];
        }
        for (int i = 0; i < moe_block_size; i++)
        {
            if (block_sorted_ids[i] >= size_m * top_k)
            {
                block_num_valid_tokens = i;
                break;
            };
        }
    };

    auto permute_row = [&](int row) {
        int iters = size_k / default_threads;
        int rest = size_k % default_threads;

        int in_offset = (row / top_k) * row_stride;
        int out_offset = row * row_stride;

        half const* a_row_half = reinterpret_cast<half const*>(a_int4_ptr + in_offset);
        half* out_half = reinterpret_cast<half*>(out_int4_ptr + out_offset);

        int base_k = 0;

        for (int i = 0; i < iters; i++)
        {
            auto cur_k = base_k + threadIdx.x;
            int src_pos = perm_int_ptr[cur_k];

            out_half[cur_k] = a_row_half[src_pos];

            base_k += default_threads;
        }

        if (rest)
        {
            if (threadIdx.x < rest)
            {
                auto cur_k = base_k + threadIdx.x;
                int src_pos = perm_int_ptr[cur_k];

                out_half[cur_k] = a_row_half[src_pos];
            }
        }
    };

    for (int index = blockIdx.x; index < num_moe_blocks; index += gridDim.x)
    {
        old_expert_id = expert_id;
        int tmp_expert_id = expert_ids_ptr[index];
        if (tmp_expert_id == -1)
            continue;
        expert_id = tmp_expert_id;
        perm_int_ptr += (expert_id - old_expert_id) * size_k;
        read_moe_block_data(index);

        for (int i = 0; i < block_num_valid_tokens; i++)
            permute_row(block_sorted_ids[i]);
    }
}

typedef struct
{
    int thread_k;
    int thread_n;
    int num_threads;
} thread_config_t;

thread_config_t small_batch_thread_configs[] = {
    // Ordered by priority
    // thread_k, thread_n, num_threads
    {128, 128, 256}, {64, 128, 128}};

thread_config_t large_batch_thread_configs[] = {
    // Ordered by priority
    // thread_k, thread_n, num_threads
    {64, 256, 256}, {64, 128, 128}};

typedef struct
{
    int blocks_per_sm;
    thread_config_t tb_cfg;
} exec_config_t;

int get_scales_cache_size(thread_config_t const& th_config, int prob_m, int prob_n, int prob_k, int num_bits,
    int group_size, bool has_act_order, bool is_k_full, int stages)
{
    bool cache_scales_chunk = has_act_order && !is_k_full;

    int tb_n = th_config.thread_n;
    int tb_k = th_config.thread_k;

    // Get max scale groups per thread-block
    int tb_groups;
    if (group_size == -1)
    {
        tb_groups = 1;
    }
    else if (group_size == 0)
    {
        tb_groups = div_ceil(tb_k, 32); // Worst case is 32 group size
    }
    else
    {
        tb_groups = div_ceil(tb_k, group_size);
    }

    if (cache_scales_chunk)
    {
        int load_groups = tb_groups * stages * 2; // Chunk size is 2x pipeline over dim K
        load_groups = std::max(load_groups, 32);  // We load at least 32 scale groups
        return load_groups * tb_n * 2;
    }
    else
    {
        int tb_scales = tb_groups * tb_n * 2;

        return tb_scales * stages;
    }
}

int get_kernel_cache_size(thread_config_t const& th_config, bool m_block_size_8, int thread_m_blocks, int prob_m,
    int prob_n, int prob_k, int num_bits, int group_size, bool has_act_order, bool is_k_full, int has_zp,
    int is_zp_float, bool is_a_8bit, int stages)
{
    int pack_factor = 32 / num_bits;

    // Get B size
    int tb_k = th_config.thread_k;
    int tb_n = th_config.thread_n;
    int tb_m = thread_m_blocks * 16;

    // shm size for block_sorted_ids/rd_block_sorted_ids/block_topk_weights
    // both of them requires tb_m * 4 bytes (tb_m * int32 or tb_m * float32)
    int sh_block_meta_size = tb_m * 16;
    int sh_a_size = stages * (tb_m * tb_k) * (is_a_8bit ? 1 : 2);
    int sh_b_size = stages * (tb_k * tb_n / pack_factor) * 4;
    int sh_red_size = tb_m * (tb_n + 8) * 2;
    int sh_bias_size = tb_n * 2;
    int tmp_size = (sh_b_size > sh_red_size ? sh_red_size : sh_b_size) + sh_bias_size;
    tmp_size = std::max(std::max(sh_b_size, sh_red_size), tmp_size);

    int sh_s_size = get_scales_cache_size(
        th_config, prob_m, prob_n, prob_k, num_bits, group_size, has_act_order, is_k_full, stages);
    int sh_g_idx_size = has_act_order && !is_k_full ? stages * tb_k / 4 : 0;
    int sh_zp_size = 0;
    if (has_zp)
    {
        if (is_zp_float)
            sh_zp_size = sh_s_size;
        else if (num_bits == 4)
            sh_zp_size = sh_s_size / 4;
        else if (num_bits == 8)
            sh_zp_size = sh_s_size / 2;
    }

    int total_size = tmp_size + sh_a_size + sh_s_size + sh_zp_size + sh_g_idx_size + sh_block_meta_size;

    return total_size;
}

bool is_valid_config(thread_config_t const& th_config, bool m_block_size_8, int thread_m_blocks, int prob_m, int prob_n,
    int prob_k, int num_bits, int group_size, bool has_act_order, bool is_k_full, int has_zp, int is_zp_float,
    bool is_a_8bit, int stages, int max_shared_mem)
{
    // Sanity
    if (th_config.thread_k == -1 || th_config.thread_n == -1 || th_config.num_threads == -1)
    {
        return false;
    }

    // Verify K/N are divisible by thread K/N
    if (prob_k % th_config.thread_k != 0 || prob_n % th_config.thread_n != 0)
    {
        return false;
    }

    // Verify min for thread K/N
    if (th_config.thread_n < min_thread_n || th_config.thread_k < min_thread_k)
    {
        return false;
    }

    // num_threads must be at least 128 (= 4 warps)
    if (th_config.num_threads < 128)
    {
        return false;
    }

    // Check that pipeline fits into cache
    int cache_size = get_kernel_cache_size(th_config, m_block_size_8, thread_m_blocks, prob_m, prob_n, prob_k, num_bits,
        group_size, has_act_order, is_k_full, has_zp, is_zp_float, is_a_8bit, stages);
    return cache_size <= max_shared_mem;
}

MarlinFuncPtr get_marlin_kernel(trt_edgellm::marlin_dtypes::ScalarType const a_type,
    trt_edgellm::marlin_dtypes::ScalarType const b_type, trt_edgellm::marlin_dtypes::ScalarType const c_type,
    trt_edgellm::marlin_dtypes::ScalarType const s_type, int thread_m_blocks, int thread_n_blocks, int thread_k_blocks,
    bool m_block_size_8, bool has_act_order, bool has_zp, int group_blocks, int threads, bool is_zp_float, int stages)
{
    int num_bits = b_type.size_bits();
    auto kernel = MarlinDefault;

#if SUPPORTS_FP8
    // The NVFP4 A16 paths currently support only the four-stage pipeline instantiated below.
    bool const isNvfp4Fp16 = a_type == trt_edgellm::marlin_dtypes::kFloat16
        && b_type == trt_edgellm::marlin_dtypes::kFE2M1f && c_type == trt_edgellm::marlin_dtypes::kFloat16
        && s_type == trt_edgellm::marlin_dtypes::kFE4M3fn && !has_act_order && !has_zp && group_blocks == 1
        && !is_zp_float && stages == 4;
    bool const isNvfp4Bf16 = a_type == trt_edgellm::marlin_dtypes::kBFloat16
        && b_type == trt_edgellm::marlin_dtypes::kFE2M1f && c_type == trt_edgellm::marlin_dtypes::kBFloat16
        && s_type == trt_edgellm::marlin_dtypes::kFE4M3fn && !has_act_order && !has_zp && group_blocks == 1
        && !is_zp_float && stages == 4;
    if (isNvfp4Fp16)
    {
#define SELECT_NVFP4_FP16(THREADS, THREAD_M_BLOCKS, THREAD_N_BLOCKS, THREAD_K_BLOCKS, M_BLOCK_SIZE_8)                  \
    if (threads == THREADS && thread_m_blocks == THREAD_M_BLOCKS && thread_n_blocks == THREAD_N_BLOCKS                 \
        && thread_k_blocks == THREAD_K_BLOCKS && m_block_size_8 == M_BLOCK_SIZE_8)                                     \
    {                                                                                                                  \
        return Marlin<trt_edgellm::marlin_dtypes::kFloat16.id(), trt_edgellm::marlin_dtypes::kFE2M1f.id(),             \
            trt_edgellm::marlin_dtypes::kFloat16.id(), trt_edgellm::marlin_dtypes::kFE4M3fn.id(), THREADS,             \
            THREAD_M_BLOCKS, THREAD_N_BLOCKS, THREAD_K_BLOCKS, M_BLOCK_SIZE_8, 4, 1, false>;                           \
    }

        SELECT_NVFP4_FP16(256, 1, 8, 8, true)
        SELECT_NVFP4_FP16(128, 1, 8, 4, true)
        SELECT_NVFP4_FP16(256, 1, 8, 8, false)
        SELECT_NVFP4_FP16(128, 1, 8, 4, false)
        SELECT_NVFP4_FP16(256, 2, 16, 4, false)
        SELECT_NVFP4_FP16(128, 2, 8, 4, false)
        SELECT_NVFP4_FP16(256, 3, 16, 4, false)
        SELECT_NVFP4_FP16(128, 3, 8, 4, false)
        SELECT_NVFP4_FP16(256, 4, 16, 4, false)
        SELECT_NVFP4_FP16(128, 4, 8, 4, false)

#undef SELECT_NVFP4_FP16
    }
    if (isNvfp4Bf16)
    {
#define SELECT_NVFP4_BF16(THREADS, THREAD_M_BLOCKS, THREAD_N_BLOCKS, THREAD_K_BLOCKS, M_BLOCK_SIZE_8)                  \
    if (threads == THREADS && thread_m_blocks == THREAD_M_BLOCKS && thread_n_blocks == THREAD_N_BLOCKS                 \
        && thread_k_blocks == THREAD_K_BLOCKS && m_block_size_8 == M_BLOCK_SIZE_8)                                     \
    {                                                                                                                  \
        return Marlin<trt_edgellm::marlin_dtypes::kBFloat16.id(), trt_edgellm::marlin_dtypes::kFE2M1f.id(),            \
            trt_edgellm::marlin_dtypes::kBFloat16.id(), trt_edgellm::marlin_dtypes::kFE4M3fn.id(), THREADS,            \
            THREAD_M_BLOCKS, THREAD_N_BLOCKS, THREAD_K_BLOCKS, M_BLOCK_SIZE_8, 4, 1, false>;                           \
    }

        SELECT_NVFP4_BF16(256, 1, 8, 8, true)
        SELECT_NVFP4_BF16(128, 1, 8, 4, true)
        SELECT_NVFP4_BF16(256, 1, 8, 8, false)
        SELECT_NVFP4_BF16(128, 1, 8, 4, false)
        SELECT_NVFP4_BF16(256, 2, 16, 4, false)
        SELECT_NVFP4_BF16(128, 2, 8, 4, false)
        SELECT_NVFP4_BF16(256, 3, 16, 4, false)
        SELECT_NVFP4_BF16(128, 3, 8, 4, false)
        SELECT_NVFP4_BF16(256, 4, 16, 4, false)
        SELECT_NVFP4_BF16(128, 4, 8, 4, false)

#undef SELECT_NVFP4_BF16
    }
#endif // SUPPORTS_FP8

#include "kernel_selector.h"

    return kernel;
}

exec_config_t determine_exec_config(trt_edgellm::marlin_dtypes::ScalarType const& a_type,
    trt_edgellm::marlin_dtypes::ScalarType const& b_type, trt_edgellm::marlin_dtypes::ScalarType const& c_type,
    trt_edgellm::marlin_dtypes::ScalarType const& s_type, int prob_m, int prob_n, int prob_k, int num_experts,
    int top_k, int thread_m_blocks, bool m_block_size_8, int num_bits, int group_size, bool has_act_order,
    bool is_k_full, bool has_zp, bool is_zp_float, bool is_a_8bit, int stages, int max_shared_mem, int sms)
{
    exec_config_t exec_cfg = exec_config_t{1, thread_config_t{-1, -1, -1}};
    thread_config_t* thread_configs = thread_m_blocks > 1 ? large_batch_thread_configs : small_batch_thread_configs;
    int thread_configs_size = thread_m_blocks > 1 ? sizeof(large_batch_thread_configs) / sizeof(thread_config_t)
                                                  : sizeof(small_batch_thread_configs) / sizeof(thread_config_t);

    int count = 0;
    constexpr int device_max_reg_size = 255 * 1024;
    for (int i = 0; i < thread_configs_size; i++)
    {
        thread_config_t th_config = thread_configs[i];

        if (!is_valid_config(th_config, m_block_size_8, thread_m_blocks, prob_m, prob_n, prob_k, num_bits, group_size,
                has_act_order, is_k_full, has_zp, is_zp_float, is_a_8bit, stages, max_shared_mem - 512))
        {
            continue;
        }

        int cache_size = get_kernel_cache_size(th_config, m_block_size_8, thread_m_blocks, prob_m, prob_n, prob_k,
            num_bits, group_size, has_act_order, is_k_full, has_zp, is_zp_float, is_a_8bit, stages);

        int group_blocks = 0;
        if (!has_act_order)
        {
            group_blocks = group_size == -1 ? -1 : (group_size / 16);
        }

        auto kernel = get_marlin_kernel(a_type, b_type, c_type, s_type, thread_m_blocks, th_config.thread_n / 16,
            th_config.thread_k / 16, m_block_size_8, has_act_order, has_zp, group_blocks, th_config.num_threads,
            is_zp_float, stages);

        if (kernel == MarlinDefault)
            continue;

        cudaFuncAttributes attr;
        cudaFuncGetAttributes(&attr, kernel);
        int reg_size = std::max(attr.numRegs, 1) * th_config.num_threads * 4;
        int allow_count = std::min(device_max_reg_size / reg_size, max_shared_mem / (cache_size + 1536));
        if (thread_m_blocks == 1)
            allow_count = std::max(std::min(allow_count, 4), 1);
        else
            allow_count = std::max(std::min(allow_count, 2), 1);

        if (prob_n / th_config.thread_n * prob_m * top_k * 4 < sms * allow_count)
        {
            allow_count = std::max(prob_n / th_config.thread_n * prob_m * top_k * 4 / sms, 1);
        }

        if (allow_count > count)
        {
            count = allow_count;
            exec_cfg = {count, th_config};
        };
    }

    return exec_cfg;
}

// =============================================================================
// Raw Pointer Interface (marlin_mm)
// =============================================================================

void marlin_mm(void const* A, void const* B, void* C, void* C_tmp, void* b_bias, void* a_s, void* b_s, void* g_s,
    void* zp, void* g_idx, void* perm, void* a_tmp, void* sorted_token_ids, void* expert_ids,
    void* num_tokens_past_padded, void* topk_weights, int moe_block_size, int num_experts, int top_k,
    bool mul_topk_weights, int prob_m, int prob_n, int prob_k, void* workspace,
    trt_edgellm::marlin_dtypes::ScalarType const& a_type, trt_edgellm::marlin_dtypes::ScalarType const& b_type,
    trt_edgellm::marlin_dtypes::ScalarType const& c_type, trt_edgellm::marlin_dtypes::ScalarType const& s_type,
    bool has_bias, bool has_act_order, bool is_k_full, bool has_zp, int num_groups, int group_size, int dev,
    cudaStream_t stream, int thread_k, int thread_n, int sms, int blocks_per_sm, bool use_atomic_add,
    bool use_fp32_reduce, bool is_zp_float)
{
    int thread_m_blocks = div_ceil(moe_block_size, 16);
    bool m_block_size_8 = moe_block_size == 8;
    bool is_a_8bit = a_type.size_bits() == 8;

    MARLIN_CHECK_FMT(prob_m > 0 && prob_n > 0 && prob_k > 0, "Invalid MNK = [%d, %d, %d]", prob_m, prob_n, prob_k);

    int group_blocks = 0;
    if (has_act_order)
    {
        if (is_k_full)
        {
            MARLIN_CHECK(group_size != -1, "group_size must be != -1 for act_order with is_k_full");
            group_blocks = group_size / 16;
            MARLIN_CHECK_FMT(
                prob_k % group_blocks == 0, "prob_k = %d is not divisible by group_blocks = %d", prob_k, group_blocks);
        }
        else
        {
            MARLIN_CHECK(group_size == 0, "group_size must be 0 for act_order without is_k_full");
            group_blocks = 0;
        }
    }
    else
    {
        if (group_size == -1)
        {
            group_blocks = -1;
        }
        else
        {
            group_blocks = group_size / 16;
            MARLIN_CHECK_FMT(
                prob_k % group_blocks == 0, "prob_k = %d is not divisible by group_blocks = %d", prob_k, group_blocks);
        }
    }

    int num_bits = b_type.size_bits();
    int4 const* A_ptr = (int4 const*) A;
    int4 const* B_ptr = (int4 const*) B;
    int4* C_ptr = (int4*) C;
    int4* C_tmp_ptr = (int4*) C_tmp;
    int4 const* bias_ptr = (int4 const*) b_bias;
    float const* a_s_ptr = (float const*) a_s;
    int4 const* b_s_ptr = (int4 const*) b_s;
    uint16_t const* g_s_ptr = (uint16_t const*) g_s;
    int4 const* zp_ptr = (int4 const*) zp;
    int const* g_idx_ptr = (int const*) g_idx;
    int const* perm_ptr = (int const*) perm;
    int4* a_tmp_ptr = (int4*) a_tmp;
    int32_t const* sorted_token_ids_ptr = (int32_t const*) sorted_token_ids;
    int32_t const* expert_ids_ptr = (int32_t const*) expert_ids;
    int32_t const* num_tokens_past_padded_ptr = (int32_t const*) num_tokens_past_padded;
    float const* topk_weights_ptr = (float const*) topk_weights;
    int* locks = (int*) workspace;

    if (has_act_order)
    {
        // Permute A columns
        auto kernel = permute_cols_kernel<8>;
        if (moe_block_size == 8)
        {
        }
        else if (moe_block_size == 16)
            kernel = permute_cols_kernel<16>;
        else if (moe_block_size == 32)
            kernel = permute_cols_kernel<32>;
        else if (moe_block_size == 48)
            kernel = permute_cols_kernel<48>;
        else if (moe_block_size == 64)
            kernel = permute_cols_kernel<64>;
        else
            MARLIN_CHECK_FMT(false, "unsupported moe_block_size %d", moe_block_size);

        // clang-format off
    kernel<<<sms, default_threads, 0, stream>>>(
        A_ptr, perm_ptr, a_tmp_ptr, sorted_token_ids_ptr, expert_ids_ptr,
        num_tokens_past_padded_ptr, prob_m, prob_k, top_k);
        // clang-format on
        A_ptr = a_tmp_ptr;
        prob_m = prob_m * top_k;
        top_k = 1;

        // If we have a full K, then we can run the non-act-order version of Marlin
        // (since the weight rows are reordered by increasing group ids, and by
        // having a full K, we have full original groups)
        if (is_k_full)
            has_act_order = false;
    }

    int max_shared_mem = 0;
    cudaDeviceGetAttribute(&max_shared_mem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    MARLIN_CHECK(max_shared_mem > 0, "Failed to get max shared memory");
    int const opt_in_shared_mem = max_shared_mem;

    int major_capability, minor_capability;
    cudaDeviceGetAttribute(&major_capability, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor_capability, cudaDevAttrComputeCapabilityMinor, dev);
    MARLIN_CHECK(major_capability * 10 + minor_capability >= 75, "marlin kernel only supports Turing or newer GPUs.");
    int stages = 4;
    if (major_capability == 7 && minor_capability == 5)
    {
        stages = 2;
        MARLIN_CHECK(a_type == trt_edgellm::marlin_dtypes::kFloat16 || a_type == trt_edgellm::marlin_dtypes::kS8,
            "Turing only supports FP16 or INT8 activation.");
    }
    if (a_type == trt_edgellm::marlin_dtypes::kFE4M3fn)
    {
        MARLIN_CHECK(major_capability * 10 + minor_capability >= 89, "FP8 only supports Ada Lovelace or newer GPUs.");
        MARLIN_CHECK(major_capability * 10 + minor_capability == 89 || major_capability * 10 + minor_capability == 120,
            "Marlin W4A8-FP8 only supports SM89 or SM120 device.");
    }

    // Set thread config
    exec_config_t exec_cfg;
    thread_config_t thread_tfg;
    if (thread_k != -1 && thread_n != -1)
    {
        thread_tfg = thread_config_t{thread_k, thread_n, thread_k * thread_n / 64};
        if (blocks_per_sm == -1)
            blocks_per_sm = 1;
        exec_cfg = exec_config_t{blocks_per_sm, thread_tfg};
        MARLIN_CHECK_FMT(prob_n % thread_n == 0, "prob_n = %d is not divisible by thread_n = %d", prob_n, thread_n);
        MARLIN_CHECK_FMT(prob_k % thread_k == 0, "prob_k = %d is not divisible by thread_k = %d", prob_k, thread_k);
    }
    else
    {
        // Auto config
        exec_cfg = determine_exec_config(a_type, b_type, c_type, s_type, prob_m, prob_n, prob_k, num_experts, top_k,
            thread_m_blocks, m_block_size_8, num_bits, group_size, has_act_order, is_k_full, has_zp, is_zp_float,
            is_a_8bit, stages, max_shared_mem, sms);
        thread_tfg = exec_cfg.tb_cfg;
    }

    int num_threads = thread_tfg.num_threads;
    thread_k = thread_tfg.thread_k;
    thread_n = thread_tfg.thread_n;
    int blocks = sms * exec_cfg.blocks_per_sm;
    if (exec_cfg.blocks_per_sm > 1)
        max_shared_mem = max_shared_mem / exec_cfg.blocks_per_sm - 1024;

    // Blocks that share an output column wait on one another, which ends only once the whole grid is scheduled, and
    // kernels of other streams can keep part of the grid off the device. With one block per output tile no column is
    // shared and every block finishes on its own. Only the dense layout has a tile count known on the host.
    if (num_experts == 1 && top_k == 1 && prob_n <= max_unsplit_n && prob_k <= max_unsplit_k)
    {
        blocks = std::min(blocks, div_ceil(prob_m, moe_block_size) * (prob_n / thread_n));
    }

    int thread_k_blocks = thread_k / 16;
    int thread_n_blocks = thread_n / 16;

    MARLIN_CHECK_FMT(is_valid_config(thread_tfg, m_block_size_8, thread_m_blocks, prob_m, prob_n, prob_k, num_bits,
                         group_size, has_act_order, is_k_full, has_zp, is_zp_float, is_a_8bit, stages, max_shared_mem),
        "Invalid thread config for MKN = [%d, %d, %d]", prob_m, prob_k, prob_n);

    auto kernel = get_marlin_kernel(a_type, b_type, c_type, s_type, thread_m_blocks, thread_n_blocks, thread_k_blocks,
        m_block_size_8, has_act_order, has_zp, group_blocks, num_threads, is_zp_float, stages);

    MARLIN_CHECK_FMT(kernel != MarlinDefault, "Unsupported shapes: MNK = [%d, %d, %d]", prob_m, prob_n, prob_k);

    // The limit is per kernel and process-wide: every launch sets the same opt-in maximum, because a limit lowered to
    // this launch's size would refuse a concurrent launch of the same kernel that asked for more.
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, opt_in_shared_mem);
    // clang-format off
  kernel<<<blocks, num_threads, max_shared_mem, stream>>>(
      A_ptr, B_ptr, C_ptr, C_tmp_ptr, bias_ptr, a_s_ptr, b_s_ptr, g_s_ptr, zp_ptr, g_idx_ptr,
      sorted_token_ids_ptr, expert_ids_ptr, num_tokens_past_padded_ptr,
      topk_weights_ptr, top_k, mul_topk_weights, num_groups, prob_m,
      prob_n, prob_k, locks, has_bias, use_atomic_add, use_fp32_reduce);
    // clang-format on
}

} // namespace MARLIN_NAMESPACE_NAME
