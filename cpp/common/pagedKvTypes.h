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

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace trt_edgellm::rt
{

//! Host identity of one K/V page pair within a single physical KV pool.
using PageId = int32_t;

//! Page size P for the paged-KV layout (tokens per page).
constexpr int32_t kTOKENS_PER_PAGE{128};

//! Sentinel value for an unallocated page-table entry.
constexpr int32_t kUNUSED_PAGE_ENTRY{-1};

//! Largest K-page count for which both the derived V ids and the CuTe FMHA combined
//! K/V page count (`2 * numPages`) fit a positive int32.
constexpr int64_t kMAX_KV_POOL_PAGES{std::numeric_limits<int32_t>::max() / 2};

//! Largest token capacity whose page-aligned padded value still fits int32.
constexpr int32_t kMAX_KV_CACHE_CAPACITY = (std::numeric_limits<int32_t>::max() / kTOKENS_PER_PAGE) * kTOKENS_PER_PAGE;

//! Bounded SWA reservation constants. A complete page before the latest publishable endpoint supports exact-input
//! replay. Chunk transitions may temporarily hold both the old and new retained images until execution completes.
constexpr int32_t kSWA_REPLAY_HALO_PAGES{1};
constexpr int32_t kSWA_REPLACEMENT_PAGES{1};

//! Number of pages a single slot's padded token capacity spans.
inline int32_t pagesPerSlot(int32_t maxCapPadded)
{
    return maxCapPadded / kTOKENS_PER_PAGE;
}

//! Maximum number of pages one sequence's KV capacity spans (the page table's last dim).
inline int32_t computeMaxPagesPerSeq(int32_t maxKVCacheCapacity)
{
    return static_cast<int32_t>((static_cast<int64_t>(maxKVCacheCapacity) + kTOKENS_PER_PAGE - 1) / kTOKENS_PER_PAGE);
}

//! Resolve a per-layer marker. Missing/zero means the engine's full capacity.
inline int32_t resolveKvCacheCapacity(int32_t kvCacheCapacity, int32_t maxKVCacheCapacity)
{
    if (maxKVCacheCapacity <= 0)
    {
        throw std::invalid_argument("max KV cache capacity must be positive");
    }
    if (kvCacheCapacity < 0 || kvCacheCapacity > maxKVCacheCapacity)
    {
        throw std::invalid_argument("per-layer KV cache capacity must be in [0, max KV cache capacity]");
    }
    return kvCacheCapacity == 0 ? maxKVCacheCapacity : kvCacheCapacity;
}

//! Whether a per-layer marker advertises bounded SWA storage capability.
inline bool isReducedKvCacheCapacity(int32_t kvCacheCapacity, int32_t maxKVCacheCapacity)
{
    return resolveKvCacheCapacity(kvCacheCapacity, maxKVCacheCapacity) < maxKVCacheCapacity;
}

//! Maximum pages in one live retained image: the W-sized history, one complete replay page, and the current partial
//! page beyond the latest publishable full-page endpoint.
inline int64_t computeSwaMaxRetainedPages(int64_t slidingWindowCapacity, int64_t tokensPerPage,
    int64_t publicationLag = 0, int64_t replayPages = kSWA_REPLAY_HALO_PAGES)
{
    if (slidingWindowCapacity <= 0 || slidingWindowCapacity > kMAX_KV_CACHE_CAPACITY || tokensPerPage <= 0
        || tokensPerPage > std::numeric_limits<int32_t>::max() || publicationLag < 0
        || publicationLag > kMAX_KV_CACHE_CAPACITY || replayPages < 1
        || replayPages > std::numeric_limits<int32_t>::max())
    {
        throw std::invalid_argument("SWA window capacity and page size must be positive");
    }
    return (slidingWindowCapacity + tokensPerPage - 1) / tokensPerPage + replayPages + 1
        + (publicationLag + tokensPerPage - 1) / tokensPerPage;
}

//! Active private reservation for one admitted SWA slot. Two bounded retained images permit chunk transitions while
//! stale pages remain live until execution completes, and replacement pages keep decode advancement writable.
inline int64_t computeSwaPrivatePagesPerSlot(int64_t slidingWindowCapacity, int64_t tokensPerPage,
    int64_t replacementPageCount, int64_t publicationLag = 0, int64_t replayPages = kSWA_REPLAY_HALO_PAGES)
{
    if (replacementPageCount <= 0 || replacementPageCount > std::numeric_limits<int32_t>::max())
    {
        throw std::invalid_argument("SWA replacement page count must be positive");
    }
    int64_t const retainedPages
        = computeSwaMaxRetainedPages(slidingWindowCapacity, tokensPerPage, publicationLag, replayPages);
    int64_t const privatePages = 2 * retainedPages + replacementPageCount;
    if (privatePages > std::numeric_limits<int32_t>::max() / tokensPerPage)
    {
        throw std::invalid_argument("SWA private reservation exceeds int32 token addressability");
    }
    return privatePages;
}

//! Minimum total SWA budget needed for all active slots using the engine page geometry.
inline int64_t computeMinimumSwaPoolPages(
    int64_t maxBatchSize, int64_t slidingWindowCapacity, int64_t maxAppendTokens = 1, int64_t publicationLag = 0)
{
    if (maxBatchSize <= 0 || maxBatchSize > std::numeric_limits<int32_t>::max() || maxAppendTokens <= 0
        || maxAppendTokens > kMAX_KV_CACHE_CAPACITY)
    {
        throw std::invalid_argument("SWA batch size and append span must be positive int32 values");
    }
    int64_t const proposalPages = (maxAppendTokens + kTOKENS_PER_PAGE - 1) / kTOKENS_PER_PAGE;
    int64_t const privatePages
        = computeSwaPrivatePagesPerSlot(slidingWindowCapacity, kTOKENS_PER_PAGE, proposalPages, publicationLag);
    if (maxBatchSize > kMAX_KV_POOL_PAGES / privatePages)
    {
        throw std::invalid_argument("SWA pool exceeds int32 page addressability");
    }
    return maxBatchSize * privatePages;
}

//! Computes the paged-KV pool's minimum active pages:
//! `maxBatchSize * ceil(maxKVCacheCapacity / kTOKENS_PER_PAGE)`.
//! Identity-mapped active slots occupy these first pages. A build may serialize extra retained pages for
//! cross-request reuse, but its engine profile, runtime registry, allocation, and page table must all use that same
//! count. Callers validate positive inputs and validate against `kMAX_KV_POOL_PAGES` before narrowing to int32.
inline int64_t computeMinimumKvPoolPages(int64_t maxBatchSize, int64_t maxKVCacheCapacity)
{
    int64_t const pagesPerSequence
        = (maxKVCacheCapacity + static_cast<int64_t>(kTOKENS_PER_PAGE) - 1) / kTOKENS_PER_PAGE;
    return maxBatchSize * pagesPerSequence;
}

} // namespace trt_edgellm::rt
