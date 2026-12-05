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

#include "common/pagedKvTypes.h"
#include <common/tensor.h>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace trt_edgellm
{
namespace rt
{

//! Per-layer KV head configuration for heterogeneous models.
struct KVLayerConfig
{
    int32_t numKVHeads{}; //!< Number of key-value heads for this layer
    int32_t headDim{};    //!< Head dimension for this layer
    //! Exported bounded-cache capability and window metadata. Runtime storage mode
    //! determines whether the layer uses bounded or full physical storage.
    int32_t kvCacheCapacity{};

    constexpr KVLayerConfig(int32_t numKVHeads_ = 0, int32_t headDim_ = 0, int32_t kvCacheCapacity_ = 0) noexcept
        : numKVHeads(numKVHeads_)
        , headDim(headDim_)
        , kvCacheCapacity(kvCacheCapacity_)
    {
    }
};

enum class KVCacheStorageKind : uint8_t
{
    kFull,
    kReducedSwa,
};

struct KVLayerStorageMetadata
{
    KVCacheStorageKind kind{};
    int32_t physicalPages{};
    int32_t logicalPagesPerSequence{};
    int32_t numKVHeads{};
    int32_t headDim{};
};

//! Per-layer KV cache manager that supports heterogeneous head configurations across layers.
//! Each attention layer gets its own independently-sized page pool with shape
//! [2, numPages_i, kTOKENS_PER_PAGE, numKVHeads_i, headDim_i], where the K/V split is outermost.
//! Full-capacity layers use the full page budget. SWA-capable layers use either the independent bounded budget or
//! the full budget according to Config::useBoundedSwaKVCache.
//! This replaces the monolithic LinearKVCache allocation when layers have different numKVHeads or headDim.
class KVCacheManager
{
public:
    //! \cond INTERNAL
    /*!
     * @brief Configuration for per-layer KV cache manager
     *
     * Defines the dimensions and capacity of the KV cache for each attention layer.
     */
    struct Config
    {
        int32_t numAttentionLayers{};            //!< Number of attention layers needing KV cache
        int32_t maxBatchSize{};                  //!< Maximum batch size
        int32_t maxSequenceLength{};             //!< Maximum sequence length
        std::vector<KVLayerConfig> layerConfigs; //!< Per-layer head config (size == numAttentionLayers)
        trt_edgellm::DataType kvCacheType{};     //!< Storage dtype for KV cache (kHALF or kFP8)
        //! Optional override of the pool's total page count. 0 (default) selects the minimum active pages
        //! (`maxBatchSize * ceil(maxSequenceLength / kTOKENS_PER_PAGE)`). A non-zero value must be at least
        //! that count; any extra pages are retained for cross-request reuse.
        int32_t numPages{0};
        //! Explicit total K-page budget for the independent SWA ID space. Required
        //! when any layer carries an SWA capability marker; used when bounded mode is active.
        int32_t numSwaPages{0};
        //! Runtime policy. False keeps capability markers but allocates every layer from the full page budget.
        bool useBoundedSwaKVCache{true};
        int32_t maxAppendTokens{1}; //!< Maximum physical target write span, including padded verification slots.
        int32_t publicationLag{0};  //!< Maximum physical endpoint minus the common visible publication endpoint.
    };
    //! \endcond

    //! @brief Default constructor
    KVCacheManager() noexcept = default;

    /*!
     * @brief Construct and initialize per-layer KV cache
     *
     * Allocates one device tensor per attention layer. Once allocated, memory won't be reallocated.
     * Determines whether all layers share the same numKVHeads and headDim (uniform mode).
     *
     * @param config Cache configuration with per-layer configs
     * @param stream CUDA stream for allocation
     * @throws std::runtime_error if config is invalid or data type is unsupported
     */
    KVCacheManager(Config const& config, cudaStream_t stream);

    //! @brief Destructor
    ~KVCacheManager() noexcept;

    //! @brief Deleted copy constructor to avoid large data copy
    KVCacheManager(KVCacheManager const&) = delete;

    //! @brief Deleted copy assignment to avoid large data copy
    //! @return Reference to this
    KVCacheManager& operator=(KVCacheManager const&) = delete;

    //! @brief Move constructor
    KVCacheManager(KVCacheManager&&) noexcept;

    //! @brief Move assignment operator
    //! @return Reference to this
    KVCacheManager& operator=(KVCacheManager&&) noexcept;

    //! Get the combined KV-cache page pool for the given attention layer.
    //! @param attnLayerIdx The index of the attention layer.
    //! @return A reference to the tensor with shape
    //!         [2, numPages(attnLayerIdx), kTOKENS_PER_PAGE, numKVHeads_i, headDim_i].
    rt::Tensor& getCombinedKVCache(int32_t attnLayerIdx) noexcept;
    rt::Tensor const& getCombinedKVCache(int32_t attnLayerIdx) const noexcept;

    //! Zero every layer's page pool.
    //! Discards K/V written by a simulated execution, such as a CUDA graph warmup, which resetting the
    //! committed lengths alone leaves behind.
    //! @param stream CUDA stream the clears are ordered on.
    void clear(cudaStream_t stream);

    //! Get the K-half and V-half of the given attention layer's pool as separate tensor views.
    //! @param attnLayerIdx The index of the attention layer.
    //! @return Full-mode layers: [maxBatchSize, capPadded, H, D]. Active bounded layers: [numPages_i, P, H, D].
    std::pair<rt::Tensor, rt::Tensor> getSeparateKVCache(int32_t attnLayerIdx) const noexcept;

    //! @brief Get the padded per-slot token capacity.
    //! @return capPadded = ceil(maxSequenceLength / kTOKENS_PER_PAGE) * kTOKENS_PER_PAGE.
    int32_t maxCapPadded() const noexcept;

    //! @brief Get one layer's bounded active-private reservation span, padded to pages.
    //! @note For a reduced layer this is admission metadata, not a dense view of its global pool.
    int32_t maxCapPadded(int32_t attnLayerIdx) const noexcept;

    //! @brief Get the total number of pages spanned by the pool.
    //! @return Config::numPages if non-zero, else the minimum active pages
    //!         (maxBatchSize * maxCapPadded() / kTOKENS_PER_PAGE).
    int32_t numPages() const noexcept;

    //! @brief Get one layer's actual physical page count.
    int32_t numPages(int32_t attnLayerIdx) const noexcept;

    //! @brief Whether this manager contains a physically reduced SWA pool.
    bool hasReducedKVCache() const noexcept;

    //! @brief The common active bounded SWA capacity W, or nullopt when the manager uses full storage.
    std::optional<int32_t> reducedKVCacheCapacity() const noexcept;

    //! Get the K-half page-pool base pointer for the given attention layer, i.e. the base of the
    //! combined page pool.
    //! @param attnLayerIdx The index of the attention layer.
    //! @return Device pointer to the K pool.
    void* kPoolPtr(int32_t attnLayerIdx) const noexcept;

    //! Get the V-half page-pool base pointer for the given attention layer, i.e. kPoolPtr(attnLayerIdx)
    //! offset by numPages(attnLayerIdx) * kTOKENS_PER_PAGE * numKVHeads_i * headDim_i elements.
    //! @param attnLayerIdx The index of the attention layer.
    //! @return Device pointer to the V pool.
    void* vPoolPtr(int32_t attnLayerIdx) const noexcept;

    //! Get the layer configuration for the given attention layer.
    //! @param attnLayerIdx The index of the attention layer.
    //! @return The KVLayerConfig for this layer.
    KVLayerConfig const& getLayerConfig(int32_t attnLayerIdx) const noexcept;

    //! Describe the physical pool and logical sequence geometry used by one attention layer.
    KVLayerStorageMetadata getLayerStorageMetadata(int32_t attnLayerIdx) const noexcept;

    //! @brief Get the number of attention layers
    //! @return Number of attention layers
    int32_t numLayers() const noexcept;

    //! @brief Check if all layers have the same numKVHeads and headDim
    //! @return True if all layers are uniform
    bool isUniform() const noexcept;

    //! @brief Get cache configuration
    //! @return Cache configuration
    Config const& getConfig() const noexcept;

private:
    Config mConfig{};                     //!< Cache configuration
    std::vector<rt::Tensor> mLayerCaches; //!< Per-layer KV page pools on device
    bool mIsUniform{true};                //!< True if all layers share the same numKVHeads and headDim
    int32_t mCapPadded{};                 //!< Full-engine capacity padded up to a multiple of kTOKENS_PER_PAGE
    int32_t mNumPages{};                  //!< Full-pool page count (Config::numPages, or the floor if 0)
    std::vector<int32_t> mLayerCapPadded; //!< Per-layer physical per-slot token spans
    std::vector<int32_t> mLayerNumPages;  //!< Per-layer physical page counts
    std::optional<int32_t> mReducedKVCacheCapacity; //!< Common non-full SWA window W
};

} // namespace rt
} // namespace trt_edgellm
