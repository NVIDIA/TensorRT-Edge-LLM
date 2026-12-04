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

#include "kernels/speculative/batchEvictKernels.h" // KVLayerInfo
#include "runtime/commitPolicy/recurrentCommitPolicy.h"
#include "runtime/commitPolicy/recurrentCommitPolicyFactory.h"
#include "runtime/fixedSizeStateManager.h"
#include "runtime/kvCacheManager.h"
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace trt_edgellm
{
namespace rt
{

//! Top-level cache manager for attention KV and fixed-size per-slot states.
//!
//! Routes cache access by absolute decoder-layer index to the appropriate
//! sub-manager (`KVCacheManager` for attention layers, `FixedSizeStateManager`
//! for fixed-size states). Owns the shared device KV cache lengths tensor
//! and provides unified compaction, prompt cache capture / restore, and
//! batch management APIs that span both sub-managers.
class HybridCacheManager
{
public:
    //! \cond INTERNAL
    //! A per-slot convolution state a layer carries beyond its own mixer's. Held here rather than
    //! in the recurrent store because the layer need not be recurrent. Rows are resident slots, the
    //! same index space `state_indices` carries into the engine.
    struct AuxConvStateConfig
    {
        int32_t absLayerIdx{};                                        //!< Absolute decoder-layer index it belongs to
        int32_t stateIdx{};                                           //!< Index within that layer; 0 is the mixer's own
        int32_t convDim{};                                            //!< Channel count
        int32_t convWidth{};                                          //!< Steps of history the state holds
        trt_edgellm::DataType dataType{trt_edgellm::DataType::kHALF}; //!< Element type
    };

    /*!
     * @brief Configuration for HybridCacheManager
     *
     * Combines per-layer type routing with sub-manager configurations.
     */
    struct Config
    {
        //! One entry per decoder layer, in absolute order: true where the layer attends. Dense over
        //! the raw decoder-layer count so an index into it is the true absolute layer index the
        //! engine binds by. A false entry is recurrent unless `layerIsRecurrent` marks it standalone
        //! (empty MLP/MoE); see `layerIsRecurrent`.
        std::vector<bool> layerIsAttention;
        //! Optional companion to `layerIsAttention`, same length when present: true where a
        //! non-attention layer carries recurrent state. Distinguishes recurrent layers from
        //! standalone MLP/MoE layers in a ternary stack (nemotron_h). Empty means "every
        //! non-attention layer is recurrent", which keeps binary attention/recurrent configs valid.
        std::vector<bool> layerIsRecurrent;
        KVCacheManager::Config kvConfig;                     //!< Configuration for attention KV cache sub-manager
        RecurrentCommitPolicy::Config recurrentConfig;       //!< Geometry of the recurrent axis (mixer + conv state)
        int32_t maxBatchSize{};                              //!< Maximum batch size
        std::vector<AuxConvStateConfig> auxConvStateConfigs; //!< Extra per-slot conv states; empty for most models
        bool requiresTargetTreeCommit{false};
        std::vector<int32_t> kvSharingDonors{};   //!< Attention-rank donor indices; consumers do not own writable KV.
        std::vector<StateSpec> fixedStateSpecs{}; //!< Additional fixed-size states in absolute layer order.
    };
    //! \endcond

    //! @brief Default constructor (no allocation)
    HybridCacheManager() noexcept = default;

    /*!
     * @brief Construct and initialise sub-managers and routing tables
     *
     * Builds absolute-to-local index mapping for each sub-manager, constructs
     * `KVCacheManager` and `FixedSizeStateManager`, and allocates the shared
     * device KV-cache-lengths tensor (zero-initialised).
     *
     * @param config Cache configuration with per-layer type routing
     * @param stream CUDA stream for allocation and memset
     */
    HybridCacheManager(Config const& config, cudaStream_t stream);

    //! @brief Destructor
    ~HybridCacheManager() noexcept;

    //! @brief Deleted copy constructor
    HybridCacheManager(HybridCacheManager const&) = delete;

    //! @brief Deleted copy assignment
    //! @return Reference to this
    HybridCacheManager& operator=(HybridCacheManager const&) = delete;

    //! Not movable: the commit policy holds references into this object's live-slab view vectors, so
    //! a move would leave the policy bound to the moved-from vectors. Instances live behind a
    //! `unique_ptr`, so only the pointer ever moves.
    HybridCacheManager(HybridCacheManager&&) = delete;
    HybridCacheManager& operator=(HybridCacheManager&&) = delete;

    // ------------------------------------------------------------------
    // Routing by absolute layer index
    // ------------------------------------------------------------------

    //! @brief Total number of decoder layers, dense over attention, recurrent and standalone MLP/MoE.
    //! @return Number of layers (== size of the configured routing list, the absolute index range).
    int32_t numLayers() const noexcept
    {
        return static_cast<int32_t>(mConfig.layerIsAttention.size());
    }

    //! @brief Whether a given absolute layer index attends rather than carrying recurrent state.
    //! @param absLayerIdx Absolute decoder-layer index in [0, numLayers()).
    //! @return True for an attention layer, false for a recurrent or standalone MLP/MoE layer.
    bool isAttentionLayer(int32_t absLayerIdx) const;

    //! @brief Whether a given absolute layer index carries recurrent (mixer + conv) state.
    //! @param absLayerIdx Absolute decoder-layer index in [0, numLayers()).
    //! @return True for a recurrent (Mamba2 / Gated-DeltaNet) layer, false for attention or a
    //!         standalone MLP/MoE layer that carries no per-slot recurrent state.
    bool isRecurrentLayer(int32_t absLayerIdx) const;

    //! Get the combined KV-cache page pool for a given absolute layer index (must be an attention layer).
    //! @param absLayerIdx Absolute decoder-layer index.
    //! @return Reference to the page pool [2, numPages, kTOKENS_PER_PAGE, numKVHeads, headDim].
    rt::Tensor& getCombinedKVCache(int32_t absLayerIdx);
    rt::Tensor const& getCombinedKVCache(int32_t absLayerIdx) const;

    //! Get the K-half and V-half of a given attention layer's pool as separate tensor views.
    //! @param absLayerIdx Absolute decoder-layer index.
    //! @return {kView, vView}, each shaped [maxBatch, capPadded, numKVHeads, headDim].
    std::pair<rt::Tensor, rt::Tensor> getSeparateKVCache(int32_t absLayerIdx);

    //! Describe the physical pool and logical sequence geometry used by an attention layer.
    KVLayerStorageMetadata getKVLayerStorageMetadata(int32_t absLayerIdx) const;

    //! Get the recurrent state for a given absolute layer index (must be a Mamba layer).
    //! @param absLayerIdx Absolute decoder-layer index.
    //! @return Reference to the per-layer recurrent state tensor.
    rt::Tensor& getRecurrentState(int32_t absLayerIdx);

    //! Get a conv state for a given absolute layer index.
    //! @param absLayerIdx Absolute decoder-layer index.
    //! @param stateIdx 0 for the layer's own mixer state, which requires a Mamba layer; above that,
    //!        one of the configured auxiliary states on that layer.
    //! @return Reference to the per-slot conv state tensor.
    rt::Tensor& getConvState(int32_t absLayerIdx, int32_t stateIdx = 0);

    //! @brief Number of configured auxiliary conv states, across all layers.
    //! @return Count, zero for a model that declares none.
    int32_t numAuxConvStates() const noexcept;

    //! @brief The configuration one auxiliary conv state was allocated from.
    //! @param auxIdx Index in [0, numAuxConvStates()).
    //! @return The entry, whose absLayerIdx names the layer it belongs to.
    AuxConvStateConfig const& auxConvStateConfig(int32_t auxIdx) const;

    //! @brief Storage for one auxiliary conv state, shaped [maxBatchSize, convDim, convWidth].
    //! @param auxIdx Index in [0, numAuxConvStates()).
    //! @return Reference to the owned tensor.
    rt::Tensor& getAuxConvState(int32_t auxIdx);

    //! @brief Whether the auxiliary conv states have spec-verify snapshots.
    //! @return True when allocated, which follows the Mamba intermediate states.
    bool hasIntermediateAuxConvStates() const noexcept;

    //! @brief Per-token spec-verify snapshot of one auxiliary conv state.
    //! @param auxIdx Index in [0, numAuxConvStates()).
    //! @return Reference to the owned [maxBatchSize, maxIntermediateSeqLen, convDim, convWidth] tensor.
    rt::Tensor& getIntermediateAuxConvState(int32_t auxIdx);

    //! @brief Reshape the auxiliary snapshots to a step's extents.
    //! @param activeBatchSize Sequences in the step.
    //! @param seqLen Verify tokens per sequence.
    void reshapeIntermediateAuxConvStates(int32_t activeBatchSize, int32_t seqLen);

    //! @brief Copy each sequence's last accepted snapshot into its resident slot.
    //! @param acceptLengths [activeBatchSize] INT32 accepted token count per sequence.
    //! @param stateIndices [activeBatchSize] INT32 resident slot per sequence.
    //! @param stream CUDA stream.
    //! @param acceptedStateNodeIds Tree verify: [activeBatchSize, maxAcceptLen] INT32 accepted node ids in path
    //!        order. Null for chain verify, where the snapshot is `acceptLengths[b] - 1`.
    void scatterAcceptedAuxConvStates(rt::Tensor const& acceptLengths, rt::Tensor const& stateIndices,
        cudaStream_t stream, rt::Tensor const* acceptedStateNodeIds = nullptr);

    //! @brief The per-slot states this manager carries, in canonical fixed-state order.
    //!
    //! Order is each recurrent layer's mixer and convolution states, then standalone fixed-size states,
    //! then auxiliary convolution states. Snapshots and system-prompt checkpoints use this same order.
    //! @param config The configuration a manager was or will be built from.
    //! @return One StateSpec per per-slot state; empty when the model carries none.
    static std::vector<StateSpec> fixedStateSpecs(Config const& config);

    //! @brief The live per-slot slab backing one state spec, addressed by `slot * bytesPerSlot`.
    //!
    //! Resolves a spec from `fixedStateSpecs` to the live slab the fixed-size state store owns, keyed by
    //! its {kind, absLayerIdx}.
    //! @param spec A spec whose {kind, absLayerIdx} this manager declares.
    //! @return Reference to the owned live tensor, shaped [maxBatchSize] + spec.shape.
    rt::Tensor& liveState(StateSpec const& spec);

    // ------------------------------------------------------------------
    // Sub-manager direct access
    // ------------------------------------------------------------------

    //! @brief Direct access to the KV cache sub-manager.
    //! @return Reference to the KVCacheManager.
    KVCacheManager& getKVCacheManager() noexcept;
    KVCacheManager const& getKVCacheManager() const noexcept;

    //! Generic storage for all fixed-size per-slot states.
    FixedSizeStateManager& getFixedSizeStateManager() noexcept
    {
        return mFixedStates;
    }
    FixedSizeStateManager const& getFixedSizeStateManager() const noexcept
    {
        return mFixedStates;
    }

    //! @brief Zero every live fixed-size state slot across all layers and resident slots.
    //! @param stream CUDA stream for the zeroing memsets.
    void clearFixedStates(cudaStream_t stream);

    //! @brief The commit policy for this model's recurrent-mixer kind, committing spec-verify state.
    //!
    //! Reads and reconstructs the accepted path into the live mixer/conv slabs the store owns; the
    //! kind (mamba2 replay vs gdn snapshot) fixes the commit math. An attention-only model yields a
    //! no-op policy with empty side buffers, so every commit call site dispatches unconditionally.
    //! @return Reference to the policy.
    RecurrentCommitPolicy& getRecurrentCommitPolicy() noexcept;

    //! @brief Minimal read-only view of one pre-computed KV head-dim group.
    //!
    //! Exposes just what callers (e.g. SpecDecode base verification) need to launch a
    //! batched per-layer kernel: a device-resident `KVLayerInfo` array plus
    //! the dispatch parameters. Internal bookkeeping (`hostInfos`,
    //! `deviceScratchInfos`, etc.) stays private.
    struct KVHeadDimGroupView
    {
        kernel::KVLayerInfo const* deviceLayerInfos; //!< Device pointer to layer-info array (size == numLayers)
        int32_t numLayers;                           //!< Number of KV layers in this group
        int32_t headDim;                             //!< Head dimension shared by all layers in this group
        int32_t maxKVHeads;                          //!< Maximum numKVHeads across layers in this group
    };

    //! @brief Read-only views of the pre-computed KV head-dim groups.
    //!
    //! Uniform models return a single group; hybrid Gemma4-style models
    //! return one group per distinct head dim. The underlying
    //! `KVLayerInfo` arrays are owned by this manager and remain valid
    //! for its lifetime.
    //! @return Vector of group views (one per distinct head dim).
    std::vector<KVHeadDimGroupView> getKVHeadDimGroups() const;

    //! Accepted-path copies are grouped by physical namespace as well as head geometry.
    struct TreeKVCommitGroup
    {
        KVCacheStorageKind storage{};
        int32_t headDim{};
        int32_t maxKVHeads{};
        int32_t numPages{};
        int32_t numLayers{};
        Tensor deviceLayerInfos;
        Tensor hostLayerInfos; //!< Pinned upload storage retained until the group's device work completes.
    };
    std::vector<TreeKVCommitGroup> const& getTreeKVCommitGroups() const noexcept;

    // ------------------------------------------------------------------
    // Shared state
    // ------------------------------------------------------------------

    //! @brief Get the shared device KV cache lengths tensor.
    //! @return Reference to the device tensor of shape [activeBatchSize].
    rt::Tensor& getKVCacheLengths() noexcept;

    //! Reset state for new sequences. Validates batch size, copies reuse lengths
    //! from host to device, and updates the "all empty" flag.
    //! @param reuseKVCacheLengths Host INT32 tensor with reuse lengths, shape [batchSize].
    //! @param stream CUDA stream.
    void resetForNewSequences(rt::Tensor const& reuseKVCacheLengths, cudaStream_t stream);

    //! Commit sequence lengths after prefill (element-wise increment from a GPU tensor).
    //! @param newContextLengths GPU INT32 tensor of context lengths, shape [activeBatchSize].
    //! @param stream CUDA stream.
    void commitSequenceLength(rt::Tensor const& newContextLengths, cudaStream_t stream);

    //! Commit sequence lengths after decode (scalar increment for all active sequences).
    //! @param increment Scalar increment (typically 1).
    //! @param stream CUDA stream.
    void commitSequenceLength(int32_t increment, cudaStream_t stream);

    // ------------------------------------------------------------------
    // Batch management
    // ------------------------------------------------------------------

    //! @brief Get the number of active sequences.
    //! @return Active batch size.
    int32_t getActiveBatchSize() const noexcept;

    //! @brief Set active batch size (used after batch eviction).
    //! @param newActiveBatchSize New active batch size.
    //! @throws std::runtime_error if out of range [0, maxBatchSize].
    void setActiveBatchSize(int32_t newActiveBatchSize);

    //! Restore a previously validated batch-size view from an exception guard.
    void restoreActiveBatchSize(int32_t activeBatchSize) noexcept;

    //! Exchange the KV lengths of two execution rows. Self-inverse; the device counterpart of
    //! DecodingInferenceContext::swapExecutionRows, which a batch-one projection pairs it with so the
    //! projected row runs as row zero while every other row's length is kept where it belongs.
    //! @throws std::runtime_error if either row is outside the active batch or the swap cannot be enqueued.
    void swapExecutionRows(int32_t rowA, int32_t rowB, cudaStream_t stream);

    //! Append one sequence to the active batch, as the last execution row, with the KV length it
    //! already holds (@p committedLength: a reused prefix, or zero). The runtime session reserves
    //! the row with the sequence's other reservations so the batch here follows the context's from
    //! the seat on, prefilled or not. Strong exception guarantee: a throw leaves the batch as it was.
    //! @throws std::runtime_error when the batch is full or the device update cannot be enqueued.
    void appendSequence(int32_t committedLength, cudaStream_t stream);

    //! Materialize the logical lengths for the next contiguous execution batch.
    //!
    //! The source is indexed by execution row. This updates only the transient length input read
    //! by the engines; KV pages and recurrent state remain indexed by their resident slots.
    void materializeExecutionLengths(rt::Tensor const& executionLengths, cudaStream_t stream);

    //! @brief Check if KV cache for all sequences is empty.
    //! @return True if no prefill has been committed yet.
    bool getKVCacheAllEmpty() const noexcept;

    // ------------------------------------------------------------------
    // Compaction
    // ------------------------------------------------------------------

    //! Compact execution-row-aligned KV lengths without moving resident slot state.
    void compactKVCacheLengths(rt::Tensor const& batchMapping, int32_t oldBatch, int32_t newBatch, cudaStream_t stream);

    //! Clear one retired resident row's recurrent/convolution state without moving survivors.
    void clearResidentSlot(int32_t slot, cudaStream_t stream);

    // ------------------------------------------------------------------
    // System prompt cache
    // ------------------------------------------------------------------

    //! Capture KV cache for a single batch slot across all attention layers.
    //! @param batchIdx Batch slot to capture.
    //! @param sequenceLength Number of tokens to capture from the cache.
    //! @param stream CUDA stream.
    //! @return Vector of captured tensors (one per attention layer).
    std::vector<rt::Tensor> captureKVCache(int32_t batchIdx, int32_t sequenceLength, cudaStream_t stream);

    //! Restore KV cache for a single batch slot across all attention layers.
    //! @param saved Previously captured KV cache tensors.
    //! @param batchIdx Target batch slot.
    //! @param stream CUDA stream.
    void restoreKVCache(std::vector<rt::Tensor> const& saved, int32_t batchIdx, cudaStream_t stream);

    //! Capture every per-slot recurrent, convolution and auxiliary state for a single resident slot.
    //! @param slot Resident state-pool row to capture, as in `state_indices`.
    //! @param stream CUDA stream.
    //! @return One `[1] + shape` tensor per state, ordered as fixedStateSpecs declares; empty
    //!         when the model carries no per-slot state.
    std::vector<rt::Tensor> captureResidentStates(int32_t slot, cudaStream_t stream);

    //! Restore per-slot states into a single resident slot, zeroing any the capture lacks so a
    //! checkpoint taken before a state existed resumes that state from zero.
    //! @param saved Tensors from captureResidentStates, or empty to start the slot from zero.
    //! @param slot Target resident state-pool row.
    //! @param stream CUDA stream.
    void restoreResidentStates(std::vector<rt::Tensor> const& saved, int32_t slot, cudaStream_t stream);

    //! @brief The configuration this manager was built with.
    //! @return Reference to the stored configuration.
    Config const& getConfig() const noexcept;

private:
    //! Pre-computed group of KV layers sharing the same headDim for batched kernel launches.
    struct HeadDimGroup
    {
        int32_t headDim;                            //!< Head dimension shared by all layers in this group
        int32_t maxKVHeads;                         //!< Maximum numKVHeads across layers in this group
        int32_t numLayers;                          //!< Number of layers in this group
        std::vector<int32_t> localKVIndices;        //!< Local KV-layer indices belonging to this group
        rt::Tensor deviceLayerInfos;                //!< Device buffer of KVLayerInfo for this group
        rt::Tensor deviceScratchInfos;              //!< Pre-allocated device scratch buffer for save/restore uploads
        std::vector<kernel::KVLayerInfo> hostInfos; //!< Host copy for building save/restore info arrays
    };

    Config mConfig{};        //!< Full configuration
    KVCacheManager mKVCache; //!< Sub-manager for attention KV caches
    //! Owns every live per-slot slab (mixer, convolution, n-gram auxiliary).
    //! Declared before the view vectors and policy so it outlives the non-owning views into its slabs.
    FixedSizeStateManager mFixedStates;
    //! Non-owning per-recurrent-layer views of the store's mixer and conv slabs, in local recurrent
    //! order. The commit policy holds references to these, so they must outlive it.
    std::vector<rt::Tensor> mLiveRecurrentViews;
    std::vector<rt::Tensor> mLiveConvViews;
    //! Per-kind spec-verify commit policy over the live slab views; a no-op policy for an
    //! attention-only model with no recurrent layers.
    std::unique_ptr<RecurrentCommitPolicy> mRecurrentCommitPolicy;
    std::vector<int32_t> mAbsToKVIndex;       //!< Absolute layer -> local KV index (-1 if not attention)
    rt::Tensor mDeviceKVCacheLengths{};       //!< Shared KV cache lengths on device [activeBatchSize]
    int32_t mActiveBatchSize{};               //!< Number of active sequences
    bool mKVCacheAllEmpty{true};              //!< True until the first commitSequenceLength call
    std::vector<HeadDimGroup> mHeadDimGroups; //!< Pre-computed per-headDim groups for batched kernels
    std::vector<TreeKVCommitGroup> mTreeKVCommitGroups;

    //! Spec-verify snapshots of the live auxiliary conv slabs; empty outside speculative decoding.
    std::vector<rt::Tensor> mIntermediateAuxConvStates;
    //! Device MtpLayerInfo array for the snapshot scatter.
    rt::Tensor mDeviceAuxMtpLayerInfos{};
};

} // namespace rt
} // namespace trt_edgellm
