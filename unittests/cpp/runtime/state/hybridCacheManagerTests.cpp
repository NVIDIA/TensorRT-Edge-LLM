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

#include "common/cudaUtils.h"
#include "runtime/hybridCacheManager.h"
#include "testUtils.h"
#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <type_traits>

using namespace trt_edgellm;

namespace
{

template <typename T, typename = void>
struct HasResidentMovementApi : std::false_type
{
};

template <typename T>
struct HasResidentMovementApi<T, std::void_t<decltype(&T::compactBatch)>> : std::true_type
{
};

template <typename T, typename = void>
struct HasResidentSlotMovementApi : std::false_type
{
};

template <typename T>
struct HasResidentSlotMovementApi<T, std::void_t<decltype(&T::compactBatchSlotState)>> : std::true_type
{
};

static_assert(!HasResidentMovementApi<rt::HybridCacheManager>::value,
    "resident state must not expose execution-row physical compaction");
static_assert(!HasResidentSlotMovementApi<rt::HybridCacheManager>::value,
    "resident state must not expose execution-row slot compaction");

// Fill every element of one batch slot with a given half value.
void fillSlotHalf(rt::Tensor& tensor, int32_t batchIdx, float value, cudaStream_t stream)
{
    auto const& shape = tensor.getShape();
    int64_t batchStride = 1;
    for (int32_t d = 1; d < shape.getNumDims(); ++d)
    {
        batchStride *= shape[d];
    }
    std::vector<half> host(static_cast<size_t>(batchStride), __float2half(value));
    int64_t const elemOffset = static_cast<int64_t>(batchIdx) * batchStride;
    CUDA_CHECK(cudaMemcpyAsync(static_cast<half*>(tensor.rawPointer()) + elemOffset, host.data(),
        static_cast<size_t>(batchStride) * sizeof(half), cudaMemcpyHostToDevice, stream));
    // Complete the upload before releasing the temporary host buffer.
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

// Read one batch slot back into a host vector of half.
std::vector<half> readSlotHalf(rt::Tensor const& tensor, int32_t batchIdx)
{
    auto const& shape = tensor.getShape();
    int64_t batchStride = 1;
    for (int32_t d = 1; d < shape.getNumDims(); ++d)
    {
        batchStride *= shape[d];
    }
    std::vector<half> host(static_cast<size_t>(batchStride));
    int64_t const elemOffset = static_cast<int64_t>(batchIdx) * batchStride;
    CUDA_CHECK(cudaMemcpy(host.data(), static_cast<half const*>(tensor.rawPointer()) + elemOffset,
        static_cast<size_t>(batchStride) * sizeof(half), cudaMemcpyDeviceToHost));
    return host;
}

// Assert every element in the slot equals `expected` (half tolerance).
void expectSlotEqHalf(rt::Tensor const& tensor, int32_t batchIdx, float expected, std::string const& what)
{
    auto const host = readSlotHalf(tensor, batchIdx);
    for (size_t i = 0; i < host.size(); ++i)
    {
        ASSERT_TRUE(isclose(host[i], __float2half(expected), 1e-2f, 1e-2f))
            << what << ": slot=" << batchIdx << " elem=" << i << " got=" << __half2float(host[i])
            << " expected=" << expected;
    }
}

// --- NHD-aware slot helpers --------------------------------------------------
//
// A batch slot spans row `b` of the K half and row `b` of the V half, which live one full
// half-pool apart.
// getSeparateKVCache returns the K-half and V-half as [maxBatch, capPadded, H, D] views whose
// dim 0 IS batch, so the plain fill/read/expect helpers above work directly on each view.

// Fill row `b` (both K and V halves) of an attention layer with `value`.
void fillSlotNhd(rt::HybridCacheManager& mgr, int32_t absLayer, int32_t b, float value, cudaStream_t stream)
{
    auto [k, v] = mgr.getSeparateKVCache(absLayer);
    fillSlotHalf(k, b, value, stream);
    fillSlotHalf(v, b, value, stream);
}

// Fill tokens [startTok, endTok) of row `b` within a K-or-V half view [maxBatch, capPadded, H, D],
// leaving the rest of the row untouched.
void fillSlotTokenRangeHalf(rt::Tensor& tensor, int32_t batchIdx, int32_t startTok, int32_t endTok, float value)
{
    auto const& shape = tensor.getShape();
    int64_t const tokenStride = shape[2] * shape[3]; // H * D
    int64_t const capPadded = shape[1];
    int64_t const numTok = endTok - startTok;
    std::vector<half> host(static_cast<size_t>(numTok * tokenStride), __float2half(value));
    int64_t const elemOffset
        = static_cast<int64_t>(batchIdx) * capPadded * tokenStride + static_cast<int64_t>(startTok) * tokenStride;
    CUDA_CHECK(cudaMemcpy(static_cast<half*>(tensor.rawPointer()) + elemOffset, host.data(), host.size() * sizeof(half),
        cudaMemcpyHostToDevice));
}

// Assert tokens [startTok, endTok) of row `b` within a K-or-V half view all equal `expected`.
void expectSlotTokenRangeEqHalf(rt::Tensor const& tensor, int32_t batchIdx, int32_t startTok, int32_t endTok,
    float expected, std::string const& what)
{
    auto const& shape = tensor.getShape();
    int64_t const tokenStride = shape[2] * shape[3]; // H * D
    int64_t const capPadded = shape[1];
    int64_t const numTok = endTok - startTok;
    std::vector<half> host(static_cast<size_t>(numTok * tokenStride));
    int64_t const elemOffset
        = static_cast<int64_t>(batchIdx) * capPadded * tokenStride + static_cast<int64_t>(startTok) * tokenStride;
    CUDA_CHECK(cudaMemcpy(host.data(), static_cast<half const*>(tensor.rawPointer()) + elemOffset,
        host.size() * sizeof(half), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < host.size(); ++i)
    {
        ASSERT_TRUE(isclose(host[i], __float2half(expected), 1e-2f, 1e-2f))
            << what << ": slot=" << batchIdx << " tok=" << (startTok + i / tokenStride)
            << " got=" << __half2float(host[i]) << " expected=" << expected;
    }
}

// Fill tokens [startTok, endTok) of row `b` (both K and V halves) of an attention layer.
void fillSlotTokenRangeNhd(
    rt::HybridCacheManager& mgr, int32_t absLayer, int32_t b, int32_t startTok, int32_t endTok, float value)
{
    auto [k, v] = mgr.getSeparateKVCache(absLayer);
    fillSlotTokenRangeHalf(k, b, startTok, endTok, value);
    fillSlotTokenRangeHalf(v, b, startTok, endTok, value);
}

// Assert tokens [startTok, endTok) of row `b` (both K and V halves) of an attention layer equal `value`.
void expectSlotTokenRangeEqNhd(rt::HybridCacheManager& mgr, int32_t absLayer, int32_t b, int32_t startTok,
    int32_t endTok, float value, std::string const& what)
{
    auto [k, v] = mgr.getSeparateKVCache(absLayer);
    expectSlotTokenRangeEqHalf(k, b, startTok, endTok, value, what + " [K]");
    expectSlotTokenRangeEqHalf(v, b, startTok, endTok, value, what + " [V]");
}

// Upload an int32 batch mapping to a GPU tensor of shape [oldActiveBatch].
rt::Tensor uploadMapping(std::vector<int32_t> const& mapping)
{
    rt::Tensor t({static_cast<int32_t>(mapping.size())}, rt::DeviceType::kGPU, DataType::kINT32, "batchMapping");
    CUDA_CHECK(cudaMemcpy(t.rawPointer(), mapping.data(), mapping.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    return t;
}

// Build a uniform KV config for all-attention models.
rt::KVCacheManager::Config makeUniformKVConfig(
    int32_t numLayers, int32_t maxBatch, int32_t maxSeq, int32_t numKVHeads, int32_t headDim)
{
    std::vector<rt::KVLayerConfig> layers(numLayers, rt::KVLayerConfig{numKVHeads, headDim});
    return rt::KVCacheManager::Config{numLayers, maxBatch, maxSeq, layers, DataType::kHALF};
}

rt::RecurrentCommitPolicy::Config makeMambaConfig(int32_t numLayers, int32_t maxBatch)
{
    rt::RecurrentCommitPolicy::Config cfg{};
    cfg.numRecurrentLayers = numLayers;
    cfg.maxBatchSize = maxBatch;
    cfg.recurrentStateNumHeads = 4;
    cfg.recurrentStateHeadDim = 16;
    cfg.recurrentStateSize = 8;
    cfg.convDim = 32;
    cfg.convKernel = 3;
    cfg.recurrentStateType = DataType::kHALF;
    cfg.convStateType = DataType::kHALF;
    return cfg;
}

// The per-slot states the recurrent store holds for a `makeMambaConfig`-shaped stack: one mixer
// state and one convolution state per layer, in the (mixer, conv) pool order the store addresses
// them by. Geometry mirrors makeMambaConfig so the store slabs match what the coordinator builds.
std::vector<rt::StateSpec> makeRecurrentSpecs(int32_t numLayers)
{
    std::vector<rt::StateSpec> specs;
    for (int32_t layer = 0; layer < numLayers; ++layer)
    {
        specs.push_back(rt::StateSpec{rt::StateKind::kGdn, layer, rt::Coords{4, 16, 8}, DataType::kHALF});
        specs.push_back(rt::StateSpec{rt::StateKind::kConv, layer, rt::Coords{32, 3}, DataType::kHALF});
    }
    return specs;
}

} // namespace

// --- Routing ----------------------------------------------------------------

TEST(HybridCacheManagerTests, RoutingUniformKV)
{
    cudaStream_t stream{nullptr};

    int32_t const numLayers = 4;
    int32_t const maxBatch = 2;
    rt::HybridCacheManager::Config cfg{};
    cfg.layerIsAttention.assign(numLayers, true);
    cfg.kvConfig = makeUniformKVConfig(numLayers, maxBatch, 128, 4, 64);
    cfg.recurrentConfig = makeMambaConfig(0, maxBatch);
    cfg.maxBatchSize = maxBatch;

    rt::HybridCacheManager mgr(cfg, stream);

    // Paged-pool layout [2, numPages, kTOKENS_PER_PAGE, H, D] with the K/V split outermost.
    for (int32_t i = 0; i < numLayers; ++i)
    {
        auto& t = mgr.getCombinedKVCache(i);
        EXPECT_EQ(t.getShape()[0], 2); // K/V split outermost
        EXPECT_EQ(t.getShape()[1], mgr.getKVCacheManager().numPages());
        EXPECT_EQ(t.getShape()[2], rt::kTOKENS_PER_PAGE);
        EXPECT_EQ(t.getShape()[3], 4);  // numKVHeads
        EXPECT_EQ(t.getShape()[4], 64); // headDim
    }
    EXPECT_THROW((void) mgr.getCombinedKVCache(-1), std::runtime_error);
    EXPECT_THROW((void) mgr.getCombinedKVCache(numLayers), std::runtime_error);
    // No Mamba layers exist — any absLayerIdx is not a Mamba layer.
    EXPECT_THROW((void) mgr.getRecurrentState(0), std::runtime_error);
}

TEST(HybridCacheManagerTests, RoutingHybridKVAndMamba)
{
    cudaStream_t stream{nullptr};

    // Layer pattern: [Attn, Mamba, Attn, Mamba] — 2 attention, 2 Mamba.
    int32_t const totalLayers = 4;
    int32_t const numAttn = 2;
    int32_t const numMamba = 2;
    int32_t const maxBatch = 2;

    rt::HybridCacheManager::Config cfg{};
    cfg.layerIsAttention = {true, false, true, false};
    cfg.kvConfig = makeUniformKVConfig(numAttn, maxBatch, 64, 2, 32);
    cfg.recurrentConfig = makeMambaConfig(numMamba, maxBatch);
    cfg.maxBatchSize = maxBatch;

    rt::HybridCacheManager mgr(cfg, stream);

    // Attention-only access on attention layers.
    EXPECT_NO_THROW((void) mgr.getCombinedKVCache(0));
    EXPECT_NO_THROW((void) mgr.getCombinedKVCache(2));
    EXPECT_THROW((void) mgr.getCombinedKVCache(1), std::runtime_error); // layer 1 is Mamba
    EXPECT_THROW((void) mgr.getCombinedKVCache(3), std::runtime_error); // layer 3 is Mamba

    // Mamba-only access on Mamba layers.
    EXPECT_NO_THROW((void) mgr.getRecurrentState(1));
    EXPECT_NO_THROW((void) mgr.getConvState(3));
    EXPECT_THROW((void) mgr.getRecurrentState(0), std::runtime_error); // layer 0 is Attn
    EXPECT_THROW((void) mgr.getConvState(2), std::runtime_error);      // layer 2 is Attn

    // Out-of-range.
    EXPECT_THROW((void) mgr.getCombinedKVCache(totalLayers), std::runtime_error);
    EXPECT_THROW((void) mgr.getRecurrentState(totalLayers), std::runtime_error);
}

// Ternary stacks (nemotron_h) interleave standalone MLP/MoE layers that carry no cache among the
// attention and recurrent layers. Routing must key recurrent state by the TRUE absolute layer index,
// not the compact attention+recurrent position, or a recurrent layer sitting past an empty layer is
// looked up at the wrong index and reported "not a Mamba layer".
TEST(HybridCacheManagerTests, RoutingTernaryWithStandaloneLayersByAbsoluteIndex)
{
    cudaStream_t stream{nullptr};

    // Given a stack [Attn, MLP, MLP, Mamba]: one attention layer at absolute 0, two standalone
    // MLP/MoE layers at 1 and 2 carrying no cache, one recurrent layer at absolute 3. The recurrent
    // layer's compact position (dropping empties) is 1, but its absolute index is 3.
    int32_t const totalLayers = 4;
    int32_t const numAttn = 1;
    int32_t const numMamba = 1;
    int32_t const maxBatch = 2;

    rt::HybridCacheManager::Config cfg{};
    cfg.layerIsAttention = {true, false, false, false};
    cfg.layerIsRecurrent = {false, false, false, true};
    cfg.kvConfig = makeUniformKVConfig(numAttn, maxBatch, 64, 2, 32);
    cfg.recurrentConfig = makeMambaConfig(numMamba, maxBatch);
    cfg.maxBatchSize = maxBatch;

    // When the manager is constructed and routed by absolute layer index.
    rt::HybridCacheManager mgr(cfg, stream);

    // Then the stack is dense over every decoder layer, not just the cache-bearing ones.
    EXPECT_EQ(mgr.numLayers(), totalLayers);

    // Then each absolute index classifies into exactly one of the three kinds.
    EXPECT_TRUE(mgr.isAttentionLayer(0));
    EXPECT_FALSE(mgr.isRecurrentLayer(0));
    EXPECT_FALSE(mgr.isAttentionLayer(1));
    EXPECT_FALSE(mgr.isRecurrentLayer(1));
    EXPECT_FALSE(mgr.isAttentionLayer(2));
    EXPECT_FALSE(mgr.isRecurrentLayer(2));
    EXPECT_FALSE(mgr.isAttentionLayer(3));
    EXPECT_TRUE(mgr.isRecurrentLayer(3));

    // Then the recurrent state resolves at its absolute index 3, not its compact position 1.
    EXPECT_NO_THROW((void) mgr.getRecurrentState(3));
    EXPECT_NO_THROW((void) mgr.getConvState(3));
    EXPECT_THROW((void) mgr.getRecurrentState(1), std::runtime_error); // absolute 1 is a standalone MLP
    EXPECT_THROW((void) mgr.getConvState(2), std::runtime_error);      // absolute 2 is a standalone MLP

    // Then attention KV resolves only at absolute 0; every other absolute index is not attention.
    EXPECT_NO_THROW((void) mgr.getCombinedKVCache(0));
    EXPECT_THROW((void) mgr.getCombinedKVCache(1), std::runtime_error);
    EXPECT_THROW((void) mgr.getCombinedKVCache(3), std::runtime_error); // absolute 3 is recurrent

    // Then a standalone layer carries no recurrent state either, even though it is non-attention.
    EXPECT_THROW((void) mgr.getRecurrentState(0), std::runtime_error); // absolute 0 is attention
}

// An empty layerIsRecurrent keeps a binary attention/recurrent stack valid: every non-attention
// layer is treated as recurrent, matching the pre-ternary configuration shape.
TEST(HybridCacheManagerTests, RoutingBinaryRecurrentDefaultsWhenRecurrentMaskOmitted)
{
    cudaStream_t stream{nullptr};

    int32_t const maxBatch = 2;
    rt::HybridCacheManager::Config cfg{};
    cfg.layerIsAttention = {true, false, true, false};
    // Given no layerIsRecurrent companion.
    cfg.kvConfig = makeUniformKVConfig(2, maxBatch, 64, 2, 32);
    cfg.recurrentConfig = makeMambaConfig(2, maxBatch);
    cfg.maxBatchSize = maxBatch;

    rt::HybridCacheManager mgr(cfg, stream);

    // Then both non-attention layers are recurrent.
    EXPECT_TRUE(mgr.isRecurrentLayer(1));
    EXPECT_TRUE(mgr.isRecurrentLayer(3));
    EXPECT_NO_THROW((void) mgr.getRecurrentState(1));
    EXPECT_NO_THROW((void) mgr.getRecurrentState(3));
}

// A layerIsRecurrent whose length disagrees with layerIsAttention is a construction-time error.
TEST(HybridCacheManagerTests, ConstructionValidatesRecurrentMaskLength)
{
    cudaStream_t stream{nullptr};

    rt::HybridCacheManager::Config cfg{};
    cfg.layerIsAttention = {true, false, false, false};
    cfg.layerIsRecurrent = {false, false, true}; // one short
    cfg.kvConfig = makeUniformKVConfig(1, 2, 64, 2, 32);
    cfg.recurrentConfig = makeMambaConfig(1, 2);
    cfg.maxBatchSize = 2;

    EXPECT_THROW(rt::HybridCacheManager(cfg, stream), std::runtime_error);
}

// Construction rejects layerType/sub-manager count mismatches.
TEST(HybridCacheManagerTests, ConstructionValidatesLayerCounts)
{
    cudaStream_t stream{nullptr};

    rt::HybridCacheManager::Config cfg{};
    cfg.layerIsAttention = {true, true};
    // Mismatch: kvConfig declares 1 attention layer but layerIsAttention has 2.
    cfg.kvConfig = makeUniformKVConfig(1, 2, 64, 2, 32);
    cfg.recurrentConfig = makeMambaConfig(0, 2);
    cfg.maxBatchSize = 2;

    EXPECT_THROW(rt::HybridCacheManager(cfg, stream), std::runtime_error);
}

// --- Batch + length management ---------------------------------------------

TEST(HybridCacheManagerTests, ResetAndCommitTracksActiveBatchAndEmptyFlag)
{
    cudaStream_t stream{nullptr};

    int32_t const maxBatch = 4;
    rt::HybridCacheManager::Config cfg{};
    cfg.layerIsAttention.assign(1, true);
    cfg.kvConfig = makeUniformKVConfig(1, maxBatch, 16, 1, 8);
    cfg.recurrentConfig = makeMambaConfig(0, maxBatch);
    cfg.maxBatchSize = maxBatch;

    rt::HybridCacheManager mgr(cfg, stream);
    EXPECT_TRUE(mgr.getKVCacheAllEmpty());

    // All-zero reuse lengths keep the empty flag true.
    std::vector<int32_t> reuseZero(3, 0);
    rt::Tensor reuseZeroT({3}, rt::DeviceType::kCPU, DataType::kINT32);
    std::memcpy(reuseZeroT.rawPointer(), reuseZero.data(), reuseZero.size() * sizeof(int32_t));
    mgr.resetForNewSequences(reuseZeroT, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    EXPECT_EQ(mgr.getActiveBatchSize(), 3);
    EXPECT_TRUE(mgr.getKVCacheAllEmpty());
    EXPECT_EQ(mgr.getKVCacheLengths().getShape()[0], 3);

    // Non-zero reuse clears the empty flag.
    std::vector<int32_t> reuseNonZero{0, 5, 0};
    rt::Tensor reuseNonZeroT({3}, rt::DeviceType::kCPU, DataType::kINT32);
    std::memcpy(reuseNonZeroT.rawPointer(), reuseNonZero.data(), reuseNonZero.size() * sizeof(int32_t));
    mgr.resetForNewSequences(reuseNonZeroT, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    EXPECT_FALSE(mgr.getKVCacheAllEmpty());

    // setActiveBatchSize rejects out-of-range values.
    EXPECT_THROW(mgr.setActiveBatchSize(-1), std::runtime_error);
    EXPECT_THROW(mgr.setActiveBatchSize(maxBatch + 1), std::runtime_error);
    EXPECT_NO_THROW(mgr.setActiveBatchSize(2));
    EXPECT_EQ(mgr.getActiveBatchSize(), 2);
    EXPECT_EQ(mgr.getKVCacheLengths().getShape()[0], 2);

    // Scalar commit increments per-slot lengths.
    mgr.commitSequenceLength(7, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto lengths = copyDeviceToHost<int32_t>(mgr.getKVCacheLengths());
    ASSERT_EQ(lengths.size(), 2u);
    // reuseNonZero truncated to activeBatch=2 -> {0, 5}, +7 each.
    EXPECT_EQ(lengths[0], 7);
    EXPECT_EQ(lengths[1], 12);
}

// Given a manager whose batch holds some sequences
// When sequences are appended one at a time with the KV length they already hold, up to the batch limit
// Then each lands as the last execution row with that length, the rows before it are untouched, the
//      empty flag follows the lengths, and an append past the limit throws and changes nothing
TEST(HybridCacheManagerTests, AppendGrowsBatchByLastRow)
{
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreate(&stream));
    constexpr int32_t maxBatch = 3;
    rt::HybridCacheManager::Config cfg;
    cfg.layerIsAttention = {true};
    cfg.kvConfig = makeUniformKVConfig(1, maxBatch, 16, 1, 8);
    cfg.recurrentConfig = makeMambaConfig(0, maxBatch);
    cfg.maxBatchSize = maxBatch;
    rt::HybridCacheManager mgr(cfg, stream);

    std::vector<int32_t> reuse{4};
    rt::Tensor reuseT({1}, rt::DeviceType::kCPU, DataType::kINT32);
    std::memcpy(reuseT.rawPointer(), reuse.data(), sizeof(int32_t));
    mgr.resetForNewSequences(reuseT, stream);
    ASSERT_EQ(mgr.getActiveBatchSize(), 1);

    mgr.appendSequence(/*committedLength=*/0, stream);
    mgr.appendSequence(/*committedLength=*/9, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    EXPECT_EQ(mgr.getActiveBatchSize(), 3);
    EXPECT_EQ(mgr.getKVCacheLengths().getShape()[0], 3);
    EXPECT_FALSE(mgr.getKVCacheAllEmpty());
    auto lengths = copyDeviceToHost<int32_t>(mgr.getKVCacheLengths());
    ASSERT_EQ(lengths.size(), 3u);
    EXPECT_EQ(lengths[0], 4) << "the row that was there stays";
    EXPECT_EQ(lengths[1], 0);
    EXPECT_EQ(lengths[2], 9) << "a reused prefix is the row's starting length";

    // The batch is full: the append is refused and nothing moved.
    EXPECT_THROW(mgr.appendSequence(1, stream), std::runtime_error);
    EXPECT_EQ(mgr.getActiveBatchSize(), 3);
    EXPECT_EQ(mgr.getKVCacheLengths().getShape()[0], 3);
    lengths = copyDeviceToHost<int32_t>(mgr.getKVCacheLengths());
    EXPECT_EQ(lengths, (std::vector<int32_t>{4, 0, 9}));

    // Dropping the last row is the ordinary size change the session uses to give a reservation back.
    mgr.setActiveBatchSize(2);
    EXPECT_EQ(mgr.getActiveBatchSize(), 2);
    CUDA_CHECK(cudaStreamDestroy(stream));
}

TEST(HybridCacheManagerTests, ClearingResidentStateDoesNotClearLogicalLengthRow)
{
    cudaStream_t stream{nullptr};
    int32_t const maxBatch = 3;
    rt::HybridCacheManager::Config cfg{};
    cfg.layerIsAttention.assign(1, true);
    cfg.kvConfig = makeUniformKVConfig(1, maxBatch, 16, 1, 64);
    cfg.recurrentConfig = makeMambaConfig(0, maxBatch);
    cfg.maxBatchSize = maxBatch;

    rt::HybridCacheManager mgr(cfg, stream);
    std::vector<int32_t> const hostLengths{11, 22};
    rt::Tensor lengths({2}, rt::DeviceType::kCPU, DataType::kINT32);
    std::memcpy(lengths.rawPointer(), hostLengths.data(), hostLengths.size() * sizeof(int32_t));
    mgr.resetForNewSequences(lengths, stream);

    // Logical row 1 may be backed by resident slot 2 after an earlier eviction. Releasing
    // resident slot 1 must not mutate the survivor's execution-aligned length row.
    mgr.clearResidentSlot(/*slot=*/1, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto const actual = copyDeviceToHost<int32_t>(mgr.getKVCacheLengths());
    EXPECT_EQ(actual, hostLengths);
}

TEST(HybridCacheManagerTests, CompactingLogicalLengthsPreservesNonContiguousResidentSlots)
{
    cudaStream_t stream{nullptr};
    int32_t const maxBatch = 3;
    rt::HybridCacheManager::Config cfg{};
    cfg.layerIsAttention.assign(1, true);
    cfg.kvConfig = makeUniformKVConfig(1, maxBatch, 16, 1, 64);
    cfg.recurrentConfig = makeMambaConfig(0, maxBatch);
    cfg.maxBatchSize = maxBatch;

    rt::HybridCacheManager mgr(cfg, stream);
    std::vector<int32_t> const hostLengths{11, 22, 33};
    rt::Tensor lengths({3}, rt::DeviceType::kCPU, DataType::kINT32);
    std::memcpy(lengths.rawPointer(), hostLengths.data(), hostLengths.size() * sizeof(int32_t));
    mgr.resetForNewSequences(lengths, stream);

    auto const mapping = uploadMapping({0, -1, 1});
    mgr.compactKVCacheLengths(mapping, /*oldBatch=*/3, /*newBatch=*/2, stream);
    mgr.clearResidentSlot(/*retired resident slot=*/1, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    EXPECT_EQ(copyDeviceToHost<int32_t>(mgr.getKVCacheLengths()), (std::vector<int32_t>{11, 33}));
}

// Validates that lengths compaction carries the correct per-slot values even
// when they differ. Uses a trivial 1-layer KV config so we isolate the
// generic `compactTensorBatch` path for the shared KV lengths tensor.
TEST(HybridCacheManagerTests, CompactExecutionLengthsCarriesPerSlotValues)
{
    cudaStream_t stream{nullptr};

    int32_t const maxBatch = 8;
    int32_t const oldBatch = 4;
    int32_t const newBatch = 2;
    int32_t const maxSeqLen = 32;

    rt::HybridCacheManager::Config cfg{};
    cfg.layerIsAttention.assign(1, true);
    cfg.kvConfig = makeUniformKVConfig(1, maxBatch, maxSeqLen, 2, 64);
    cfg.recurrentConfig = makeMambaConfig(0, maxBatch);
    cfg.maxBatchSize = maxBatch;

    rt::HybridCacheManager mgr(cfg, stream);

    std::vector<int32_t> hostLens{11, 12, 13, 14};
    rt::Tensor reuseLens({oldBatch}, rt::DeviceType::kCPU, DataType::kINT32);
    std::memcpy(reuseLens.rawPointer(), hostLens.data(), hostLens.size() * sizeof(int32_t));
    mgr.resetForNewSequences(reuseLens, stream);

    // Keep slot 1 -> 0, slot 3 -> 1.
    auto mapping = uploadMapping({-1, 0, -1, 1});
    mgr.compactKVCacheLengths(mapping, oldBatch, newBatch, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    mgr.setActiveBatchSize(newBatch);
    auto lens = copyDeviceToHost<int32_t>(mgr.getKVCacheLengths());
    ASSERT_EQ(lens.size(), static_cast<size_t>(newBatch));
    EXPECT_EQ(lens[0], 12);
    EXPECT_EQ(lens[1], 14);
}

TEST(HybridCacheManagerTests, CompactExecutionLengthsLeavesResidentKVInPlace)
{
    cudaStream_t stream{nullptr};
    int32_t const maxBatch = 2;
    int32_t const maxSeqLen = 32;

    rt::HybridCacheManager::Config cfg{};
    cfg.layerIsAttention.assign(1, true);
    cfg.kvConfig = makeUniformKVConfig(1, maxBatch, maxSeqLen, 2, 64);
    cfg.recurrentConfig = makeMambaConfig(0, maxBatch);
    cfg.maxBatchSize = maxBatch;
    rt::HybridCacheManager mgr(cfg, stream);

    fillSlotTokenRangeNhd(mgr, 0, 0, 0, maxSeqLen, 10.0F);
    fillSlotTokenRangeNhd(mgr, 0, 1, 0, maxSeqLen, 20.0F);
    std::vector<int32_t> hostLens{5, 7};
    rt::Tensor reuseLens({maxBatch}, rt::DeviceType::kCPU, DataType::kINT32);
    std::memcpy(reuseLens.rawPointer(), hostLens.data(), hostLens.size() * sizeof(int32_t));
    mgr.resetForNewSequences(reuseLens, stream);

    auto mapping = uploadMapping({-1, 0});
    mgr.compactKVCacheLengths(mapping, maxBatch, /*newBatch=*/1, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    expectSlotTokenRangeEqNhd(mgr, 0, 0, 0, maxSeqLen, 10.0F, "global page row 0");
    expectSlotTokenRangeEqNhd(mgr, 0, 1, 0, maxSeqLen, 20.0F, "global page row 1");
    mgr.setActiveBatchSize(1);
    auto const lens = copyDeviceToHost<int32_t>(mgr.getKVCacheLengths());
    ASSERT_EQ(lens.size(), 1U);
    EXPECT_EQ(lens.front(), 7);
}

TEST(HybridCacheManagerTests, CompactingHybridExecutionLengthsDoesNotMoveResidentState)
{
    cudaStream_t stream{nullptr};

    int32_t const maxBatch = 8;
    int32_t const oldBatch = 4;
    int32_t const newBatch = 2;
    int32_t const numAttn = 2;
    int32_t const numMamba = 2;

    rt::HybridCacheManager::Config cfg{};
    cfg.layerIsAttention = {true, false, true, false};
    // headDim must be one of {64, 128, 256, 512} — the batched kernel is template-dispatched.
    cfg.kvConfig = makeUniformKVConfig(numAttn, maxBatch, 32, 2, 64);
    cfg.recurrentConfig = makeMambaConfig(numMamba, maxBatch);
    cfg.maxBatchSize = maxBatch;

    rt::HybridCacheManager mgr(cfg, stream);

    int32_t const maxSeqLen = 32;
    std::vector<int32_t> const kvLayerAbs{0, 2};
    for (size_t idx = 0; idx < kvLayerAbs.size(); ++idx)
    {
        int32_t const L = kvLayerAbs[idx];
        for (int32_t b = 0; b < oldBatch; ++b)
        {
            fillSlotTokenRangeNhd(mgr, L, b, 0, maxSeqLen, static_cast<float>(L * 10 + b + 1));
        }
    }

    std::vector<int32_t> const mambaLayerAbs{1, 3};
    for (size_t idx = 0; idx < mambaLayerAbs.size(); ++idx)
    {
        int32_t const L = mambaLayerAbs[idx];
        rt::Tensor& rec = mgr.getRecurrentState(L);
        rt::Tensor& conv = mgr.getConvState(L);
        for (int32_t b = 0; b < maxBatch; ++b)
        {
            fillSlotHalf(rec, b, static_cast<float>(L * 100 + b + 1), stream);
            fillSlotHalf(conv, b, static_cast<float>(L * 1000 + b + 1), stream);
        }
    }

    auto mapping = uploadMapping({-1, 0, -1, 1});

    std::vector<int32_t> hostLens(oldBatch, maxSeqLen);
    rt::Tensor reuseLens({oldBatch}, rt::DeviceType::kCPU, DataType::kINT32);
    std::memcpy(reuseLens.rawPointer(), hostLens.data(), hostLens.size() * sizeof(int32_t));
    mgr.resetForNewSequences(reuseLens, stream);

    ASSERT_NO_THROW(mgr.compactKVCacheLengths(mapping, oldBatch, newBatch, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (size_t idx = 0; idx < kvLayerAbs.size(); ++idx)
    {
        int32_t const L = kvLayerAbs[idx];
        for (int32_t slot = 0; slot < oldBatch; ++slot)
        {
            expectSlotTokenRangeEqNhd(mgr, L, slot, 0, maxSeqLen, static_cast<float>(L * 10 + slot + 1),
                "kv L=" + std::to_string(L) + " residentSlot=" + std::to_string(slot));
        }
    }

    for (size_t idx = 0; idx < mambaLayerAbs.size(); ++idx)
    {
        int32_t const L = mambaLayerAbs[idx];
        rt::Tensor& rec = mgr.getRecurrentState(L);
        rt::Tensor& conv = mgr.getConvState(L);

        EXPECT_EQ(rec.getShape()[0], maxBatch);
        EXPECT_EQ(conv.getShape()[0], maxBatch);
        for (int32_t slot = 0; slot < maxBatch; ++slot)
        {
            expectSlotEqHalf(rec, slot, static_cast<float>(L * 100 + slot + 1),
                "rec L=" + std::to_string(L) + " residentSlot=" + std::to_string(slot));
            expectSlotEqHalf(conv, slot, static_cast<float>(L * 1000 + slot + 1),
                "conv L=" + std::to_string(L) + " residentSlot=" + std::to_string(slot));
        }
    }
}

// --- Capture / restore round-trip ------------------------------------------

TEST(HybridCacheManagerTests, CaptureRestoreRoundTripUniform)
{
    cudaStream_t stream{nullptr};

    int32_t const maxBatch = 2;
    int32_t const numLayers = 2;
    int32_t const capturedSeq = 16;

    rt::HybridCacheManager::Config cfg{};
    cfg.layerIsAttention.assign(numLayers, true);
    // headDim must be one of {64, 128, 256, 512} — the batched kernel is template-dispatched.
    cfg.kvConfig = makeUniformKVConfig(numLayers, maxBatch, 32, 2, 64);
    cfg.recurrentConfig = makeMambaConfig(0, maxBatch);
    cfg.maxBatchSize = maxBatch;

    rt::HybridCacheManager mgr(cfg, stream);

    int32_t const captureSlot = 1;
    for (int32_t L = 0; L < numLayers; ++L)
    {
        fillSlotNhd(mgr, L, captureSlot, static_cast<float>(L + 7), stream);
    }

    auto saved = mgr.captureKVCache(captureSlot, capturedSeq, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    ASSERT_EQ(saved.size(), static_cast<size_t>(numLayers));
    // Saved tensor is NHD [2, capturedSeq, H, D].
    for (auto const& s : saved)
    {
        EXPECT_EQ(s.getShape()[0], 2);
        EXPECT_EQ(s.getShape()[1], capturedSeq);
    }

    // Zero the slot (both halves), then restore.
    for (int32_t L = 0; L < numLayers; ++L)
    {
        fillSlotNhd(mgr, L, captureSlot, 0.f, stream);
    }

    mgr.restoreKVCache(saved, captureSlot, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Verify the first `capturedSeq` tokens of the restored row match the seed in BOTH halves.
    // NHD half view is [maxBatch, capPadded, H, D]; row `captureSlot` holds capPadded tokens, of
    // which restore overwrites only [0, capturedSeq). Each token is H*D contiguous elements.
    for (int32_t L = 0; L < numLayers; ++L)
    {
        auto [kView, vView] = mgr.getSeparateKVCache(L);
        float const expected = static_cast<float>(L + 7);
        for (rt::Tensor const* half : {&kView, &vView})
        {
            auto const& shape = half->getShape();
            int32_t const headsTimesDim = static_cast<int32_t>(shape[2] * shape[3]); // H * D
            auto host = readSlotHalf(*half, captureSlot);                            // capPadded * H * D elems
            for (int32_t s = 0; s < capturedSeq; ++s)
            {
                for (int32_t e = 0; e < headsTimesDim; ++e)
                {
                    auto got = host[static_cast<size_t>(static_cast<int64_t>(s) * headsTimesDim + e)];
                    ASSERT_TRUE(isclose(got, __float2half(expected), 1e-2f, 1e-2f))
                        << "L=" << L << " half=" << (half == &kView ? "K" : "V") << " token=" << s << " elem=" << e
                        << " got=" << __half2float(got) << " expected=" << expected;
                }
            }
        }
    }
}

TEST(HybridCacheManagerTests, CaptureRestoreWithExtraRetainedPages)
{
    cudaStream_t stream{nullptr};
    int32_t const maxBatch = 2;
    int32_t const maxSeq = 32;
    int32_t const capturedSeq = 16;
    int64_t const computedMinimumActivePages = rt::computeMinimumKvPoolPages(maxBatch, maxSeq);
    ASSERT_LE(computedMinimumActivePages, rt::kMAX_KV_POOL_PAGES);
    int32_t const minimumActivePages = static_cast<int32_t>(computedMinimumActivePages);

    rt::HybridCacheManager::Config cfg{};
    cfg.layerIsAttention.assign(1, true);
    cfg.kvConfig = makeUniformKVConfig(/*numLayers=*/1, maxBatch, maxSeq, /*numKVHeads=*/2, /*headDim=*/64);
    cfg.kvConfig.numPages = minimumActivePages + 3;
    cfg.recurrentConfig = makeMambaConfig(/*numLayers=*/0, maxBatch);
    cfg.maxBatchSize = maxBatch;

    rt::HybridCacheManager mgr(cfg, stream);
    int32_t const captureSlot = 1;
    fillSlotNhd(mgr, /*absLayer=*/0, captureSlot, 7.0F, stream);

    auto const saved = mgr.captureKVCache(captureSlot, capturedSeq, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    fillSlotNhd(mgr, /*absLayer=*/0, captureSlot, 0.0F, stream);
    mgr.restoreKVCache(saved, captureSlot, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    expectSlotTokenRangeEqNhd(mgr, /*absLayer=*/0, captureSlot, /*startTok=*/0, capturedSeq, 7.0F,
        "capture/restore with extra retained pages");
}

// --- Parametrized headDim coverage -----------------------------------------
//
// Exercises capture/restore across every supported head dimension.

class HybridCacheManagerHeadDimTest : public ::testing::TestWithParam<int32_t>
{
};

TEST_P(HybridCacheManagerHeadDimTest, CaptureRestoreRoundTrip)
{
    int32_t const headDim = GetParam();
    cudaStream_t stream{nullptr};

    int32_t const maxBatch = 2;
    int32_t const numLayers = 2;
    int32_t const maxSeq = 32;
    int32_t const capturedSeq = 16;

    rt::HybridCacheManager::Config cfg{};
    cfg.layerIsAttention.assign(numLayers, true);
    cfg.kvConfig = makeUniformKVConfig(numLayers, maxBatch, maxSeq, /*numKVHeads=*/2, headDim);
    cfg.recurrentConfig = makeMambaConfig(0, maxBatch);
    cfg.maxBatchSize = maxBatch;

    rt::HybridCacheManager mgr(cfg, stream);

    int32_t const captureSlot = 1;
    for (int32_t L = 0; L < numLayers; ++L)
    {
        fillSlotNhd(mgr, L, captureSlot, static_cast<float>(L + 7), stream);
    }

    auto saved = mgr.captureKVCache(captureSlot, capturedSeq, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    ASSERT_EQ(saved.size(), static_cast<size_t>(numLayers));

    for (int32_t L = 0; L < numLayers; ++L)
    {
        fillSlotNhd(mgr, L, captureSlot, 0.f, stream);
    }

    mgr.restoreKVCache(saved, captureSlot, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Verify the prefix [0, capturedSeq) tokens of the restored row match the seed in both halves.
    for (int32_t L = 0; L < numLayers; ++L)
    {
        auto [kView, vView] = mgr.getSeparateKVCache(L);
        float const expected = static_cast<float>(L + 7);
        for (rt::Tensor const* half : {&kView, &vView})
        {
            auto const& shape = half->getShape();
            int32_t const headsTimesDim = static_cast<int32_t>(shape[2] * shape[3]); // H * D
            auto host = readSlotHalf(*half, captureSlot);
            for (int32_t s = 0; s < capturedSeq; ++s)
            {
                for (int32_t e = 0; e < headsTimesDim; ++e)
                {
                    auto got = host[static_cast<size_t>(static_cast<int64_t>(s) * headsTimesDim + e)];
                    ASSERT_TRUE(isclose(got, __float2half(expected), 1e-2f, 1e-2f))
                        << "headDim=" << headDim << " L=" << L << " half=" << (half == &kView ? "K" : "V")
                        << " token=" << s << " elem=" << e << " got=" << __half2float(got) << " expected=" << expected;
                }
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(AllSupportedHeadDims, HybridCacheManagerHeadDimTest, ::testing::Values(64, 128, 256, 512),
    [](::testing::TestParamInfo<int32_t> const& info) { return "headDim" + std::to_string(info.param); });

// --- Pure-Mamba construction ------------------------------------------------
//
// Ensures HybridCacheManager tolerates zero attention layers (pure Mamba /
// pure recurrent models). This was previously blocked by a positive-only
// assert inside KVCacheManager's ctor.

TEST(HybridCacheManagerTests, ConstructPureMambaNoAttentionLayers)
{
    cudaStream_t stream{nullptr};
    int32_t const maxBatch = 4;
    int32_t const numMamba = 3;

    rt::HybridCacheManager::Config cfg{};
    cfg.layerIsAttention.assign(numMamba, false);
    // Zero-attention KV config: empty layerConfigs, numAttentionLayers == 0.
    cfg.kvConfig = rt::KVCacheManager::Config{0, maxBatch, 32, {}, DataType::kHALF};
    cfg.recurrentConfig = makeMambaConfig(numMamba, maxBatch);
    cfg.maxBatchSize = maxBatch;

    rt::HybridCacheManager mgr(cfg, stream);
    EXPECT_EQ(mgr.getKVCacheManager().numLayers(), 0);
    EXPECT_EQ(mgr.getRecurrentCommitPolicy().numLayers(), numMamba);
}

TEST(HybridCacheManagerTests, ClearResidentStateSlotDoesNotMoveOrModifySurvivors)
{
    cudaStream_t stream{nullptr};
    int32_t constexpr maxSlots = 4;
    int32_t constexpr numLayers = 3;
    rt::FixedSizeStateManager manager(makeRecurrentSpecs(numLayers), maxSlots, "test", stream);

    for (int32_t layer = 0; layer < numLayers; ++layer)
    {
        auto& recurrent = manager.state(manager.findState(rt::StateKind::kGdn, layer));
        auto& conv = manager.state(manager.findState(rt::StateKind::kConv, layer));
        for (int32_t slot = 0; slot < maxSlots; ++slot)
        {
            fillSlotHalf(recurrent, slot, 10.0F * layer + slot + 1.0F, stream);
            fillSlotHalf(conv, slot, 10.0F * layer + slot + 5.0F, stream);
        }
    }

    manager.clearSlot(2, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int32_t layer = 0; layer < numLayers; ++layer)
    {
        auto const& recurrent = manager.state(manager.findState(rt::StateKind::kGdn, layer));
        auto const& conv = manager.state(manager.findState(rt::StateKind::kConv, layer));
        for (int32_t slot = 0; slot < maxSlots; ++slot)
        {
            float const recurrentExpected = slot == 2 ? 0.0F : 10.0F * layer + slot + 1.0F;
            float const convExpected = slot == 2 ? 0.0F : 10.0F * layer + slot + 5.0F;
            expectSlotEqHalf(recurrent, slot, recurrentExpected, "recurrent");
            expectSlotEqHalf(conv, slot, convExpected, "convolution");
        }
    }

    manager.clear(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int32_t layer = 0; layer < numLayers; ++layer)
    {
        for (int32_t slot = 0; slot < maxSlots; ++slot)
        {
            expectSlotEqHalf(manager.state(manager.findState(rt::StateKind::kGdn, layer)), slot, 0.0F, "recurrent");
            expectSlotEqHalf(manager.state(manager.findState(rt::StateKind::kConv, layer)), slot, 0.0F, "convolution");
        }
    }
    EXPECT_THROW(manager.clearSlot(maxSlots, stream), std::runtime_error);
}

TEST(HybridCacheManagerTests, RestoreResidentStateTargetsTheSelectedNonIdentitySlot)
{
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    int32_t constexpr maxSlots = 4;
    rt::FixedSizeStateManager manager(makeRecurrentSpecs(1), maxSlots, "test", stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    auto& recurrent = manager.state(manager.findState(rt::StateKind::kGdn, 0));
    auto& conv = manager.state(manager.findState(rt::StateKind::kConv, 0));

    fillSlotHalf(recurrent, 1, 31.0F, stream);
    fillSlotHalf(conv, 1, 41.0F, stream);
    auto saved = manager.capture(1, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    for (int32_t slot = 0; slot < maxSlots; ++slot)
    {
        fillSlotHalf(recurrent, slot, slot + 1.0F, stream);
        fillSlotHalf(conv, slot, slot + 11.0F, stream);
    }
    manager.restore(saved, 3, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    for (int32_t slot = 0; slot < maxSlots; ++slot)
    {
        expectSlotEqHalf(recurrent, slot, slot == 3 ? 31.0F : slot + 1.0F, "recurrent");
        expectSlotEqHalf(conv, slot, slot == 3 ? 41.0F : slot + 11.0F, "conv");
    }
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// --- FP8 capture/restore contract -------------------------------------------
//
// FP8 save/restore is not implemented — the batched copy kernel only
// instantiates the `half` template. Confirm the entry point throws a clear
// error instead of silently corrupting (matches main's single-layer contract).

TEST(HybridCacheManagerTests, CaptureKVCacheRejectsFp8)
{
    cudaStream_t stream{nullptr};
    int32_t const maxBatch = 1;
    int32_t const numLayers = 1;

    rt::HybridCacheManager::Config cfg{};
    cfg.layerIsAttention.assign(numLayers, true);
    cfg.kvConfig = rt::KVCacheManager::Config{numLayers, maxBatch, 32, {rt::KVLayerConfig{2, 64}}, DataType::kFP8};
    cfg.recurrentConfig = makeMambaConfig(0, maxBatch);
    cfg.maxBatchSize = maxBatch;

    rt::HybridCacheManager mgr(cfg, stream);

    EXPECT_THROW(mgr.captureKVCache(0, 8, stream), std::exception);
}

TEST(HybridCacheManagerTests, MaterializesExecutionLengthsWithoutMovingResidentState)
{
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreate(&stream));
    constexpr int32_t maxBatch = 3;
    rt::HybridCacheManager::Config cfg{};
    cfg.layerIsAttention.assign(2, true);
    cfg.layerIsAttention.push_back(false);
    cfg.kvConfig = makeUniformKVConfig(/*numLayers=*/2, maxBatch, /*maxSeq=*/128, /*numKVHeads=*/4, /*headDim=*/64);
    cfg.recurrentConfig = makeMambaConfig(/*numLayers=*/1, maxBatch);
    cfg.maxBatchSize = maxBatch;
    rt::HybridCacheManager mgr(cfg, stream);

    std::vector<int32_t> const reuse{31, 32, 33};
    rt::Tensor reuseT({3}, rt::DeviceType::kCPU, DataType::kINT32);
    std::memcpy(reuseT.rawPointer(), reuse.data(), reuse.size() * sizeof(int32_t));
    mgr.resetForNewSequences(reuseT, stream);

    fillSlotHalf(mgr.getRecurrentState(2), 0, 4.0F, stream);
    fillSlotHalf(mgr.getRecurrentState(2), 1, 5.0F, stream);
    fillSlotHalf(mgr.getRecurrentState(2), 2, 6.0F, stream);

    std::vector<int32_t> const pastLengths{7, 11};
    rt::Tensor devicePastLengths({2}, rt::DeviceType::kGPU, DataType::kINT32);
    CUDA_CHECK(cudaMemcpyAsync(devicePastLengths.rawPointer(), pastLengths.data(), pastLengths.size() * sizeof(int32_t),
        cudaMemcpyHostToDevice, stream));
    mgr.materializeExecutionLengths(devicePastLengths, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    EXPECT_EQ(copyDeviceToHost<int32_t>(mgr.getKVCacheLengths()), pastLengths);
    EXPECT_EQ(mgr.getActiveBatchSize(), 2);
    expectSlotEqHalf(mgr.getRecurrentState(2), 0, 4.0F, "recurrent");
    expectSlotEqHalf(mgr.getRecurrentState(2), 1, 5.0F, "recurrent");
    expectSlotEqHalf(mgr.getRecurrentState(2), 2, 6.0F, "recurrent");
    CUDA_CHECK(cudaStreamDestroy(stream));
}

// --- Auxiliary conv state, speculative verify -------------------------------

namespace
{

rt::HybridCacheManager::Config makeAuxConfig(int32_t maxBatch, int32_t intermediateSeqLen)
{
    rt::HybridCacheManager::Config cfg{};
    cfg.layerIsAttention.assign(2, false);
    cfg.kvConfig = makeUniformKVConfig(/*numLayers=*/0, maxBatch, /*maxSeq=*/128, /*numKVHeads=*/4, /*headDim=*/64);
    cfg.recurrentConfig = makeMambaConfig(/*numLayers=*/2, maxBatch);
    cfg.recurrentConfig.maxIntermediateSeqLen = intermediateSeqLen;
    cfg.maxBatchSize = maxBatch;
    // stateElements = convDim * convWidth must be a multiple of the scatter kernel's vector width.
    cfg.auxConvStateConfigs.push_back(
        {/*absLayerIdx=*/1, /*stateIdx=*/1, /*convDim=*/8, /*convWidth=*/2, DataType::kHALF});
    return cfg;
}

// Write `value` into one (sequence, verify step) snapshot of an auxiliary intermediate slab.
void fillAuxSnapshot(rt::Tensor& slab, int32_t sequence, int32_t step, float value)
{
    auto const& shape = slab.getShape();
    int64_t const stepElems = shape[2] * shape[3];
    std::vector<half> host(static_cast<size_t>(stepElems), __float2half(value));
    int64_t const offset = (static_cast<int64_t>(sequence) * shape[1] + step) * stepElems;
    CUDA_CHECK(cudaMemcpy(static_cast<half*>(slab.rawPointer()) + offset, host.data(),
        static_cast<size_t>(stepElems) * sizeof(half), cudaMemcpyHostToDevice));
}

rt::Tensor uploadInt32(std::vector<int32_t> const& values, char const* name)
{
    rt::Tensor tensor({static_cast<int32_t>(values.size())}, rt::DeviceType::kGPU, DataType::kINT32, name);
    CUDA_CHECK(cudaMemcpy(tensor.rawPointer(), values.data(), values.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    return tensor;
}

} // namespace

// Given an injected layer whose auxiliary conv state is snapshotted once per verified token,
// When the decoder commits after accepting a prefix of the chain,
// Then the sequence's resident slot holds the snapshot the last accepted token wrote, and a
// sequence that accepted nothing keeps the state it had.
TEST(HybridCacheManagerTests, AuxConvStateScatterCommitsTheAcceptedEndpoint)
{
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreate(&stream));
    constexpr int32_t maxBatch = 2;
    constexpr int32_t verifySize = 4;
    rt::HybridCacheManager mgr(makeAuxConfig(maxBatch, verifySize), stream);

    ASSERT_EQ(mgr.numAuxConvStates(), 1);
    ASSERT_TRUE(mgr.hasIntermediateAuxConvStates());
    auto& slab = mgr.getIntermediateAuxConvState(0);

    // A narrower step must narrow the binding, or the scatter reads another sequence's rows.
    mgr.reshapeIntermediateAuxConvStates(/*activeBatchSize=*/1, /*seqLen=*/2);
    EXPECT_EQ(slab.getShape()[0], 1);
    EXPECT_EQ(slab.getShape()[1], 2);
    mgr.reshapeIntermediateAuxConvStates(/*activeBatchSize=*/2, /*seqLen=*/verifySize);
    EXPECT_EQ(slab.getShape()[0], 2);
    EXPECT_EQ(slab.getShape()[1], verifySize);

    // Distinct per (sequence, step) so a scatter off by one step or one sequence is visible.
    for (int32_t sequence = 0; sequence < 2; ++sequence)
    {
        for (int32_t step = 0; step < verifySize; ++step)
        {
            fillAuxSnapshot(slab, sequence, step, 10.0F * static_cast<float>(sequence + 1) + static_cast<float>(step));
        }
    }
    auto& resident = mgr.getAuxConvState(0);
    fillSlotHalf(resident, 0, -1.0F, stream);
    fillSlotHalf(resident, 1, -2.0F, stream);

    // Execution row 0 owns resident slot 1 and accepts three tokens; row 1 owns slot 0 and accepts none.
    auto acceptLengths = uploadInt32({3, 0}, "acceptLengths");
    auto stateIndices = uploadInt32({1, 0}, "stateIndices");
    mgr.scatterAcceptedAuxConvStates(acceptLengths, stateIndices, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    expectSlotEqHalf(resident, 1, 12.0F, "accepted endpoint");
    expectSlotEqHalf(resident, 0, -1.0F, "untouched slot");
    CUDA_CHECK(cudaStreamDestroy(stream));
}

// Given an injected layer whose auxiliary conv state is snapshotted once per verified tree node,
// When the decoder commits a tree verify whose accepted path skips a sibling,
// Then the resident slot holds the snapshot of the path's last node, not of the node at the accept
// length, and a sequence that accepted nothing keeps the state it had.
TEST(HybridCacheManagerTests, AuxConvStateTreeScatterCommitsTheLastAcceptedNode)
{
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreate(&stream));
    constexpr int32_t maxBatch = 2;
    constexpr int32_t verifySize = 4;
    rt::HybridCacheManager mgr(makeAuxConfig(maxBatch, verifySize), stream);
    mgr.reshapeIntermediateAuxConvStates(maxBatch, verifySize);
    auto& slab = mgr.getIntermediateAuxConvState(0);
    for (int32_t sequence = 0; sequence < maxBatch; ++sequence)
    {
        for (int32_t node = 0; node < verifySize; ++node)
        {
            fillAuxSnapshot(slab, sequence, node, 10.0F * static_cast<float>(sequence + 1) + static_cast<float>(node));
        }
    }
    auto& resident = mgr.getAuxConvState(0);
    fillSlotHalf(resident, 0, -1.0F, stream);
    fillSlotHalf(resident, 1, -2.0F, stream);

    // Execution row 0 owns resident slot 1 and accepts the root then node 3; row 1 owns slot 0 and
    // accepts none.
    auto acceptedNodes = uploadInt32({0, 3, -1, 0, -1, -1}, "acceptedNodes");
    ASSERT_TRUE(acceptedNodes.reshape({maxBatch, 3}));
    auto acceptLengths = uploadInt32({2, 0}, "acceptLengths");
    auto stateIndices = uploadInt32({1, 0}, "stateIndices");
    mgr.scatterAcceptedAuxConvStates(acceptLengths, stateIndices, stream, &acceptedNodes);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    expectSlotEqHalf(resident, 1, 13.0F, "last accepted node");
    expectSlotEqHalf(resident, 0, -1.0F, "untouched slot");
    CUDA_CHECK(cudaStreamDestroy(stream));
}

// Given a hybrid manager carrying recurrent-mixer, convolution, and n-gram auxiliary conv state, with
// distinct values in one resident slot's states, when that slot is captured, every slot is overwritten,
// and the capture is restored into a different slot, then the target slot's mixer, conv, and auxiliary
// states each come back byte for byte in canonical spec order while the untouched slots keep their
// overwritten values -- the single ordered capture must bind each state to the right live slab and
// per-slot offset across all three kinds.
TEST(HybridCacheManagerTests, CaptureAndRestoreResidentStatesRoundTripAcrossSlots)
{
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

    int32_t constexpr maxBatch = 4;
    int32_t constexpr sourceSlot = 1;
    int32_t constexpr targetSlot = 3;

    rt::HybridCacheManager::Config cfg{};
    cfg.layerIsAttention = {true, false, true, false};
    cfg.kvConfig = makeUniformKVConfig(/*numLayers=*/2, maxBatch, /*maxSeq=*/64, /*numKVHeads=*/2, /*headDim=*/32);
    cfg.recurrentConfig = makeMambaConfig(/*numLayers=*/2, maxBatch);
    cfg.auxConvStateConfigs = {rt::HybridCacheManager::AuxConvStateConfig{
        /*.absLayerIdx=*/1, /*.stateIdx=*/1, /*.convDim=*/7, /*.convWidth=*/9, /*.dataType=*/DataType::kHALF}};
    cfg.maxBatchSize = maxBatch;

    rt::HybridCacheManager mgr(cfg, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(mgr.numAuxConvStates(), 1);

    // The five per-slot states in canonical fixedStateSpecs order: (mixer, conv) for Mamba layer 1,
    // (mixer, conv) for Mamba layer 3, then the auxiliary conv state on layer 1.
    std::vector<rt::Tensor*> const states{&mgr.getRecurrentState(1), &mgr.getConvState(1), &mgr.getRecurrentState(3),
        &mgr.getConvState(3), &mgr.getAuxConvState(0)};

    auto const sourceValue = [](size_t i) { return 20.0F + static_cast<float>(i); };
    auto const scrambleValue = [](int32_t slot, size_t i) { return 40.0F + 5.0F * slot + static_cast<float>(i); };

    for (size_t i = 0; i < states.size(); ++i)
    {
        fillSlotHalf(*states[i], sourceSlot, sourceValue(i), stream);
    }
    auto const saved = mgr.captureResidentStates(sourceSlot, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(saved.size(), states.size());

    for (int32_t slot = 0; slot < maxBatch; ++slot)
    {
        for (size_t i = 0; i < states.size(); ++i)
        {
            fillSlotHalf(*states[i], slot, scrambleValue(slot, i), stream);
        }
    }

    mgr.restoreResidentStates(saved, targetSlot, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    for (int32_t slot = 0; slot < maxBatch; ++slot)
    {
        for (size_t i = 0; i < states.size(); ++i)
        {
            float const expected = slot == targetSlot ? sourceValue(i) : scrambleValue(slot, i);
            expectSlotEqHalf(*states[i], slot, expected,
                "state " + std::to_string(i) + (slot == targetSlot ? " restored" : " untouched"));
        }
    }
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// Given a slot whose per-slot states hold nonzero data, when restoreResidentStates is called with an
// empty capture (a checkpoint taken before any per-slot state existed), then every per-slot state in
// that slot is zeroed -- a pre-state checkpoint must resume from zero rather than stale data.
TEST(HybridCacheManagerTests, RestoreResidentStatesWithEmptyCaptureZeroesTheSlot)
{
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

    int32_t constexpr maxBatch = 2;
    int32_t constexpr targetSlot = 1;

    rt::HybridCacheManager::Config cfg{};
    cfg.layerIsAttention = {true, false, true, false};
    cfg.kvConfig = makeUniformKVConfig(/*numLayers=*/2, maxBatch, /*maxSeq=*/64, /*numKVHeads=*/2, /*headDim=*/32);
    cfg.recurrentConfig = makeMambaConfig(/*numLayers=*/2, maxBatch);
    cfg.auxConvStateConfigs = {rt::HybridCacheManager::AuxConvStateConfig{
        /*.absLayerIdx=*/1, /*.stateIdx=*/1, /*.convDim=*/7, /*.convWidth=*/9, /*.dataType=*/DataType::kHALF}};
    cfg.maxBatchSize = maxBatch;

    rt::HybridCacheManager mgr(cfg, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<rt::Tensor*> const states{&mgr.getRecurrentState(1), &mgr.getConvState(1), &mgr.getRecurrentState(3),
        &mgr.getConvState(3), &mgr.getAuxConvState(0)};
    for (size_t i = 0; i < states.size(); ++i)
    {
        fillSlotHalf(*states[i], targetSlot, 7.0F + static_cast<float>(i), stream);
    }

    mgr.restoreResidentStates({}, targetSlot, stream);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    for (size_t i = 0; i < states.size(); ++i)
    {
        expectSlotEqHalf(*states[i], targetSlot, 0.0F, "state " + std::to_string(i) + " zeroed");
    }
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}
