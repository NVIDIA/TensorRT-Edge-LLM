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

#include "runtime/state/boundedSwaKVPageManager.h"

#include "common/checkMacros.h"
#include "common/pagedKvTypes.h"
#include "common/tensor.h"
#include "runtime/hybridCacheManager.h"
#include "runtime/managedKVCacheRequest.h"
#include "runtime/state/decodingInferenceContext.h"
#include "runtime/state/kvPageTable.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace trt_edgellm;
using namespace trt_edgellm::rt;

namespace
{

constexpr int32_t kMAX_BATCH{3};
constexpr int32_t kMAX_SEQUENCE_LENGTH{2048};
constexpr int32_t kDEFAULT_WINDOW_SIZE{kTOKENS_PER_PAGE + 1};

HybridCacheManager::Config makeCacheConfig(int32_t windowSize, int32_t maxAppendTokens = 1, int32_t publicationLag = 0)
{
    int64_t const fullPages = computeMinimumKvPoolPages(kMAX_BATCH, kMAX_SEQUENCE_LENGTH);
    int64_t const swaPages = computeMinimumSwaPoolPages(kMAX_BATCH, windowSize, maxAppendTokens, publicationLag);
    KVCacheManager::Config kvConfig{
        /*.numAttentionLayers=*/2,
        /*.maxBatchSize=*/kMAX_BATCH,
        /*.maxSequenceLength=*/kMAX_SEQUENCE_LENGTH,
        /*.layerConfigs=*/
        {
            KVLayerConfig{/*.numKVHeads=*/1, /*.headDim=*/8},
            KVLayerConfig{/*.numKVHeads=*/1, /*.headDim=*/8, /*.kvCacheCapacity=*/windowSize},
        },
        /*.kvCacheType=*/DataType::kHALF,
        /*.numPages=*/static_cast<int32_t>(fullPages),
        /*.numSwaPages=*/static_cast<int32_t>(swaPages),
        /*.useBoundedSwaKVCache=*/true,
        /*.maxAppendTokens=*/maxAppendTokens,
        /*.publicationLag=*/publicationLag,
    };
    RecurrentCommitPolicy::Config recurrentConfig{
        /*.numRecurrentLayers=*/1,
        /*.maxBatchSize=*/kMAX_BATCH,
        /*.recurrentStateNumHeads=*/1,
        /*.recurrentStateHeadDim=*/2,
        /*.recurrentStateSize=*/3,
        /*.convDim=*/4,
        /*.convKernel=*/2,
    };
    return HybridCacheManager::Config{
        /*.layerIsAttention=*/{true, true, false},
        /*.layerIsRecurrent=*/{},
        /*.kvConfig=*/std::move(kvConfig),
        /*.recurrentConfig=*/std::move(recurrentConfig),
        /*.maxBatchSize=*/kMAX_BATCH,
    };
}

std::vector<int32_t> mappedLogicalPages(KVPageTable const& table, int32_t slot)
{
    std::vector<int32_t> pages;
    for (int32_t logicalPage = 0; logicalPage < table.maxPagesPerSeq(); ++logicalPage)
    {
        if (table.hostRow(slot)[logicalPage] != kUNUSED_PAGE_ENTRY)
        {
            pages.push_back(logicalPage);
        }
    }
    return pages;
}

std::vector<uint8_t> copyResidentBytes(Tensor const& tensor, int32_t slot, cudaStream_t stream)
{
    size_t const slotBytes = static_cast<size_t>(tensor.getShape().volume() / kMAX_BATCH) * sizeof(half);
    std::vector<uint8_t> result(slotBytes);
    auto const* source = static_cast<uint8_t const*>(tensor.rawPointer()) + static_cast<size_t>(slot) * slotBytes;
    EXPECT_EQ(cudaMemcpyAsync(result.data(), source, slotBytes, cudaMemcpyDeviceToHost, stream), cudaSuccess);
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    return result;
}

int32_t retainedPageBegin(int32_t endpoint, int32_t windowSize)
{
    int32_t const publishableEndpoint = endpoint - endpoint % kTOKENS_PER_PAGE;
    int32_t const activeBegin = std::max(0, publishableEndpoint - windowSize) / kTOKENS_PER_PAGE;
    return std::max(0, activeBegin - kSWA_REPLAY_HALO_PAGES);
}

class BoundedSwaKVPageManagerTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        ASSERT_EQ(cudaStreamCreate(&mStream), cudaSuccess);
        initialize(kDEFAULT_WINDOW_SIZE);
    }

    void TearDown() override
    {
        releaseResources();
        EXPECT_EQ(cudaStreamDestroy(mStream), cudaSuccess);
    }

    void initialize(int32_t windowSize,
        BoundedSwaKVPageManager::StreamSynchronizer synchronizer = BoundedSwaKVPageManager::StreamSynchronizer{},
        bool externalPageOwnership = false, int32_t maxAppendTokens = 1, int32_t publicationLag = 0)
    {
        mWindowSize = windowSize;
        mCache = std::make_unique<HybridCacheManager>(
            makeCacheConfig(windowSize, maxAppendTokens, publicationLag), mStream);
        KVCacheManager const& kvCache = mCache->getKVCacheManager();
        mBasePageTable = std::make_unique<KVPageTable>(
            kMAX_BATCH, computeMaxPagesPerSeq(kMAX_SEQUENCE_LENGTH), kvCache.numPages());
        mBasePageTable->setIdentity();
        mBasePageTable->upload(mStream);
        mSwaPageTable = std::make_unique<KVPageTable>(kMAX_BATCH, computeMaxPagesPerSeq(kMAX_SEQUENCE_LENGTH),
            kvCache.numPages(/*attnLayerIdx=*/1), KVPageTable::Mode::kSparseWindow);
        mSwaPageTable->upload(mStream);
        ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
        mManager = std::make_unique<BoundedSwaKVPageManager>(
            *mCache, *mBasePageTable, *mSwaPageTable, mStream, std::move(synchronizer), externalPageOwnership);
    }

    void releaseResources()
    {
        if (mManager != nullptr)
        {
            EXPECT_EQ(mManager->shutdown(), SwaKVCacheStatus::kOk);
            mManager.reset();
        }
        mSwaPageTable.reset();
        mBasePageTable.reset();
        mCache.reset();
    }

    BoundedSwaKVPageManager::RequestHandle begin(
        std::vector<int32_t> const& inputLengths, std::vector<ResidentRef> residents = {})
    {
        Tensor reuseLengths({static_cast<int64_t>(inputLengths.size())}, rt::DeviceType::kCPU, DataType::kINT32,
            "swaManagerTestReuseLengths");
        std::fill_n(reuseLengths.dataPointer<int32_t>(), inputLengths.size(), 0);
        mCache->resetForNewSequences(reuseLengths, mStream);
        EXPECT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);

        if (residents.empty())
        {
            for (int32_t slot = 0; slot < static_cast<int32_t>(inputLengths.size()); ++slot)
            {
                residents.push_back(ResidentRef{slot, 1});
            }
        }
        BoundedSwaKVPageManager::BeginRequestResult admitted = mManager->beginRequest(residents, mStream);
        EXPECT_EQ(admitted.status, SwaKVCacheStatus::kOk);
        EXPECT_TRUE(admitted.request.has_value());
        return std::move(*admitted.request);
    }

    void completePrefill(
        BoundedSwaKVPageManager::RequestHandle& request, std::vector<int32_t> const& effectiveInputLengths)
    {
        ASSERT_EQ(mManager->preparePrefill(request, effectiveInputLengths), SwaKVCacheStatus::kOk);
        ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
        ASSERT_EQ(mManager->completePrefill(request), SwaKVCacheStatus::kOk);
    }

    std::vector<uint16_t> tokenMarkers(int32_t begin, int32_t end, int32_t tag)
    {
        std::vector<uint16_t> result;
        for (int32_t token = begin; token < end; ++token)
        {
            for (int32_t plane = 0; plane < 2; ++plane)
            {
                result.insert(result.end(), 8, static_cast<uint16_t>(tag + 2 * token + plane));
            }
        }
        return result;
    }

    void writeTokens(int32_t slot, int32_t begin, int32_t end, int32_t tag)
    {
        Tensor& pool = mCache->getKVCacheManager().getCombinedKVCache(1);
        std::vector<uint16_t> host(static_cast<size_t>(pool.getShape().volume()));
        CUDA_CHECK(cudaStreamSynchronize(mStream));
        CUDA_CHECK(cudaMemcpy(host.data(), pool.rawPointer(), host.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        for (int32_t token = begin; token < end; ++token)
        {
            for (int32_t plane = 0; plane < 2; ++plane)
            {
                int32_t const page
                    = mSwaPageTable->hostRow(slot)[plane * mSwaPageTable->maxPagesPerSeq() + token / kTOKENS_PER_PAGE];
                ELLM_CHECK(page >= 0, "Test token must have a resident page");
                size_t const offset = (static_cast<size_t>(page) * kTOKENS_PER_PAGE + token % kTOKENS_PER_PAGE) * 8;
                std::fill_n(host.begin() + offset, 8, static_cast<uint16_t>(tag + 2 * token + plane));
            }
        }
        CUDA_CHECK(cudaMemcpy(pool.rawPointer(), host.data(), host.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    }

    std::vector<uint16_t> readTokens(int32_t slot, int32_t begin, int32_t end)
    {
        Tensor const& pool = mCache->getKVCacheManager().getCombinedKVCache(1);
        Tensor const& table = mSwaPageTable->kernelView();
        std::vector<uint16_t> host(static_cast<size_t>(pool.getShape().volume()));
        std::vector<int32_t> pages(static_cast<size_t>(table.getShape().volume()));
        CUDA_CHECK(cudaStreamSynchronize(mStream));
        CUDA_CHECK(cudaMemcpy(host.data(), pool.rawPointer(), host.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(
            cudaMemcpy(pages.data(), table.rawPointer(), pages.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        std::vector<uint16_t> result;
        for (int32_t token = begin; token < end; ++token)
        {
            for (int32_t plane = 0; plane < 2; ++plane)
            {
                int32_t const page
                    = pages[(2 * slot + plane) * mSwaPageTable->maxPagesPerSeq() + token / kTOKENS_PER_PAGE];
                ELLM_CHECK(page >= 0, "Observed token must have a resident device page");
                size_t const offset = (static_cast<size_t>(page) * kTOKENS_PER_PAGE + token % kTOKENS_PER_PAGE) * 8;
                result.insert(result.end(), host.begin() + offset, host.begin() + offset + 8);
            }
        }
        return result;
    }

    cudaStream_t mStream{};
    int32_t mWindowSize{};
    std::unique_ptr<HybridCacheManager> mCache;
    std::unique_ptr<KVPageTable> mBasePageTable;
    std::unique_ptr<KVPageTable> mSwaPageTable;
    std::unique_ptr<BoundedSwaKVPageManager> mManager;
};

TEST_F(BoundedSwaKVPageManagerTest, AdmissionIsAtomicAndReturnsPrivatePages)
{
    int32_t const totalPages = mSwaPageTable->numPages();
    int32_t const pagesPerSequence = mManager->privatePagesPerSequence();
    EXPECT_EQ(totalPages, kMAX_BATCH * pagesPerSequence);

    EXPECT_THROW((void) mManager->beginRequest(std::vector<ResidentRef>(kMAX_BATCH + 1), mStream), std::runtime_error);
    EXPECT_EQ(mManager->freePageCount(), totalPages);

    BoundedSwaKVPageManager::RequestHandle request = begin(std::vector<int32_t>(kMAX_BATCH, 1));
    EXPECT_EQ(mManager->freePageCount(), 0);
    BoundedSwaKVPageManager::BeginRequestResult concurrent = mManager->beginRequest({ResidentRef{0, 1}}, mStream);
    EXPECT_EQ(concurrent.status, SwaKVCacheStatus::kRequestFailed);
    EXPECT_FALSE(concurrent.request.has_value());
    EXPECT_EQ(mManager->freePageCount(), 0);

    EXPECT_EQ(mManager->finish(request), SwaKVCacheStatus::kOk);
    EXPECT_EQ(mManager->freePageCount(), totalPages);

    {
        BoundedSwaKVPageManager::RequestHandle abandoned = begin({kTOKENS_PER_PAGE + 1});
        ASSERT_EQ(mManager->preparePrefill(abandoned, {kTOKENS_PER_PAGE + 1}), SwaKVCacheStatus::kOk);
    }
    EXPECT_EQ(mManager->freePageCount(), totalPages);
}

TEST_F(BoundedSwaKVPageManagerTest, PrefillRetainsAbsoluteSparseWindowAcrossPageGeometries)
{
    constexpr int32_t kINPUT_LENGTH{3 * kTOKENS_PER_PAGE + 1};
    std::vector<int32_t> const windowSizes{64, kTOKENS_PER_PAGE, 2 * kTOKENS_PER_PAGE, kDEFAULT_WINDOW_SIZE};
    for (int32_t const windowSize : windowSizes)
    {
        SCOPED_TRACE(windowSize);
        releaseResources();
        initialize(windowSize);

        BoundedSwaKVPageManager::RequestHandle request = begin({kINPUT_LENGTH});
        ASSERT_EQ(mManager->preparePrefill(request, {kINPUT_LENGTH}), SwaKVCacheStatus::kOk);
        ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);

        int32_t const retainedBegin = retainedPageBegin(kINPUT_LENGTH, windowSize);
        int32_t const retainedEnd = (kINPUT_LENGTH + kTOKENS_PER_PAGE - 1) / kTOKENS_PER_PAGE;
        std::vector<int32_t> expectedPages(static_cast<size_t>(retainedEnd - retainedBegin));
        std::iota(expectedPages.begin(), expectedPages.end(), retainedBegin);
        EXPECT_EQ(mappedLogicalPages(*mSwaPageTable, 0), expectedPages);

        SwaKVCacheState const& staged = mManager->state(request, 0);
        EXPECT_EQ(staged.exactResidentTokenCount, 0);
        EXPECT_EQ(staged.pendingEndpoint, std::optional<int32_t>{kINPUT_LENGTH});
        EXPECT_EQ(staged.retainedLogicalPageBegin, retainedBegin);
        EXPECT_EQ(staged.retainedLogicalPageEnd, retainedEnd);
        EXPECT_EQ(staged.pageBindings.size(), expectedPages.size());
        EXPECT_EQ(mSwaPageTable->lastUploadEntryCount(), 2 * expectedPages.size());

        ASSERT_EQ(mManager->completePrefill(request), SwaKVCacheStatus::kOk);
        EXPECT_EQ(mManager->state(request, 0).exactResidentTokenCount, kINPUT_LENGTH);
        EXPECT_FALSE(mManager->state(request, 0).pendingEndpoint.has_value());
        EXPECT_EQ(mManager->finish(request), SwaKVCacheStatus::kOk);
        EXPECT_EQ(mManager->freePageCount(), mSwaPageTable->numPages());
    }
}

TEST_F(BoundedSwaKVPageManagerTest, DecodeRotationUsesConstantDirtyPatchesAndRecyclesPages)
{
    constexpr int32_t kINPUT_LENGTH{3 * kTOKENS_PER_PAGE};
    constexpr int32_t kDECODE_STEPS{2 * kDEFAULT_WINDOW_SIZE + 1};
    BoundedSwaKVPageManager::RequestHandle request = begin({kINPUT_LENGTH});
    completePrefill(request, {kINPUT_LENGTH});
    ASSERT_EQ(mappedLogicalPages(*mSwaPageTable, 0), std::vector<int32_t>({0, 1, 2}));
    PageId const firstStalePage = mSwaPageTable->hostRow(0)[0];
    std::optional<PageId> recycledPage;

    for (int32_t step = 0; step < kDECODE_STEPS; ++step)
    {
        int32_t const nextEndpoint = kINPUT_LENGTH + step + 1;
        ASSERT_EQ(mManager->prepareDecodeStep(request), SwaKVCacheStatus::kOk);
        SwaKVCacheState const& staged = mManager->state(request, 0);
        EXPECT_EQ(staged.pendingEndpoint, std::optional<int32_t>{nextEndpoint});
        EXPECT_LE(staged.newPageBindings.size(), 1U);
        EXPECT_LE(staged.pendingRetireBindings.size(), 1U);
        EXPECT_LE(mSwaPageTable->lastUploadEntryCount(), 4U);
        EXPECT_LE(mSwaPageTable->lastUploadRangeCount(), 4U);
        if (!staged.newPageBindings.empty() && staged.newPageBindings.front().logicalPage == 4)
        {
            recycledPage = staged.newPageBindings.front().page;
        }

        ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
        ASSERT_EQ(mManager->completeDecodeStep(request), SwaKVCacheStatus::kOk);
        SwaKVCacheState const& completed = mManager->state(request, 0);
        EXPECT_EQ(completed.exactResidentTokenCount, nextEndpoint);
        EXPECT_FALSE(completed.pendingEndpoint.has_value());
        EXPECT_LE(completed.pageBindings.size(),
            static_cast<size_t>(computeSwaMaxRetainedPages(mWindowSize, kTOKENS_PER_PAGE)));
    }

    ASSERT_TRUE(recycledPage.has_value());
    EXPECT_EQ(*recycledPage, firstStalePage);
    EXPECT_GT(mManager->state(request, 0).exactResidentTokenCount, kINPUT_LENGTH + 2 * mWindowSize);
    EXPECT_EQ(mManager->finish(request), SwaKVCacheStatus::kOk);
}

// Given a resident sequence whose next decode step writes several tokens (the pending run a jump-forward left)
// When the decode step is prepared with that per-slot count
// Then the window endpoint advances by exactly that many tokens in one step, a page boundary inside the run is
//      mapped, and the next one-token step continues from there
TEST_F(BoundedSwaKVPageManagerTest, DecodeStepAdvancesEachSlotByItsPendingTokenCount)
{
    constexpr int32_t kINPUT_LENGTH{kTOKENS_PER_PAGE - 2};
    constexpr int32_t kPENDING{5}; // crosses the end of page 0
    BoundedSwaKVPageManager::RequestHandle request = begin({kINPUT_LENGTH, kINPUT_LENGTH});
    completePrefill(request, {kINPUT_LENGTH, kINPUT_LENGTH});

    std::vector<int32_t> const advances{kPENDING, 1};
    ASSERT_EQ(mManager->prepareDecodeStep(request, {}, &advances), SwaKVCacheStatus::kOk);
    EXPECT_EQ(mManager->state(request, 0).pendingEndpoint, std::optional<int32_t>{kINPUT_LENGTH + kPENDING});
    EXPECT_EQ(mManager->state(request, 1).pendingEndpoint, std::optional<int32_t>{kINPUT_LENGTH + 1});
    ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
    ASSERT_EQ(mManager->completeDecodeStep(request), SwaKVCacheStatus::kOk);
    EXPECT_EQ(mManager->state(request, 0).exactResidentTokenCount, kINPUT_LENGTH + kPENDING);
    EXPECT_EQ(mManager->state(request, 1).exactResidentTokenCount, kINPUT_LENGTH + 1);
    EXPECT_EQ(mappedLogicalPages(*mSwaPageTable, 0), std::vector<int32_t>({0, 1}))
        << "the run reached into page 1, which must be mapped for the write";
    EXPECT_EQ(mappedLogicalPages(*mSwaPageTable, 1), std::vector<int32_t>({0}));

    ASSERT_EQ(mManager->prepareDecodeStep(request), SwaKVCacheStatus::kOk);
    EXPECT_EQ(mManager->state(request, 0).pendingEndpoint, std::optional<int32_t>{kINPUT_LENGTH + kPENDING + 1});
    ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
    ASSERT_EQ(mManager->completeDecodeStep(request), SwaKVCacheStatus::kOk);
    EXPECT_EQ(mManager->finish(request), SwaKVCacheStatus::kOk);
}

TEST_F(BoundedSwaKVPageManagerTest, PartialAcceptancePreservesPayloadAcrossPageRecycling)
{
    // Given distinct resident K/V and proposals crossing a page boundary, when only a prefix is accepted and the
    // window advances, then retained and accepted bytes survive, rejected-only pages are reclaimed, and reuse is safe.
    releaseResources();
    initialize(/*windowSize=*/512, {}, false, /*maxAppendTokens=*/4, /*publicationLag=*/1);
    std::vector<int32_t> const inputLengths{1023, 1022};
    auto request = begin(inputLengths);
    completePrefill(request, inputLengths);
    std::vector<std::unordered_map<PageId, int32_t>> pageHistory(2);
    std::vector<bool> recycled(2, false);
    auto recordMappings = [&] {
        for (int32_t slot = 0; slot < 2; ++slot)
        {
            for (int32_t logical : mappedLogicalPages(*mSwaPageTable, slot))
            {
                PageId const page = mSwaPageTable->hostRow(slot)[logical];
                auto const previous = pageHistory[slot].find(page);
                if (previous != pageHistory[slot].end() && previous->second != logical)
                {
                    recycled[slot] = true;
                }
                pageHistory[slot][page] = logical;
            }
        }
    };
    recordMappings();
    for (int32_t slot = 0; slot < 2; ++slot)
    {
        writeTokens(slot, 256, inputLengths[slot], 1000 + slot * 5000);
    }

    ASSERT_EQ(mManager->prepareDecodeStep(request, 4), SwaKVCacheStatus::kOk);
    recordMappings();
    for (int32_t slot = 0; slot < 2; ++slot)
    {
        writeTokens(slot, inputLengths[slot], inputLengths[slot] + 4, 16000 + slot * 5000);
    }
    ASSERT_EQ(mManager->completeDecodeStep(request, {{1024, 1023}, {1025, 1025}}), SwaKVCacheStatus::kOk);
    EXPECT_EQ(mappedLogicalPages(*mSwaPageTable, 0), (std::vector<int32_t>{2, 3, 4, 5, 6, 7}));
    EXPECT_EQ(mappedLogicalPages(*mSwaPageTable, 1), (std::vector<int32_t>{3, 4, 5, 6, 7, 8}));

    std::vector<int32_t> endpoints{1024, 1025};
    for (int32_t round = 0; round < 96; ++round)
    {
        ASSERT_EQ(mManager->prepareDecodeStep(request, 4), SwaKVCacheStatus::kOk);
        recordMappings();
        for (int32_t slot = 0; slot < 2; ++slot)
        {
            writeTokens(slot, endpoints[slot], endpoints[slot] + 4, 30000 + slot * 5000);
            endpoints[slot] += 4;
        }
        ASSERT_EQ(
            mManager->completeDecodeStep(request, {{endpoints[0], endpoints[0] - 1}, {endpoints[1], endpoints[1] - 1}}),
            SwaKVCacheStatus::kOk);
    }
    for (int32_t slot = 0; slot < 2; ++slot)
    {
        EXPECT_TRUE(recycled[slot]);
        auto expected = tokenMarkers(896, inputLengths[slot], 1000 + slot * 5000);
        auto const accepted = tokenMarkers(inputLengths[slot], 1024 + slot, 16000 + slot * 5000);
        auto const subsequent = tokenMarkers(1024 + slot, endpoints[slot], 30000 + slot * 5000);
        expected.insert(expected.end(), accepted.begin(), accepted.end());
        expected.insert(expected.end(), subsequent.begin(), subsequent.end());
        EXPECT_EQ(readTokens(slot, 896, endpoints[slot]), expected);
    }
    EXPECT_EQ(mManager->finish(request), SwaKVCacheStatus::kOk);
}

TEST_F(BoundedSwaKVPageManagerTest, ManagedCompletionPreservesLaggingAndFinishedRows)
{
    // Given rows with a lookahead, a lagging common frontier, and an already finished row, when managed speculative
    // completion crosses a page boundary, then needed K/V survives and the finished row never advances.
    releaseResources();
    initialize(/*windowSize=*/512, {}, false, /*maxAppendTokens=*/4, /*publicationLag=*/1);
    DecodingInferenceContext context;
    context.stream = mStream;
    context.activeBatchSize = 3;
    context.rawBatchedInputIds.assign(3, std::vector<int32_t>(1023, 7));
    context.residentRefs = {{2, 1}, {0, 1}, {1, 1}};
    context.finishedStates = {0, 0, 1};
    context.currentGenerateLengths = {1, 1, 1};
    context.pendingTokens = {1, 1, 1};
    context.committedLengths = {1023, 1023, 1023};
    DecodingKvHeadroom const headroom{4, 0};
    auto request = ManagedKVCacheRequest::begin(nullptr, mManager.get(), LLMGenerationRequest{}, context,
        /*speculativeRequest=*/true, headroom, DecodingTokenStateContract::kCommittedPlusLookahead,
        ContextCacheCommitPolicy::kIncludingGeneratedTokens);
    ASSERT_TRUE(request.has_value());
    ASSERT_TRUE(request->prepareSwaPrefill({1023, 1023, 1023}));
    for (int32_t row = 0; row < 3; ++row)
    {
        writeTokens(context.residentRefs[row].slot, 256, 1023, 1000 + row * 5000);
    }
    ASSERT_TRUE(request->completePrefill(context, {}));
    ASSERT_TRUE(request->prepareDecodeStep(context, headroom, headroom));
    for (int32_t row = 0; row < 3; ++row)
    {
        writeTokens(context.residentRefs[row].slot, 1023, 1027, 16000 + row * 5000);
    }
    context.committedLengths = {1024, 1024, 1027};
    context.currentGenerateLengths = {1, 2, 4};
    ASSERT_TRUE(request->completeDecodeStep(context, {1024, 1023, 1023}));
    for (int32_t row = 0; row < 3; ++row)
    {
        EXPECT_EQ(mappedLogicalPages(*mSwaPageTable, context.residentRefs[row].slot),
            (std::vector<int32_t>{2, 3, 4, 5, 6, 7}));
    }

    ASSERT_TRUE(request->prepareDecodeStep(context, headroom, headroom));
    for (int32_t row = 0; row < 2; ++row)
    {
        writeTokens(context.residentRefs[row].slot, 1024, 1028, 30000 + row * 5000);
    }
    context.committedLengths = {1026, 1025, 1027};
    context.currentGenerateLengths = {4, 3, 8};
    ASSERT_TRUE(request->completeDecodeStep(context, {}));
    for (int32_t row = 0; row < 3; ++row)
    {
        int32_t const slot = context.residentRefs[row].slot;
        auto expected = tokenMarkers(384, 1023, 1000 + row * 5000);
        int32_t const endpoint = row < 2 ? context.committedLengths[row] : 1023;
        if (row < 2)
        {
            auto const accepted = tokenMarkers(1023, 1024, 16000 + row * 5000);
            auto const subsequent = tokenMarkers(1024, endpoint, 30000 + row * 5000);
            expected.insert(expected.end(), accepted.begin(), accepted.end());
            expected.insert(expected.end(), subsequent.begin(), subsequent.end());
        }
        EXPECT_EQ(readTokens(slot, 384, endpoint), expected);
        EXPECT_EQ(mappedLogicalPages(*mSwaPageTable, slot),
            row < 2 ? (std::vector<int32_t>{3, 4, 5, 6, 7, 8}) : (std::vector<int32_t>{2, 3, 4, 5, 6, 7}));
    }
    EXPECT_TRUE(request->finish());
}

TEST_F(BoundedSwaKVPageManagerTest, SeededReplayReplacesAndRetiresSharedPagesAfterCompletion)
{
    releaseResources();
    initialize(kDEFAULT_WINDOW_SIZE, {}, /*externalPageOwnership=*/true);

    SwaKVCacheState seed;
    seed.resident = ResidentRef{0, 1};
    seed.pageSizeTokens = kTOKENS_PER_PAGE;
    seed.windowSizeTokens = kDEFAULT_WINDOW_SIZE;
    seed.exactResidentTokenCount = 2 * kTOKENS_PER_PAGE;
    seed.retainedLogicalPageBegin = 0;
    seed.retainedLogicalPageEnd = 2;
    seed.pageBindings = {{0, 7}, {1, 2}};
    seed.retentionMode = SwaRetentionMode::kFullInputRewind;
    std::unordered_set<PageId> sharedPages{7, 2};
    size_t const reservationSize = static_cast<size_t>(mManager->privatePagesPerSequence() - 1);
    for (PageId page = 0; seed.pageBindings.size() + seed.reservedPages.size() < reservationSize; ++page)
    {
        if (sharedPages.find(page) == sharedPages.end())
        {
            seed.reservedPages.push_back(page);
        }
    }

    std::vector<PageId> releasedPages;
    PageId nextReplacement = 8;
    BoundedSwaKVPageManager::ExternalPageLifecycle lifecycle{[&](int32_t slot, PageId page) {
                                                                 EXPECT_EQ(slot, 0);
                                                                 return sharedPages.find(page) != sharedPages.end();
                                                             },
        [&](int32_t slot, PageId page) {
            EXPECT_EQ(slot, 0);
            EXPECT_EQ(sharedPages.erase(page), 1U);
            releasedPages.push_back(page);
            EXPECT_LT(nextReplacement, mSwaPageTable->numPages());
            return nextReplacement++;
        }};
    BoundedSwaKVPageManager::BeginRequestResult admitted = mManager->beginRequest({std::move(seed)}, mStream);
    ASSERT_EQ(admitted.status, SwaKVCacheStatus::kOk);
    ASSERT_TRUE(admitted.request.has_value());
    BoundedSwaKVPageManager::RequestHandle request = std::move(*admitted.request);

    ASSERT_EQ(mManager->preparePrefill(request, {3 * kTOKENS_PER_PAGE}, lifecycle), SwaKVCacheStatus::kOk);
    ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
    ASSERT_EQ(mManager->completePrefill(request, lifecycle), SwaKVCacheStatus::kOk);
    ASSERT_EQ(mappedLogicalPages(*mSwaPageTable, 0), std::vector<int32_t>({0, 1, 2}));
    EXPECT_EQ(mSwaPageTable->hostRow(0)[0], 7);
    EXPECT_EQ(mSwaPageTable->hostRow(0)[1], 2);
    EXPECT_EQ(mManager->state(request, 0).retentionMode, SwaRetentionMode::kLive);

    for (int32_t step = 0; step < 2 * kTOKENS_PER_PAGE; ++step)
    {
        ASSERT_EQ(mManager->prepareDecodeStep(request, lifecycle), SwaKVCacheStatus::kOk);
        EXPECT_LE(mSwaPageTable->lastUploadEntryCount(), 4U);
        EXPECT_LE(mSwaPageTable->lastUploadRangeCount(), 4U);
        ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
        ASSERT_EQ(mManager->completeDecodeStep(request, lifecycle), SwaKVCacheStatus::kOk);
        EXPECT_EQ(mManager->state(request, 0).pageBindings.size() + mManager->state(request, 0).reservedPages.size(),
            reservationSize);
    }

    EXPECT_EQ(releasedPages, std::vector<PageId>({7, 2}));
    EXPECT_TRUE(sharedPages.empty());
    EXPECT_EQ(mManager->state(request, 0).exactResidentTokenCount, 5 * kTOKENS_PER_PAGE);
    EXPECT_EQ(mManager->finish(request), SwaKVCacheStatus::kOk);
}

TEST_F(BoundedSwaKVPageManagerTest, FailedSecondExternalReplacementLeavesRequestCleanupSafe)
{
    releaseResources();
    initialize(kDEFAULT_WINDOW_SIZE, {}, /*externalPageOwnership=*/true);

    SwaKVCacheState seed;
    seed.resident = ResidentRef{0, 1};
    seed.pageSizeTokens = kTOKENS_PER_PAGE;
    seed.windowSizeTokens = kDEFAULT_WINDOW_SIZE;
    seed.exactResidentTokenCount = 3 * kTOKENS_PER_PAGE;
    seed.retainedLogicalPageBegin = 0;
    seed.retainedLogicalPageEnd = 3;
    seed.pageBindings = {{0, 0}, {1, 1}, {2, 2}};
    seed.reservedPages = {3, 4, 5, 6, 7, 8};
    seed.retentionMode = SwaRetentionMode::kLive;

    int32_t replacementCalls{};
    BoundedSwaKVPageManager::ExternalPageLifecycle lifecycle{[](int32_t slot, PageId page) {
                                                                 EXPECT_EQ(slot, 0);
                                                                 EXPECT_GE(page, 0);
                                                                 EXPECT_LE(page, 2);
                                                                 return true;
                                                             },
        [&](int32_t slot, PageId page) -> PageId {
            EXPECT_EQ(slot, 0);
            EXPECT_EQ(page, replacementCalls);
            ++replacementCalls;
            if (replacementCalls == 2)
            {
                throw std::runtime_error("injected second SWA replacement failure");
            }
            return 9;
        }};
    BoundedSwaKVPageManager::BeginRequestResult admitted = mManager->beginRequest({std::move(seed)}, mStream);
    ASSERT_EQ(admitted.status, SwaKVCacheStatus::kOk);
    ASSERT_TRUE(admitted.request.has_value());
    BoundedSwaKVPageManager::RequestHandle request = std::move(*admitted.request);

    constexpr int32_t kNEXT_ENDPOINT = 7 * kTOKENS_PER_PAGE;
    ASSERT_EQ(mManager->preparePrefill(request, {kNEXT_ENDPOINT}, lifecycle), SwaKVCacheStatus::kOk);
    ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
    EXPECT_THROW(mManager->completePrefill(request, lifecycle), std::runtime_error);
    EXPECT_EQ(replacementCalls, 2);

    EXPECT_EQ(mManager->finish(request), SwaKVCacheStatus::kOk);
    EXPECT_FALSE(request.valid());
}

TEST_F(BoundedSwaKVPageManagerTest, CompactionPreservesResidentRowsAndReleasesDroppedState)
{
    std::vector<int32_t> const inputLengths{3 * kTOKENS_PER_PAGE, 3 * kTOKENS_PER_PAGE + 1, 3 * kTOKENS_PER_PAGE + 2};
    BoundedSwaKVPageManager::RequestHandle request = begin(inputLengths);
    completePrefill(request, inputLengths);

    int32_t const rowWidth = mSwaPageTable->maxPagesPerSeq();
    std::vector<int32_t> const oldBaseRow0(mBasePageTable->hostRow(0), mBasePageTable->hostRow(0) + rowWidth);
    std::vector<int32_t> const oldBaseRow2(mBasePageTable->hostRow(2), mBasePageTable->hostRow(2) + rowWidth);
    std::vector<int32_t> const oldRow0(mSwaPageTable->hostRow(0), mSwaPageTable->hostRow(0) + rowWidth);
    std::vector<int32_t> const oldRow1(mSwaPageTable->hostRow(1), mSwaPageTable->hostRow(1) + rowWidth);
    std::vector<int32_t> const oldRow2(mSwaPageTable->hostRow(2), mSwaPageTable->hostRow(2) + rowWidth);
    Tensor& recurrent = mCache->getRecurrentState(/*absLayerIdx=*/2);
    Tensor& convolution = mCache->getConvState(/*absLayerIdx=*/2);
    size_t const recurrentSlotBytes = static_cast<size_t>(recurrent.getShape().volume() / kMAX_BATCH) * sizeof(half);
    size_t const convolutionSlotBytes
        = static_cast<size_t>(convolution.getShape().volume() / kMAX_BATCH) * sizeof(half);
    for (int32_t slot = 0; slot < kMAX_BATCH; ++slot)
    {
        EXPECT_EQ(cudaMemsetAsync(static_cast<uint8_t*>(recurrent.rawPointer()) + slot * recurrentSlotBytes,
                      0x11 * (slot + 1), recurrentSlotBytes, mStream),
            cudaSuccess);
        EXPECT_EQ(cudaMemsetAsync(static_cast<uint8_t*>(convolution.rawPointer()) + slot * convolutionSlotBytes,
                      0x11 * (slot + 1), convolutionSlotBytes, mStream),
            cudaSuccess);
    }
    std::vector<uint8_t> const recurrent0 = copyResidentBytes(recurrent, 0, mStream);
    std::vector<uint8_t> const recurrent2 = copyResidentBytes(recurrent, 2, mStream);
    std::vector<uint8_t> const convolution0 = copyResidentBytes(convolution, 0, mStream);
    std::vector<uint8_t> const convolution2 = copyResidentBytes(convolution, 2, mStream);
    Tensor deviceMapping({kMAX_BATCH}, rt::DeviceType::kGPU, DataType::kINT32, "swaManagerTestBatchMapping");

    ASSERT_EQ(mManager->beginBatchCompaction(request, {0, -1, 1}, 2, deviceMapping), SwaKVCacheStatus::kOk);
    ASSERT_EQ(mManager->compactBatch(request), SwaKVCacheStatus::kOk);

    EXPECT_TRUE(std::equal(oldRow0.begin(), oldRow0.end(), mSwaPageTable->hostRow(0)));
    EXPECT_TRUE(std::equal(oldRow2.begin(), oldRow2.end(), mSwaPageTable->hostRow(2)));
    EXPECT_TRUE(std::equal(oldBaseRow0.begin(), oldBaseRow0.end(), mBasePageTable->hostRow(0)));
    EXPECT_TRUE(std::equal(oldBaseRow2.begin(), oldBaseRow2.end(), mBasePageTable->hostRow(2)));
    EXPECT_TRUE(std::all_of(mBasePageTable->hostRow(1), mBasePageTable->hostRow(1) + rowWidth,
        [](int32_t page) { return page == kUNUSED_PAGE_ENTRY; }));
    EXPECT_TRUE(std::all_of(mSwaPageTable->hostRow(1), mSwaPageTable->hostRow(1) + rowWidth,
        [](int32_t page) { return page == kUNUSED_PAGE_ENTRY; }));
    EXPECT_FALSE(std::equal(oldRow1.begin(), oldRow1.end(), mSwaPageTable->hostRow(2)));
    EXPECT_EQ(mManager->state(request, 0).exactResidentTokenCount, inputLengths[0]);
    EXPECT_EQ(mManager->state(request, 1).exactResidentTokenCount, inputLengths[2]);
    EXPECT_EQ(mManager->state(request, 0).resident.slot, 0);
    EXPECT_EQ(mManager->state(request, 1).resident.slot, 2);
    EXPECT_EQ(copyResidentBytes(recurrent, 0, mStream), recurrent0);
    EXPECT_EQ(copyResidentBytes(recurrent, 2, mStream), recurrent2);
    EXPECT_EQ(copyResidentBytes(convolution, 0, mStream), convolution0);
    EXPECT_EQ(copyResidentBytes(convolution, 2, mStream), convolution2);
    EXPECT_EQ(copyResidentBytes(recurrent, 1, mStream), std::vector<uint8_t>(recurrentSlotBytes, 0));
    EXPECT_EQ(copyResidentBytes(convolution, 1, mStream), std::vector<uint8_t>(convolutionSlotBytes, 0));
    EXPECT_EQ(mManager->freePageCount(), mManager->privatePagesPerSequence());

    ASSERT_EQ(mManager->prepareDecodeStep(request), SwaKVCacheStatus::kOk);
    ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
    ASSERT_EQ(mManager->completeDecodeStep(request), SwaKVCacheStatus::kOk);
    EXPECT_EQ(mManager->state(request, 0).exactResidentTokenCount, inputLengths[0] + 1);
    EXPECT_EQ(mManager->state(request, 1).exactResidentTokenCount, inputLengths[2] + 1);
    EXPECT_EQ(mappedLogicalPages(*mSwaPageTable, 0), std::vector<int32_t>({0, 1, 2, 3}));
    EXPECT_EQ(mappedLogicalPages(*mSwaPageTable, 2), std::vector<int32_t>({0, 1, 2, 3}));

    int32_t const reuseEndpoint = 5 * kTOKENS_PER_PAGE + 1;
    while (mManager->state(request, 1).exactResidentTokenCount < reuseEndpoint)
    {
        ASSERT_EQ(mManager->prepareDecodeStep(request), SwaKVCacheStatus::kOk);
        ASSERT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
        ASSERT_EQ(mManager->completeDecodeStep(request), SwaKVCacheStatus::kOk);
    }
    EXPECT_TRUE(std::all_of(mSwaPageTable->hostRow(1), mSwaPageTable->hostRow(1) + rowWidth,
        [](int32_t page) { return page == kUNUSED_PAGE_ENTRY; }));
    EXPECT_EQ(mappedLogicalPages(*mSwaPageTable, 2), std::vector<int32_t>({2, 3, 4, 5}));

    EXPECT_EQ(mManager->finish(request), SwaKVCacheStatus::kOk);
    EXPECT_EQ(mManager->freePageCount(), mSwaPageTable->numPages());
}

TEST_F(BoundedSwaKVPageManagerTest, FailedSynchronizationQuarantinesPagesUntilShutdown)
{
    releaseResources();
    int32_t synchronizeCalls{};
    initialize(kDEFAULT_WINDOW_SIZE, [&](cudaStream_t stream) {
        ++synchronizeCalls;
        return synchronizeCalls == 1 ? cudaErrorUnknown : cudaStreamSynchronize(stream);
    });
    int32_t const totalPages = mSwaPageTable->numPages();
    {
        BoundedSwaKVPageManager::RequestHandle request = begin({3 * kTOKENS_PER_PAGE + 1});
        ASSERT_EQ(mManager->preparePrefill(request, {3 * kTOKENS_PER_PAGE + 1}), SwaKVCacheStatus::kOk);
    }

    EXPECT_EQ(synchronizeCalls, 1);
    EXPECT_LT(mManager->freePageCount(), totalPages);
    BoundedSwaKVPageManager::BeginRequestResult poisoned = mManager->beginRequest({ResidentRef{0, 1}}, mStream);
    EXPECT_EQ(poisoned.status, SwaKVCacheStatus::kPoisoned);
    EXPECT_FALSE(poisoned.request.has_value());
    EXPECT_EQ(mManager->shutdown(), SwaKVCacheStatus::kOk);
    EXPECT_EQ(synchronizeCalls, 2);
    EXPECT_EQ(mManager->freePageCount(), totalPages);
    EXPECT_EQ(cudaStreamSynchronize(mStream), cudaSuccess);
}

TEST_F(BoundedSwaKVPageManagerTest, FailedCompactionSynchronizationQuarantinesDroppedPages)
{
    releaseResources();
    int32_t synchronizeCalls{};
    initialize(kDEFAULT_WINDOW_SIZE, [&](cudaStream_t stream) {
        ++synchronizeCalls;
        return synchronizeCalls == 1 ? cudaErrorUnknown : cudaStreamSynchronize(stream);
    });
    int32_t const totalPages = mSwaPageTable->numPages();
    std::vector<int32_t> const inputLengths{3 * kTOKENS_PER_PAGE, 3 * kTOKENS_PER_PAGE + 1};
    BoundedSwaKVPageManager::RequestHandle request = begin(inputLengths);
    completePrefill(request, inputLengths);
    Tensor deviceMapping({2}, rt::DeviceType::kGPU, DataType::kINT32, "swaManagerFailedCompactionMapping");

    ASSERT_EQ(mManager->beginBatchCompaction(request, {0, -1}, 1, deviceMapping), SwaKVCacheStatus::kOk);
    EXPECT_EQ(mManager->compactBatch(request), SwaKVCacheStatus::kPoisoned);
    EXPECT_FALSE(request.valid());
    EXPECT_LT(mManager->freePageCount(), totalPages);
    EXPECT_EQ(mManager->shutdown(), SwaKVCacheStatus::kOk);
    EXPECT_EQ(synchronizeCalls, 2);
    EXPECT_EQ(mManager->freePageCount(), totalPages);
}

} // namespace
