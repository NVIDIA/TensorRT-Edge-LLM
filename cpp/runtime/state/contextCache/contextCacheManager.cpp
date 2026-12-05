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

#include "runtime/state/contextCache/contextCacheManager.h"

#include "common/checkMacros.h"
#include "common/logger.h"

#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iterator>
#include <limits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trt_edgellm
{
namespace rt
{
namespace
{

int32_t validateManagerConfiguration(int32_t pageSize, ResourceDemand const& capacities, int32_t maxRecords)
{
    ELLM_CHECK(pageSize > 0, "Context cache page size must be positive");
    ELLM_CHECK(capacities.isNonNegative(), "Context cache resource capacities must be non-negative");
    ELLM_CHECK(maxRecords >= 0, "Context cache maximum record count must be non-negative");
    return pageSize;
}

std::optional<SwaCacheConfig> validateSwaConfiguration(
    int32_t pageSize, ResourceDemand const& capacities, std::optional<SwaCacheConfig> const& swaConfig)
{
    if (!swaConfig.has_value())
    {
        ELLM_CHECK(capacities.swaKvPages == 0, "SWA page capacity requires an SWA cache configuration");
        return std::nullopt;
    }
    ELLM_CHECK(swaConfig->windowSizeTokens > 0, "Context cache SWA window size must be positive");
    ELLM_CHECK(swaConfig->replacementPageCount > 0, "Context cache SWA replacement-page reservation must be positive");
    int64_t const privatePages = computeSwaPrivatePagesPerSlot(
        swaConfig->windowSizeTokens, pageSize, swaConfig->replacementPageCount, swaConfig->publicationLag);
    ELLM_CHECK(privatePages <= std::numeric_limits<int32_t>::max(),
        "Context cache SWA private-page reservation exceeds int32 range");
    ELLM_CHECK(
        capacities.swaKvPages >= privatePages, "Context cache SWA pool cannot admit one complete bounded reservation");
    return swaConfig;
}

struct SwaRetainedRange
{
    int32_t begin{};
    int32_t end{};
};

SwaRetainedRange activeSwaRange(int32_t endpoint, int32_t pageSize, int32_t windowSize) noexcept
{
    int64_t const retainedEnd = (static_cast<int64_t>(endpoint) + pageSize - 1) / pageSize;
    int64_t const windowStart = std::max<int64_t>(0, static_cast<int64_t>(endpoint) - windowSize);
    return SwaRetainedRange{static_cast<int32_t>(windowStart / pageSize), static_cast<int32_t>(retainedEnd)};
}

SwaRetainedRange retainedSwaRange(
    int32_t endpoint, int32_t pageSize, int32_t windowSize, SwaRetentionMode mode) noexcept
{
    SwaRetainedRange const active = activeSwaRange(endpoint, pageSize, windowSize);
    if (mode == SwaRetentionMode::kFullInputRewind)
    {
        return active;
    }
    int32_t const publishableEndpoint = endpoint - endpoint % pageSize;
    SwaRetainedRange const publishable = activeSwaRange(publishableEndpoint, pageSize, windowSize);
    return SwaRetainedRange{std::max(0, publishable.begin - kSWA_REPLAY_HALO_PAGES), active.end};
}

SwaWindowState makeEmptySwaWindowState(int32_t pageSize, SwaCacheConfig const& config)
{
    SwaWindowState state;
    state.pageSizeTokens = pageSize;
    state.windowSizeTokens = config.windowSizeTokens;
    return state;
}

bool hasBasicSwaWindowShape(SwaWindowState const& state, int32_t pageSize, SwaCacheConfig const& config,
    bool allowPublicationHistory = false) noexcept
{
    if (state.pageSizeTokens != pageSize || state.windowSizeTokens != config.windowSizeTokens
        || state.exactResidentTokenCount < 0 || state.retainedLogicalPageBegin < 0
        || state.retainedLogicalPageEnd < state.retainedLogicalPageBegin
        || (state.retentionMode != SwaRetentionMode::kLive && state.retentionMode != SwaRetentionMode::kFullInputRewind)
        || (state.retentionMode == SwaRetentionMode::kFullInputRewind && state.exactResidentTokenCount % pageSize != 0))
    {
        return false;
    }
    SwaRetainedRange const expected
        = retainedSwaRange(state.exactResidentTokenCount, pageSize, config.windowSizeTokens, state.retentionMode);
    int32_t const earliestCommon = std::max(0, state.exactResidentTokenCount - config.publicationLag);
    auto const earliest = retainedSwaRange(earliestCommon, pageSize, config.windowSizeTokens, state.retentionMode);
    bool const validBegin = allowPublicationHistory
        ? state.retainedLogicalPageBegin >= earliest.begin && state.retainedLogicalPageBegin <= expected.begin
        : state.retainedLogicalPageBegin == expected.begin;
    if (!validBegin || state.retainedLogicalPageEnd != expected.end
        || state.pageBindings.size()
            != static_cast<size_t>(state.retainedLogicalPageEnd - state.retainedLogicalPageBegin))
    {
        return false;
    }
    for (size_t index = 0; index < state.pageBindings.size(); ++index)
    {
        SwaPageBinding const& binding = state.pageBindings[index];
        if (binding.logicalPage != state.retainedLogicalPageBegin + static_cast<int32_t>(index) || binding.page < 0)
        {
            return false;
        }
        for (size_t previous = 0; previous < index; ++previous)
        {
            if (state.pageBindings[previous].page == binding.page)
            {
                return false;
            }
        }
    }
    return true;
}

std::optional<SwaPageBinding> findSwaBinding(SwaWindowState const& state, int32_t logicalPage) noexcept
{
    if (logicalPage < state.retainedLogicalPageBegin || logicalPage >= state.retainedLogicalPageEnd)
    {
        return std::nullopt;
    }
    size_t const index = static_cast<size_t>(logicalPage - state.retainedLogicalPageBegin);
    if (index >= state.pageBindings.size() || state.pageBindings[index].logicalPage != logicalPage)
    {
        return std::nullopt;
    }
    return state.pageBindings[index];
}

std::optional<SwaWindowState> projectSwaWindowState(SwaWindowState const& source, int32_t endpoint, int32_t pageSize,
    SwaCacheConfig const& config, SwaRetentionMode mode) noexcept
{
    if (endpoint < 0 || endpoint > source.exactResidentTokenCount
        || !hasBasicSwaWindowShape(source, pageSize, config, true))
    {
        return std::nullopt;
    }

    SwaRetainedRange const retained = retainedSwaRange(endpoint, pageSize, config.windowSizeTokens, mode);
    SwaWindowState projected = makeEmptySwaWindowState(pageSize, config);
    projected.exactResidentTokenCount = endpoint;
    projected.retainedLogicalPageBegin = retained.begin;
    projected.retainedLogicalPageEnd = retained.end;
    projected.retentionMode = mode;
    for (int32_t logicalPage = retained.begin; logicalPage < retained.end; ++logicalPage)
    {
        std::optional<SwaPageBinding> const binding = findSwaBinding(source, logicalPage);
        if (!binding.has_value())
        {
            return std::nullopt;
        }
        projected.pageBindings.push_back(*binding);
    }
    return projected;
}

ReusePlan makeSwaPlan(std::vector<BlockHash> const& inputFullBlockHashes, int32_t inputTokenCount, int32_t pageSize,
    SwaCacheConfig const& config, int32_t privatePageLimit, CacheRecordStore const& records,
    ContextCacheLookupPolicy lookupPolicy, SpecReuseContract const* specContract = nullptr)
{
    ELLM_CHECK(lookupPolicy == ContextCacheLookupPolicy::kUseCache || lookupPolicy == ContextCacheLookupPolicy::kBypass,
        "Context cache SWA plan has an invalid lookup policy");
    ELLM_CHECK(inputTokenCount >= 0, "Context cache input token count must be non-negative");
    int64_t const fullInputBlockCount = static_cast<int64_t>(inputTokenCount) / pageSize;
    ELLM_CHECK(inputFullBlockHashes.size() <= static_cast<size_t>(fullInputBlockCount),
        "Context cache input has more full-block hashes than full token blocks");
    int64_t const totalInputPages = (static_cast<int64_t>(inputTokenCount) + pageSize - 1) / pageSize;
    auto makeCold = [&]() {
        ReusePlan plan;
        plan.mode = specContract == nullptr ? ReusePlanMode::kVanilla : ReusePlanMode::kSpec;
        plan.kind = inputTokenCount == 0 ? ReusePlanKind::kStandard : ReusePlanKind::kNoReusablePrefix;
        plan.demand.baseKvPages = static_cast<int32_t>(totalInputPages);
        plan.demand.draftKvPages
            = specContract != nullptr && specContract->ownsPagedSpecState ? static_cast<int32_t>(totalInputPages) : 0;
        plan.demand.swaKvPages = privatePageLimit;
        plan.swaWindowState = makeEmptySwaWindowState(pageSize, config);
        return plan;
    };
    if (inputTokenCount == 0 || lookupPolicy == ContextCacheLookupPolicy::kBypass)
    {
        return makeCold();
    }

    auto makePlan = [&](RecordId recordId, int32_t matchedBlockCount) -> std::optional<ReusePlan> {
        CacheRecord const& record = records.get(recordId);
        bool const coherentLogicalPath = record.logicalBlockHashes.size() >= static_cast<size_t>(matchedBlockCount)
            && record.basePagePath.size() == record.logicalBlockHashes.size()
            && std::equal(record.logicalBlockHashes.begin(), record.logicalBlockHashes.begin() + matchedBlockCount,
                inputFullBlockHashes.begin());
        if (!coherentLogicalPath || !record.swaWindowState.has_value()
            || !hasBasicSwaWindowShape(*record.swaWindowState, pageSize, config))
        {
            return std::nullopt;
        }
        if (specContract != nullptr && specContract->ownsPagedSpecState
            && (!record.specState.has_value() || record.specState->pagePath.size() != record.basePagePath.size()))
        {
            return std::nullopt;
        }

        int32_t const matchedTokenLength = matchedBlockCount * pageSize;
        if (record.swaWindowState->exactResidentTokenCount
            != static_cast<int64_t>(record.logicalBlockHashes.size()) * pageSize)
        {
            return std::nullopt;
        }
        bool const fullInputMatch
            = inputTokenCount % pageSize == 0 && static_cast<int64_t>(matchedBlockCount) == totalInputPages;
        int32_t const replayPageCount = specContract == nullptr ? 0 : replayPages(*specContract, pageSize);
        int32_t const rewindPages = std::max(replayPageCount, static_cast<int32_t>(fullInputMatch));
        if (rewindPages > matchedBlockCount)
        {
            return std::nullopt;
        }
        int32_t const reuseBlockCount = matchedBlockCount - rewindPages;
        int32_t const reuseTokenLength = reuseBlockCount * pageSize;
        SwaRetentionMode const retentionMode
            = fullInputMatch ? SwaRetentionMode::kFullInputRewind : SwaRetentionMode::kLive;
        std::optional<SwaWindowState> projected
            = projectSwaWindowState(*record.swaWindowState, reuseTokenLength, pageSize, config, retentionMode);
        if (!projected.has_value())
        {
            return std::nullopt;
        }

        ReusePlan plan;
        plan.mode = specContract == nullptr ? ReusePlanMode::kVanilla : ReusePlanMode::kSpec;
        plan.matchedTokenLength = matchedTokenLength;
        plan.reuseTokenLength = reuseTokenLength;
        plan.matchedBlockHashes.assign(
            inputFullBlockHashes.begin(), inputFullBlockHashes.begin() + static_cast<std::ptrdiff_t>(reuseBlockCount));
        plan.basePageBindings.assign(
            record.basePagePath.begin(), record.basePagePath.begin() + static_cast<std::ptrdiff_t>(reuseBlockCount));
        if (specContract != nullptr && specContract->ownsPagedSpecState)
        {
            plan.specPageBindings.assign(record.specState->pagePath.begin(),
                record.specState->pagePath.begin() + static_cast<std::ptrdiff_t>(reuseBlockCount));
            if (reuseBlockCount > 0)
            {
                plan.specRecord = recordId;
            }
            plan.demand.draftKvPages = static_cast<int32_t>(totalInputPages - reuseBlockCount);
        }
        if (replayPageCount > 0 && reuseBlockCount > 0)
        {
            plan.specReplayMode = SpecReplayMode::kFullPage;
            plan.specReplayDependency = SpecReplayDependency{
                matchedBlockCount, inputFullBlockHashes[static_cast<size_t>(matchedBlockCount - 1)]};
        }
        plan.swaWindowState = std::move(projected);
        if (!plan.swaWindowState->pageBindings.empty())
        {
            plan.swaRecord = recordId;
        }
        ELLM_CHECK(plan.swaWindowState->pageBindings.size() <= static_cast<size_t>(privatePageLimit),
            "Context cache SWA record exceeds the private admission bound");
        plan.demand.baseKvPages = static_cast<int32_t>(totalInputPages - reuseBlockCount);
        plan.demand.swaKvPages = privatePageLimit - static_cast<int32_t>(plan.swaWindowState->pageBindings.size())
            - swaReservationPageCredit(retentionMode);
        plan.kind = fullInputMatch
            ? ReusePlanKind::kFullInputRewind
            : (reuseBlockCount > 0 ? ReusePlanKind::kStandard : ReusePlanKind::kNoReusablePrefix);
        return plan;
    };

    ReusePlan best = makeCold();
    int32_t const maxMatchedBlocks = static_cast<int32_t>(inputFullBlockHashes.size());
    for (int32_t matchedBlockCount = maxMatchedBlocks; matchedBlockCount > 0; --matchedBlockCount)
    {
        CacheRecordKey const key{inputFullBlockHashes[static_cast<size_t>(matchedBlockCount - 1)], matchedBlockCount};
        std::optional<RecordId> const recordId = records.find(key);
        if (recordId.has_value())
        {
            auto plan = makePlan(*recordId, matchedBlockCount);
            if (plan.has_value())
            {
                best = std::move(*plan);
                break;
            }
        }
    }
    if (best.matchedTokenLength == maxMatchedBlocks * pageSize)
    {
        return best;
    }

    // A longer record can cover an earlier branch point while its entire window and replay halo remain resident.
    // Pin the owning record's projected pages, never combine SWA state from independent records.
    std::vector<RecordId> const candidates = records.lruToMru();
    for (auto candidate = candidates.rbegin(); candidate != candidates.rend(); ++candidate)
    {
        CacheRecord const& record = records.get(*candidate);
        size_t const limit = std::min(record.logicalBlockHashes.size(), inputFullBlockHashes.size());
        auto const mismatch = std::mismatch(
            record.logicalBlockHashes.begin(), record.logicalBlockHashes.begin() + limit, inputFullBlockHashes.begin());
        int32_t const matchedBlockCount = static_cast<int32_t>(mismatch.first - record.logicalBlockHashes.begin());
        if (matchedBlockCount * pageSize <= best.matchedTokenLength)
        {
            continue;
        }
        auto plan = makePlan(*candidate, matchedBlockCount);
        if (plan.has_value())
        {
            best = std::move(*plan);
            if (matchedBlockCount == maxMatchedBlocks)
            {
                break;
            }
        }
    }
    return best;
}

size_t resourceDemandCount(ResourceDemand const& demand) noexcept
{
    size_t count = static_cast<size_t>(demand.baseKvPages);
    count += static_cast<size_t>(demand.draftKvPages);
    count += static_cast<size_t>(demand.recurrentSnapshotSlots);
    count += static_cast<size_t>(demand.partialKvSnapshotSlots);
    count += static_cast<size_t>(demand.swaKvPages);
    return count;
}

size_t totalResourceCount(ReusePlan const& plan) noexcept
{
    return plan.basePageBindings.size() + plan.specPageBindings.size()
        + static_cast<size_t>(plan.recurrentSnapshotBinding.has_value())
        + static_cast<size_t>(plan.partialKvSnapshotBinding.has_value())
        + (plan.swaWindowState.has_value() ? plan.swaWindowState->pageBindings.size() : 0U)
        + resourceDemandCount(plan.demand);
}

struct MissingBaseMapping
{
    BlockHash hash;
    PageId page{};
};

struct BaseProjection
{
    std::vector<PageId> canonicalPages;
    std::vector<MissingBaseMapping> missingMappings;
};

BaseProjection prepareBaseProjection(
    BlockTree const& index, std::vector<BlockHash> const& logicalHashes, std::vector<PageId> const& producerPages)
{
    ELLM_CHECK(
        logicalHashes.size() <= producerPages.size(), "Context cache producer path is shorter than its logical path");

    BaseProjection projection;
    projection.canonicalPages.reserve(logicalHashes.size());
    projection.missingMappings.reserve(logicalHashes.size());
    for (size_t block = 0; block < logicalHashes.size(); ++block)
    {
        BlockHash const hash = logicalHashes[block];
        std::optional<PageId> const canonical = index.lookup(hash);
        if (canonical.has_value())
        {
            projection.canonicalPages.push_back(*canonical);
            continue;
        }

        auto const prepared = std::find_if(projection.missingMappings.begin(), projection.missingMappings.end(),
            [&](MissingBaseMapping const& missing) { return missing.hash == hash; });
        if (prepared != projection.missingMappings.end())
        {
            projection.canonicalPages.push_back(prepared->page);
            continue;
        }

        PageId const producerPage = producerPages[block];
        projection.missingMappings.push_back(MissingBaseMapping{hash, producerPage});
        projection.canonicalPages.push_back(producerPage);
    }
    return projection;
}

std::vector<ResourceId> specStateResources(SpecPagedStateRecord const& state)
{
    std::vector<ResourceId> resources;
    resources.reserve(state.pagePath.size());
    for (PageId const page : state.pagePath)
    {
        resources.push_back(ResourceId{ResourceType::kDraftKvPage, page});
    }
    return resources;
}

std::optional<RecordId> selectRecordLimitVictim(CacheRecordStore const& records)
{
    size_t const recordLimit = static_cast<size_t>(records.maxRecords());
    ELLM_CHECK(records.size() <= recordLimit, "Context cache record count already exceeds its configured limit");
    if (recordLimit == 0 || records.size() < recordLimit)
    {
        return std::nullopt;
    }

    std::vector<RecordId> const lru = records.lruToMru();
    ELLM_CHECK(!lru.empty(), "Context cache record limit enforcement found an empty LRU");
    return lru.front();
}

} // namespace

struct ContextCacheManager::PreparedPublication
{
    CacheRecord record;
    std::vector<PageId> canonicalBasePages;
    std::vector<MissingBaseMapping> missingBaseMappings;
    std::vector<ResourceId> cacheResources;
    std::optional<RecordId> recordLimitVictim;
    int32_t publishedBaseFullBlockCount{};
};

namespace
{

//! Base pages are owned per-record by the BlockTree node cacheRef, the single source of truth for how many
//! live records hold a page. The pool carries only a derived 0/1 reservation so a tree-owned page stays off
//! the free list. These two helpers are the sole coupling between the two ledgers, keeping the pool reservation
//! mechanically in step with tree ownership instead of by hand at each call site.
void acquireBaseOwnership(ResourcePools& pools, BlockTree& tree, PageId page)
{
    tree.addCacheRef(page);
    if (tree.cacheRefCount(page) == 1)
    {
        pools.addCacheRef(ResourceId{ResourceType::kBaseKvPage, page});
    }
}

//! Drop one record's ownership of a base page. Returns true when the last owner released, in which case the
//! pool reservation has been cleared; the caller decides whether the now-ownerless tree node is also erased.
bool releaseBaseOwnership(ResourcePools& pools, BlockTree& tree, PageId page)
{
    tree.releaseCacheRef(page);
    if (tree.cacheRefCount(page) == 0)
    {
        pools.releaseCacheRef(ResourceId{ResourceType::kBaseKvPage, page});
        return true;
    }
    return false;
}

class PublicationRollbackGuard
{
public:
    PublicationRollbackGuard(ResourcePools& pools, BlockTree& baseIndex, SpecStateIndex& specIndex,
        CacheRecordStore& records, std::vector<ResourceId> const& cacheResources,
        std::vector<MissingBaseMapping> const& missingMappings) noexcept
        : mPools(pools)
        , mBaseIndex(baseIndex)
        , mSpecIndex(specIndex)
        , mRecords(records)
        , mCacheResources(cacheResources)
        , mMissingMappings(missingMappings)
    {
    }

    PublicationRollbackGuard(PublicationRollbackGuard const&) = delete;
    PublicationRollbackGuard& operator=(PublicationRollbackGuard const&) = delete;

    ~PublicationRollbackGuard() noexcept
    {
        if (mCommitted)
        {
            return;
        }
        if (mSpecIndexed)
        {
            mSpecIndex.paged().erase(mRecords.get(mInsertedRecord));
        }
        if (mInsertedRecord != 0 && mRecords.contains(mInsertedRecord))
        {
            (void) mRecords.erase(mInsertedRecord);
        }
        while (mAddedCacheRefCount > 0)
        {
            --mAddedCacheRefCount;
            ResourceId const& resource = mCacheResources[mAddedCacheRefCount];
            if (resource.type == ResourceType::kBaseKvPage)
            {
                // Mirror acquireBaseOwnership: drop the tree ownership and, if this record was the last
                // owner, the derived pool reservation. Newly inserted nodes are erased below by the
                // missing-mapping unwind, so no erase is needed here.
                releaseBaseOwnership(mPools, mBaseIndex, resource.index);
            }
            else
            {
                mPools.releaseCacheRef(resource);
            }
        }
        while (mInsertedMappingCount > 0)
        {
            --mInsertedMappingCount;
            mBaseIndex.erasePage(mMissingMappings[mInsertedMappingCount].page);
        }
    }

    void cacheRefAdded() noexcept
    {
        ++mAddedCacheRefCount;
    }

    void baseMappingInserted() noexcept
    {
        ++mInsertedMappingCount;
    }

    void recordInserted(RecordId id) noexcept
    {
        mInsertedRecord = id;
    }

    void specIndexed() noexcept
    {
        mSpecIndexed = true;
    }

    void commit() noexcept
    {
        mCommitted = true;
    }

private:
    ResourcePools& mPools;
    BlockTree& mBaseIndex;
    SpecStateIndex& mSpecIndex;
    CacheRecordStore& mRecords;
    std::vector<ResourceId> const& mCacheResources;
    std::vector<MissingBaseMapping> const& mMissingMappings;
    size_t mAddedCacheRefCount{};
    size_t mInsertedMappingCount{};
    RecordId mInsertedRecord{};
    bool mSpecIndexed{};
    bool mCommitted{};
};

class SpecUpgradeRollbackGuard
{
public:
    SpecUpgradeRollbackGuard(ResourcePools& pools, SpecStateIndex& specIndex, CacheRecord const& upgradedRecord,
        std::vector<ResourceId> const& resources) noexcept
        : mPools(pools)
        , mSpecIndex(specIndex)
        , mUpgradedRecord(upgradedRecord)
        , mResources(resources)
    {
    }

    SpecUpgradeRollbackGuard(SpecUpgradeRollbackGuard const&) = delete;
    SpecUpgradeRollbackGuard& operator=(SpecUpgradeRollbackGuard const&) = delete;

    ~SpecUpgradeRollbackGuard() noexcept
    {
        if (mCommitted)
        {
            return;
        }
        if (mSpecIndexed)
        {
            mSpecIndex.paged().erase(mUpgradedRecord);
        }
        while (mAddedCount > 0)
        {
            --mAddedCount;
            mPools.releaseCacheRef(mResources[mAddedCount]);
        }
    }

    void specIndexed() noexcept
    {
        mSpecIndexed = true;
    }

    void addAll()
    {
        for (ResourceId const& resource : mResources)
        {
            mPools.addCacheRef(resource);
            ++mAddedCount;
        }
    }

    void commit() noexcept
    {
        mCommitted = true;
    }

private:
    ResourcePools& mPools;
    SpecStateIndex& mSpecIndex;
    CacheRecord const& mUpgradedRecord;
    std::vector<ResourceId> const& mResources;
    size_t mAddedCount{};
    bool mSpecIndexed{};
    bool mCommitted{};
};

} // namespace

CacheRequestLease::~CacheRequestLease() noexcept
{
    release();
}

CacheRequestLease::CacheRequestLease(CacheRequestLease&& other) noexcept
{
    *this = std::move(other);
}

CacheRequestLease& CacheRequestLease::operator=(CacheRequestLease&& other) noexcept
{
    if (this != &other)
    {
        release();
        mManager = other.mManager;
        mMode = other.mMode;
        mPublishable = other.mPublishable;
        mMatchedBlockHashes = std::move(other.mMatchedBlockHashes);
        mActiveResources = std::move(other.mActiveResources);
        mBasePages = std::move(other.mBasePages);
        mSpecPages = std::move(other.mSpecPages);
        mSpecReplayDependency = other.mSpecReplayDependency;
        mHybridHasAttention = other.mHybridHasAttention;
        mRecurrentSnapshotBinding = other.mRecurrentSnapshotBinding;
        mPartialKvSnapshotBinding = other.mPartialKvSnapshotBinding;
        mSwaState = std::move(other.mSwaState);

        other.mManager = nullptr;
        other.mMode = ReusePlanMode::kVanilla;
        other.mPublishable = true;
        other.mMatchedBlockHashes.clear();
        other.mActiveResources.clear();
        other.mBasePages.clear();
        other.mSpecPages.clear();
        other.mSpecReplayDependency.reset();
        other.mHybridHasAttention = false;
        other.mRecurrentSnapshotBinding.reset();
        other.mPartialKvSnapshotBinding.reset();
        other.mSwaState.reset();
    }
    return *this;
}

std::vector<PageId> const& CacheRequestLease::basePages() const noexcept
{
    return mBasePages;
}

std::vector<PageId> const& CacheRequestLease::draftPages() const noexcept
{
    return mSpecPages;
}

std::optional<int32_t> CacheRequestLease::recurrentSnapshotSlot() const noexcept
{
    return mRecurrentSnapshotBinding;
}

std::optional<int32_t> CacheRequestLease::partialKvSnapshotSlot() const noexcept
{
    return mPartialKvSnapshotBinding;
}

bool CacheRequestLease::valid() const noexcept
{
    return mManager != nullptr;
}

void CacheRequestLease::release() noexcept
{
    if (mManager != nullptr)
    {
        mManager->releaseLease(*this);
        return;
    }
    mMode = ReusePlanMode::kVanilla;
    mPublishable = true;
    mMatchedBlockHashes.clear();
    mActiveResources.clear();
    mBasePages.clear();
    mSpecPages.clear();
    mSpecReplayDependency.reset();
    mHybridHasAttention = false;
    mRecurrentSnapshotBinding.reset();
    mPartialKvSnapshotBinding.reset();
    mSwaState.reset();
}

ContextCacheManager::ContextCacheManager(int32_t pageSize, ResourceDemand capacities, int32_t maxRecords,
    std::optional<SpecReuseContract> specReuseContract, std::optional<SwaCacheConfig> swaConfig)
    : mPageSize(validateManagerConfiguration(pageSize, capacities, maxRecords))
    , mSwaConfig(validateSwaConfiguration(pageSize, capacities, swaConfig))
    , mSwaPrivatePageLimit(mSwaConfig.has_value()
              ? static_cast<int32_t>(computeSwaPrivatePagesPerSlot(mSwaConfig->windowSizeTokens, mPageSize,
                    mSwaConfig->replacementPageCount, mSwaConfig->publicationLag))
              : 0)
    , mPools(capacities)
    , mSpecReuseContract(specReuseContract)
    , mRecords(maxRecords, &mBaseIndex)
{
}

ReusePlan ContextCacheManager::planVanilla(std::vector<BlockHash> const& inputFullBlockHashes, int32_t inputTokenCount,
    ContextCacheLookupPolicy lookupPolicy) const
{
    if (mSwaConfig.has_value())
    {
        return makeSwaPlan(inputFullBlockHashes, inputTokenCount, mPageSize, *mSwaConfig, mSwaPrivatePageLimit,
            mRecords, lookupPolicy);
    }
    return makeVanillaReusePlan(inputFullBlockHashes, inputTokenCount, mPageSize, mBaseIndex, lookupPolicy);
}

std::optional<SwaWindowState> ContextCacheManager::projectSwaWindow(
    SwaWindowState const& source, int32_t endpoint) const
{
    ELLM_CHECK(mSwaConfig.has_value(), "SWA projection requires a bounded cache configuration");
    return projectSwaWindowState(source, endpoint, mPageSize, *mSwaConfig, SwaRetentionMode::kLive);
}

AcquireResult ContextCacheManager::acquireVanilla(
    std::vector<BlockHash> const& inputFullBlockHashes, int32_t inputTokenCount, ContextCacheLookupPolicy lookupPolicy)
{
    return acquire(planVanilla(inputFullBlockHashes, inputTokenCount, lookupPolicy));
}

AcquireResult ContextCacheManager::acquireHybrid(std::vector<HybridCheckpointCandidate> const& candidates,
    std::vector<BlockHash> const& inputFullBlockHashes, int32_t inputTokenCount, bool hasAttention,
    ContextCacheLookupPolicy lookupPolicy)
{
    return acquire(makeHybridReusePlan(
        candidates, inputFullBlockHashes, inputTokenCount, mPageSize, hasAttention, mRecords, lookupPolicy));
}

AcquireResult ContextCacheManager::acquireHybridMtp(std::vector<HybridCheckpointCandidate> const& candidates,
    std::vector<BlockHash> const& inputFullBlockHashes, int32_t inputTokenCount, ContextCacheLookupPolicy lookupPolicy)
{
    return acquire(
        makeHybridMtpReusePlan(candidates, inputFullBlockHashes, inputTokenCount, mPageSize, mRecords, lookupPolicy));
}

std::vector<int32_t> ContextCacheManager::hybridCandidateLengths(int32_t inputTokenCount) const
{
    return mRecords.hybridCandidateLengths(inputTokenCount);
}

AcquireResult ContextCacheManager::acquireSpec(
    std::vector<BlockHash> const& inputFullBlockHashes, int32_t inputTokenCount, ContextCacheLookupPolicy lookupPolicy)
{
    return acquire(planSpec(inputFullBlockHashes, inputTokenCount, lookupPolicy));
}

ReusePlan ContextCacheManager::planSpec(std::vector<BlockHash> const& inputFullBlockHashes, int32_t inputTokenCount,
    ContextCacheLookupPolicy lookupPolicy) const
{
    ELLM_CHECK(mSpecReuseContract.has_value(), "Speculative context cache acquire requires a registered contract");
    if (mSwaConfig.has_value())
    {
        return makeSwaPlan(inputFullBlockHashes, inputTokenCount, mPageSize, *mSwaConfig, mSwaPrivatePageLimit,
            mRecords, lookupPolicy, &*mSpecReuseContract);
    }
    return makeSpecReusePlan(SpecReusePlanInput{inputFullBlockHashes, inputTokenCount, mPageSize, lookupPolicy,
                                 mBaseIndex, mSpecIndex, mRecords},
        *mSpecReuseContract);
}

AcquireResult ContextCacheManager::acquire(ReusePlan plan)
{
    if (mSwaConfig.has_value())
    {
        size_t const sharedSwaPageCount
            = plan.swaWindowState.has_value() ? plan.swaWindowState->pageBindings.size() : 0U;
        ELLM_CHECK((plan.mode == ReusePlanMode::kVanilla || plan.mode == ReusePlanMode::kSpec)
                && plan.swaWindowState.has_value()
                && plan.swaWindowState->exactResidentTokenCount == plan.reuseTokenLength
                && hasBasicSwaWindowShape(*plan.swaWindowState, mPageSize, *mSwaConfig)
                && plan.swaRecord.has_value() == !plan.swaWindowState->pageBindings.empty()
                && sharedSwaPageCount <= static_cast<size_t>(
                       mSwaPrivatePageLimit - swaReservationPageCredit(plan.swaWindowState->retentionMode))
                && plan.demand.swaKvPages
                    == mSwaPrivatePageLimit - static_cast<int32_t>(sharedSwaPageCount)
                        - swaReservationPageCredit(plan.swaWindowState->retentionMode),
            "SWA context cache plan is missing its bounded admission state");
    }
    else
    {
        ELLM_CHECK(!plan.swaWindowState.has_value() && !plan.swaRecord.has_value() && plan.demand.swaKvPages == 0,
            "SWA state cannot be acquired by a manager with SWA disabled");
    }

    CacheRequestLease lease;
    lease.mManager = this;
    lease.mMode = plan.mode;
    lease.mMatchedBlockHashes = plan.matchedBlockHashes;
    lease.mSpecReplayDependency = plan.specReplayDependency;
    lease.mHybridHasAttention = plan.hybridHasAttention;
    lease.mRecurrentSnapshotBinding = plan.recurrentSnapshotBinding;
    lease.mPartialKvSnapshotBinding = plan.partialKvSnapshotBinding;
    if (plan.swaWindowState.has_value())
    {
        SwaKVCacheState state;
        static_cast<SwaWindowState&>(state) = *plan.swaWindowState;
        state.reservedPages.reserve(static_cast<size_t>(plan.demand.swaKvPages));
        lease.mSwaState = std::move(state);
    }
    lease.mActiveResources.reserve(totalResourceCount(plan));
    size_t const reusedBasePageCount = plan.basePageBindings.size();
    size_t const reusedSpecPageCount = plan.specPageBindings.size();
    lease.mBasePages.reserve(reusedBasePageCount + static_cast<size_t>(plan.demand.baseKvPages));
    lease.mSpecPages.reserve(reusedSpecPageCount + static_cast<size_t>(plan.demand.draftKvPages));

    for (size_t index = 0; index < plan.basePageBindings.size(); ++index)
    {
        PageId const page = plan.basePageBindings[index];
        ResourceId const resource{ResourceType::kBaseKvPage, page};
        mPools.addActiveRef(resource);
        if (index < reusedBasePageCount)
        {
            bool const refAdded = mBaseIndex.addActiveRef(page);
            LOG_DEBUG("acquire: addActiveRef page=%d indexed=%s (treeActiveRef=%d)", page, refAdded ? "yes" : "no",
                mBaseIndex.activeRefCount(page));
            lease.mBasePages.push_back(page);
        }
        lease.mActiveResources.push_back(resource);
    }
    for (size_t index = 0; index < plan.specPageBindings.size(); ++index)
    {
        PageId const page = plan.specPageBindings[index];
        ResourceId const resource{ResourceType::kDraftKvPage, page};
        mPools.addActiveRef(resource);
        lease.mActiveResources.push_back(resource);
        if (index < reusedSpecPageCount)
        {
            lease.mSpecPages.push_back(page);
        }
    }

    if (plan.recurrentSnapshotBinding.has_value())
    {
        ResourceId const resource{ResourceType::kRecurrentSnapshot, *plan.recurrentSnapshotBinding};
        mPools.addActiveRef(resource);
        lease.mActiveResources.push_back(resource);
    }
    if (plan.partialKvSnapshotBinding.has_value())
    {
        ResourceId const resource{ResourceType::kPartialKvSnapshot, *plan.partialKvSnapshotBinding};
        mPools.addActiveRef(resource);
        lease.mActiveResources.push_back(resource);
    }
    if (plan.swaWindowState.has_value())
    {
        for (SwaPageBinding const& binding : plan.swaWindowState->pageBindings)
        {
            ResourceId const resource{ResourceType::kSwaKvPage, binding.page};
            mPools.addActiveRef(resource);
            lease.mActiveResources.push_back(resource);
        }
    }

    std::optional<RecordId> protectedRecord = plan.specRecord.has_value() ? plan.specRecord : plan.hybridRecord;
    if (!protectedRecord.has_value())
    {
        protectedRecord = plan.swaRecord;
    }
    std::vector<PageId> excludePages(plan.basePageBindings.begin(), plan.basePageBindings.end());
    TreeEvictionPlan const eviction
        = EvictionPlanner::planWithTree(plan.demand, mPools, mBaseIndex, mRecords, excludePages, protectedRecord);
    if (!eviction.feasible)
    {
        return AcquireResult{std::nullopt, AcquireStatus::kInsufficientCapacity, std::move(plan)};
    }

    std::vector<ResourceId> allocated(resourceDemandCount(plan.demand));
    // Every host allocation has completed. A feasible plan makes the remaining eviction/allocation sequence a
    // deterministic metadata commit; allocateInto() performs no dynamic allocation.
    applyTreeEviction(eviction, excludePages, protectedRecord);
    ELLM_CHECK(
        mPools.allocateInto(plan.demand, allocated), "Context cache allocation failed after a feasible eviction plan");
    for (ResourceId const& resource : allocated)
    {
        lease.mActiveResources.push_back(resource);
        if (resource.type == ResourceType::kBaseKvPage)
        {
            lease.mBasePages.push_back(resource.index);
        }
        else if (resource.type == ResourceType::kDraftKvPage)
        {
            lease.mSpecPages.push_back(resource.index);
        }
        else if (resource.type == ResourceType::kSwaKvPage)
        {
            ELLM_CHECK(lease.mSwaState.has_value(), "SWA allocation has no request state");
            lease.mSwaState->reservedPages.push_back(resource.index);
        }
    }
    if (plan.specRecord.has_value() && mRecords.contains(*plan.specRecord))
    {
        mRecords.touch(*plan.specRecord);
    }
    if (plan.hybridRecord.has_value() && mRecords.contains(*plan.hybridRecord))
    {
        mRecords.touch(*plan.hybridRecord);
    }
    if (plan.swaRecord.has_value() && mRecords.contains(*plan.swaRecord))
    {
        mRecords.touch(*plan.swaRecord);
    }

    return AcquireResult{std::optional<CacheRequestLease>{std::move(lease)}, AcquireStatus::kAcquired, std::move(plan)};
}

bool ContextCacheManager::growBasePages(CacheRequestLease& lease, int32_t count)
{
    ELLM_CHECK(lease.mPublishable, "Read-only prefix pins cannot allocate pages");
    ELLM_CHECK(lease.valid() && lease.mManager == this, "Context cache lease does not belong to this manager");
    ELLM_CHECK(lease.mMode == ReusePlanMode::kVanilla || lease.mMode == ReusePlanMode::kHybrid,
        "Base-only context cache growth cannot be used by a speculative lease");
    ELLM_CHECK(count >= 0, "Context cache growth count must be non-negative");
    return growPages(lease, ResourceDemand{count, 0, 0, 0});
}

bool ContextCacheManager::growSpecPages(CacheRequestLease& lease, int32_t baseCount, int32_t draftCount)
{
    ELLM_CHECK(lease.mPublishable, "Read-only prefix pins cannot allocate pages");
    ELLM_CHECK(lease.valid() && lease.mManager == this, "Context cache lease does not belong to this manager");
    ELLM_CHECK(lease.mMode == ReusePlanMode::kSpec || lease.mMode == ReusePlanMode::kHybridMtp,
        "Paired base/spec context cache growth requires a spec or hybrid+MTP lease");
    ELLM_CHECK(baseCount >= 0 && draftCount >= 0, "Context cache growth counts must be non-negative");
    return growPages(lease, ResourceDemand{baseCount, draftCount, 0, 0});
}

std::optional<HybridSnapshotReservation> ContextCacheManager::reserveHybridSnapshots(
    CacheRequestLease& lease, bool needsPartialKvSnapshot)
{
    ELLM_CHECK(lease.valid() && lease.mManager == this, "Context cache lease does not belong to this manager");
    ELLM_CHECK(lease.mMode == ReusePlanMode::kHybrid || lease.mMode == ReusePlanMode::kHybridMtp,
        "Hybrid snapshot reservation requires an exact-checkpoint lease");
    ELLM_CHECK(!needsPartialKvSnapshot || lease.mHybridHasAttention,
        "Pure-recurrent context cache cannot reserve a partial KV snapshot");

    size_t const previousResourceCount = lease.mActiveResources.size();
    ResourceDemand const demand{0, 0, 1, needsPartialKvSnapshot ? 1 : 0};
    if (!growPages(lease, demand))
    {
        return std::nullopt;
    }

    HybridSnapshotReservation reservation;
    bool foundRecurrentSnapshot = false;
    for (size_t index = previousResourceCount; index < lease.mActiveResources.size(); ++index)
    {
        ResourceId const resource = lease.mActiveResources[index];
        if (resource.type == ResourceType::kRecurrentSnapshot)
        {
            reservation.recurrentSnapshotSlot = resource.index;
            foundRecurrentSnapshot = true;
        }
        else if (resource.type == ResourceType::kPartialKvSnapshot)
        {
            reservation.partialKvSnapshotSlot = resource.index;
        }
    }
    ELLM_CHECK(foundRecurrentSnapshot && reservation.recurrentSnapshotSlot >= 0
            && reservation.partialKvSnapshotSlot.has_value() == needsPartialKvSnapshot,
        "Hybrid snapshot reservation returned an incomplete resource set");
    return reservation;
}

CacheRequestLease ContextCacheManager::retainBasePages(std::vector<PageId> const& pages)
{
    CacheRequestLease lease;
    lease.mManager = this;
    lease.mPublishable = false;
    lease.mActiveResources.reserve(pages.size());
    for (PageId const page : pages)
    {
        ResourceId const resource{ResourceType::kBaseKvPage, page};
        mPools.addActiveRef(resource);
        // Tree-leaf eviction consults the BlockTree's active-ref count to decide evictability. A retained base page
        // must pin its tree node too, or planWithTree would treat it as evictable and over-promise feasibility.
        mBaseIndex.addActiveRef(page);
        lease.mActiveResources.push_back(resource);
    }
    return lease;
}

std::optional<SwaKVCacheState> ContextCacheManager::takeSwaState(CacheRequestLease& lease)
{
    ELLM_CHECK(lease.valid() && lease.mManager == this, "Context cache lease does not belong to this manager");
    if (!mSwaConfig.has_value())
    {
        ELLM_CHECK(!lease.mSwaState.has_value(), "Non-SWA context cache lease contains SWA state");
        return std::nullopt;
    }
    ELLM_CHECK(lease.mSwaState.has_value(), "Context cache SWA admission state was already transferred");
    return std::exchange(lease.mSwaState, std::nullopt);
}

bool ContextCacheManager::isExternallyOwnedSwaPage(CacheRequestLease const& lease, PageId page) const
{
    ELLM_CHECK(lease.valid() && lease.mManager == this, "Context cache lease does not belong to this manager");
    ResourceId const resource{ResourceType::kSwaKvPage, page};
    ELLM_CHECK(std::find(lease.mActiveResources.begin(), lease.mActiveResources.end(), resource)
            != lease.mActiveResources.end(),
        "Context cache lease does not own the queried SWA page");
    return mPools.cacheRefCount(resource) > 0 || mPools.activeRefCount(resource) > 1;
}

PageId ContextCacheManager::replaceSwaPage(CacheRequestLease& lease, PageId page)
{
    ELLM_CHECK(mSwaConfig.has_value(), "SWA page replacement requires an SWA-enabled context cache");
    ELLM_CHECK(lease.valid() && lease.mManager == this, "Context cache lease does not belong to this manager");
    releaseLeaseResource(lease, ResourceId{ResourceType::kSwaKvPage, page});
    size_t const previousResourceCount = lease.mActiveResources.size();
    ELLM_CHECK(growPages(lease, ResourceDemand{0, 0, 0, 0, 1}),
        "Context cache could not restore the SWA replacement reservation");
    ELLM_CHECK(lease.mActiveResources.size() == previousResourceCount + 1
            && lease.mActiveResources.back().type == ResourceType::kSwaKvPage,
        "Context cache SWA replacement returned an invalid resource");
    PageId const replacement = lease.mActiveResources.back().index;
    ELLM_CHECK(replacement >= 0 && replacement < mPools.capacity(ResourceType::kSwaKvPage),
        "Context cache SWA replacement page is outside the physical pool");
    return replacement;
}

void ContextCacheManager::releaseRestoredHybridSnapshots(CacheRequestLease& lease)
{
    ELLM_CHECK(lease.valid() && lease.mManager == this
            && (lease.mMode == ReusePlanMode::kHybrid || lease.mMode == ReusePlanMode::kHybridMtp),
        "Restored hybrid snapshots require an exact-checkpoint lease");
    if (lease.mRecurrentSnapshotBinding.has_value())
    {
        releaseLeaseResource(lease, ResourceId{ResourceType::kRecurrentSnapshot, *lease.mRecurrentSnapshotBinding});
        lease.mRecurrentSnapshotBinding.reset();
    }
    if (lease.mPartialKvSnapshotBinding.has_value())
    {
        releaseLeaseResource(lease, ResourceId{ResourceType::kPartialKvSnapshot, *lease.mPartialKvSnapshotBinding});
        lease.mPartialKvSnapshotBinding.reset();
    }
}

void ContextCacheManager::retireHybridSnapshotReservation(
    CacheRequestLease& lease, HybridSnapshotReservation const& reservation)
{
    ELLM_CHECK(lease.valid() && lease.mManager == this
            && (lease.mMode == ReusePlanMode::kHybrid || lease.mMode == ReusePlanMode::kHybridMtp),
        "Hybrid snapshot retirement requires an exact-checkpoint lease");
    releaseLeaseResource(lease, ResourceId{ResourceType::kRecurrentSnapshot, reservation.recurrentSnapshotSlot});
    if (reservation.partialKvSnapshotSlot.has_value())
    {
        releaseLeaseResource(lease, ResourceId{ResourceType::kPartialKvSnapshot, *reservation.partialKvSnapshotSlot});
    }
}

bool ContextCacheManager::growPages(CacheRequestLease& lease, ResourceDemand const& demand)
{
    if (resourceDemandCount(demand) == 0)
    {
        return true;
    }
    std::vector<PageId> excludePages(lease.mBasePages.begin(), lease.mBasePages.end());
    TreeEvictionPlan const eviction = EvictionPlanner::planWithTree(demand, mPools, mBaseIndex, mRecords, excludePages);
    if (!eviction.feasible)
    {
        return false;
    }

    size_t const growth = resourceDemandCount(demand);
    lease.mActiveResources.reserve(lease.mActiveResources.size() + growth);
    lease.mBasePages.reserve(lease.mBasePages.size() + static_cast<size_t>(demand.baseKvPages));
    lease.mSpecPages.reserve(lease.mSpecPages.size() + static_cast<size_t>(demand.draftKvPages));
    std::vector<ResourceId> allocated(growth);

    applyTreeEviction(eviction, excludePages);
    ELLM_CHECK(mPools.allocateInto(demand, allocated),
        "Context cache growth allocation failed after a feasible eviction plan");
    for (ResourceId const& resource : allocated)
    {
        lease.mActiveResources.push_back(resource);
        if (resource.type == ResourceType::kBaseKvPage)
        {
            lease.mBasePages.push_back(resource.index);
        }
        else if (resource.type == ResourceType::kDraftKvPage)
        {
            lease.mSpecPages.push_back(resource.index);
        }
    }
    return true;
}

PublishResult ContextCacheManager::commitPreparedPublication(PreparedPublication publication)
{
    PublicationRollbackGuard rollback(
        mPools, mBaseIndex, mSpecIndex, mRecords, publication.cacheResources, publication.missingBaseMappings);
    // Build parent-child chains by inserting the full logical path. Existing nodes get first-committer-wins;
    // new nodes are linked to their predecessors. Must precede addCacheRef so pages are indexed.
    LOG_DEBUG("commitPreparedPublication: insertPath %zu hashes, %zu pages (treeSize=%zu, missing=%zu)",
        publication.record.logicalBlockHashes.size(), publication.canonicalBasePages.size(), mBaseIndex.size(),
        publication.missingBaseMappings.size());
    std::vector<PageId> const treeCanonical
        = mBaseIndex.insertPath(publication.record.logicalBlockHashes, publication.canonicalBasePages);
    for (size_t block = 0; block < treeCanonical.size(); ++block)
    {
        ELLM_CHECK(treeCanonical[block] == publication.canonicalBasePages[block],
            "Context cache base index changed during publication");
    }
    for (size_t i = 0; i < publication.missingBaseMappings.size(); ++i)
    {
        rollback.baseMappingInserted();
    }
    for (ResourceId const& resource : publication.cacheResources)
    {
        if (resource.type == ResourceType::kBaseKvPage)
        {
            acquireBaseOwnership(mPools, mBaseIndex, resource.index);
            LOG_DEBUG("commitPreparedPublication: addCacheRef page=%d (treeCacheRef=%d)", resource.index,
                mBaseIndex.cacheRefCount(resource.index));
        }
        else
        {
            mPools.addCacheRef(resource);
        }
        rollback.cacheRefAdded();
    }

    RecordInsertResult const inserted = mRecords.insert(std::move(publication.record));
    ELLM_CHECK(inserted.inserted, "Context cache exact record appeared during publication");
    rollback.recordInserted(inserted.id);
    CacheRecord const& record = mRecords.get(inserted.id);
    if (record.specState.has_value())
    {
        mSpecIndex.paged().insert(record);
        rollback.specIndexed();
    }
    rollback.commit();

    // Attach endpoint-specific annotations to the terminal tree node.
    if (!record.basePagePath.empty())
    {
        PageId const terminalPage = record.basePagePath.back();
        if (record.recurrentSnapshotSlot.has_value())
        {
            mBaseIndex.setAnnotation(
                terminalPage, NodeAnnotation{NodeAnnotationKey::kRecurrentSnapshot, *record.recurrentSnapshotSlot});
            LOG_DEBUG("commitPreparedPublication: annotated page=%d with kRecurrentSnapshot=%d", terminalPage,
                *record.recurrentSnapshotSlot);
        }
        if (record.partialKvSnapshotSlot.has_value())
        {
            mBaseIndex.setAnnotation(
                terminalPage, NodeAnnotation{NodeAnnotationKey::kPartialKvSnapshot, *record.partialKvSnapshotSlot});
            LOG_DEBUG("commitPreparedPublication: annotated page=%d with kPartialKvSnapshot=%d", terminalPage,
                *record.partialKvSnapshotSlot);
        }
        if (record.specState.has_value() && !record.specState->pagePath.empty())
        {
            mBaseIndex.setAnnotation(
                terminalPage, NodeAnnotation{NodeAnnotationKey::kDraftPath, record.specState->pagePath});
            LOG_DEBUG("commitPreparedPublication: annotated page=%d with kDraftPath (%zu pages)", terminalPage,
                record.specState->pagePath.size());
        }
    }

    if (mRecords.maxRecords() == 0)
    {
        evictRecord(inserted.id);
    }
    else if (publication.recordLimitVictim.has_value())
    {
        evictRecord(*publication.recordLimitVictim);
    }
    ELLM_CHECK(mRecords.size() <= static_cast<size_t>(mRecords.maxRecords()),
        "Context cache publication did not enforce its record limit");

    std::optional<RecordId> retainedRecord;
    if (mRecords.contains(inserted.id))
    {
        retainedRecord = inserted.id;
    }
    return PublishResult{PublishStatus::kPublished, retainedRecord, std::move(publication.canonicalBasePages),
        publication.publishedBaseFullBlockCount};
}

PublishResult ContextCacheManager::publish(CacheRequestLease& lease, PublishRequest const& request)
{
    ELLM_CHECK(lease.mPublishable, "Read-only prefix pins cannot publish context");
    ELLM_CHECK(lease.valid() && lease.mManager == this, "Context cache lease does not belong to this manager");
    ELLM_CHECK(lease.mMode == ReusePlanMode::kVanilla || lease.mMode == ReusePlanMode::kSpec,
        "Standard context cache publication requires a vanilla or speculative lease");
    ELLM_CHECK(request.residentStateLength >= 0, "Context cache resident state length must be non-negative");

    bool const specPublication = lease.mMode == ReusePlanMode::kSpec;
    ELLM_CHECK(!specPublication || mSpecReuseContract.has_value(),
        "Context cache spec publication requires its registered contract");
    size_t const residentFullBlocks = static_cast<size_t>(request.residentStateLength / mPageSize);
    size_t const requestedPublishCount = std::min(request.fullBlockHashes.size(), residentFullBlocks);
    ELLM_CHECK(requestedPublishCount > 0, "Context cache publication requires at least one resident full block");
    ELLM_CHECK(
        requestedPublishCount <= lease.mBasePages.size(), "Context cache publication exceeds the lease base page path");
    if (specPublication && mSpecReuseContract->ownsPagedSpecState)
    {
        ELLM_CHECK(requestedPublishCount <= lease.mSpecPages.size(),
            "Context cache publication exceeds the lease spec-state page path");
    }
    size_t const matchedPublishCount = std::min(requestedPublishCount, lease.mMatchedBlockHashes.size());
    for (size_t index = 0; index < matchedPublishCount; ++index)
    {
        ELLM_CHECK(request.fullBlockHashes[index] == lease.mMatchedBlockHashes[index],
            "Context cache publication does not match the acquired block prefix");
    }
    if (lease.mSpecReplayDependency.has_value())
    {
        SpecReplayDependency const& dependency = *lease.mSpecReplayDependency;
        ELLM_CHECK(static_cast<size_t>(dependency.pathBlockCount) <= requestedPublishCount
                && request.fullBlockHashes[static_cast<size_t>(dependency.pathBlockCount - 1)]
                    == dependency.terminalHash,
            "Speculative context cache publication does not match its full-page replay dependency");
    }

    size_t const publishCount = requestedPublishCount;
    std::optional<SwaWindowState> publishedSwaState;
    if (mSwaConfig.has_value())
    {
        ELLM_CHECK(request.swaWindowState.has_value()
                && request.swaWindowState->exactResidentTokenCount >= request.residentStateLength
                && request.swaWindowState->exactResidentTokenCount - request.residentStateLength
                    <= mSwaConfig->publicationLag,
            "Context cache SWA publication requires a settled coherent endpoint");
        int32_t const publishedEndpoint = static_cast<int32_t>(publishCount) * mPageSize;
        publishedSwaState = projectSwaWindowState(
            *request.swaWindowState, publishedEndpoint, mPageSize, *mSwaConfig, SwaRetentionMode::kLive);
        ELLM_CHECK(publishedSwaState.has_value(),
            "Context cache SWA publication is missing its coherent window or replay page");
        for (SwaPageBinding const& binding : publishedSwaState->pageBindings)
        {
            ResourceId const resource{ResourceType::kSwaKvPage, binding.page};
            ELLM_CHECK(std::find(lease.mActiveResources.begin(), lease.mActiveResources.end(), resource)
                    != lease.mActiveResources.end(),
                "Context cache SWA publication references a page outside its lease");
        }
    }
    else
    {
        ELLM_CHECK(!request.swaWindowState.has_value(), "SWA state cannot be published by a manager with SWA disabled");
    }

    std::vector<BlockHash> logicalHashes(
        request.fullBlockHashes.begin(), request.fullBlockHashes.begin() + static_cast<std::ptrdiff_t>(publishCount));
    std::optional<SpecPagedStateRecord> specState;
    if (specPublication)
    {
        size_t const specPublishCount = mSpecReuseContract->ownsPagedSpecState ? publishCount : 0;
        std::vector<PageId> specPages(
            lease.mSpecPages.begin(), lease.mSpecPages.begin() + static_cast<std::ptrdiff_t>(specPublishCount));
        SpecLeaseStateView const leaseState{specPages};
        specState = makeSpecPublishedState(
            SpecPublishStateInput{leaseState, logicalHashes, request.residentStateLength}, *mSpecReuseContract);
    }
    CacheRecordKey const key{logicalHashes.back(), static_cast<int32_t>(publishCount)};
    std::optional<RecordId> const existing = mRecords.find(key);
    if (existing.has_value())
    {
        CacheRecord const& existingRecord = mRecords.get(*existing);
        ELLM_CHECK(existingRecord.basePagePath.size() >= publishCount,
            "Existing context cache record is shorter than its exact key");
        if (mSwaConfig.has_value())
        {
            ELLM_CHECK(existingRecord.swaWindowState.has_value()
                    && hasBasicSwaWindowShape(*existingRecord.swaWindowState, mPageSize, *mSwaConfig)
                    && existingRecord.swaWindowState->exactResidentTokenCount
                        == static_cast<int32_t>(publishCount) * mPageSize,
                "Existing context cache record has no coherent SWA endpoint");
        }
        std::vector<PageId> canonicalPages(existingRecord.basePagePath.begin(),
            existingRecord.basePagePath.begin() + static_cast<std::ptrdiff_t>(publishCount));
        if (!specState.has_value())
        {
            mRecords.touch(*existing);
            return PublishResult{PublishStatus::kExistingRecord, existing, std::move(canonicalPages),
                static_cast<int32_t>(publishCount)};
        }

        if (existingRecord.specState.has_value())
        {
            // Duplicate producers for the same logical prefix can materialize different physical pages. The first
            // published record remains canonical; later producer pages stay request-private and are released with the
            // lease.
            mRecords.touch(*existing);
            return PublishResult{PublishStatus::kExistingRecord, existing, std::move(canonicalPages),
                static_cast<int32_t>(publishCount)};
        }

        CacheRecord upgradedRecord = existingRecord;
        upgradedRecord.specState = specState;
        std::vector<ResourceId> specResources = specStateResources(*specState);

        SpecUpgradeRollbackGuard rollback(mPools, mSpecIndex, upgradedRecord, specResources);
        rollback.addAll();
        mSpecIndex.paged().insert(upgradedRecord);
        rollback.specIndexed();

        mRecords.setSpecState(*existing, std::move(*specState));
        rollback.commit();
        return PublishResult{
            PublishStatus::kPublished, existing, std::move(canonicalPages), static_cast<int32_t>(publishCount)};
    }

    BaseProjection projection = prepareBaseProjection(mBaseIndex, logicalHashes, lease.mBasePages);

    CacheRecord record;
    record.key = key;
    record.logicalBlockHashes = std::move(logicalHashes);
    record.basePagePath = projection.canonicalPages;
    if (specState.has_value())
    {
        record.specState = std::move(specState);
    }
    record.swaWindowState = std::move(publishedSwaState);

    PreparedPublication publication;
    publication.canonicalBasePages = projection.canonicalPages;
    publication.missingBaseMappings = std::move(projection.missingMappings);
    publication.record = std::move(record);
    publication.cacheResources = publication.record.resources();
    publication.recordLimitVictim = selectRecordLimitVictim(mRecords);
    publication.publishedBaseFullBlockCount = static_cast<int32_t>(publishCount);
    return commitPreparedPublication(std::move(publication));
}

PublishResult ContextCacheManager::publishHybrid(CacheRequestLease& lease, HybridPublishRequest const& request)
{
    ELLM_CHECK(lease.valid() && lease.mManager == this, "Context cache lease does not belong to this manager");
    ELLM_CHECK(
        lease.mMode == ReusePlanMode::kHybrid, "Hybrid context cache publication requires an exact-checkpoint lease");

    ELLM_CHECK(
        request.checkpoint.exactLength > 0, "Hybrid context cache publication identity does not match its lease");
    size_t const fullBlockCount = static_cast<size_t>(request.checkpoint.exactLength / mPageSize);
    ELLM_CHECK(request.fullBlockHashes.size() == fullBlockCount,
        "Hybrid context cache publication requires every complete logical block before its exact boundary");
    bool const needsPartialSnapshot = lease.mHybridHasAttention && request.checkpoint.exactLength % mPageSize != 0;
    ELLM_CHECK(request.snapshots.recurrentSnapshotSlot >= 0
            && request.snapshots.partialKvSnapshotSlot.has_value() == needsPartialSnapshot,
        "Hybrid context cache publication has an incomplete snapshot set");
    ELLM_CHECK(!lease.mHybridHasAttention || fullBlockCount <= lease.mBasePages.size(),
        "Hybrid context cache publication exceeds its base page path");

    auto ownsActiveResource = [&](ResourceId const& resource) {
        return std::find(lease.mActiveResources.begin(), lease.mActiveResources.end(), resource)
            != lease.mActiveResources.end();
    };
    ELLM_CHECK(
        ownsActiveResource(ResourceId{ResourceType::kRecurrentSnapshot, request.snapshots.recurrentSnapshotSlot}),
        "Hybrid context cache lease does not own the recurrent snapshot reservation");
    if (needsPartialSnapshot)
    {
        ELLM_CHECK(
            ownsActiveResource(ResourceId{ResourceType::kPartialKvSnapshot, *request.snapshots.partialKvSnapshotSlot}),
            "Hybrid context cache lease does not own the partial KV snapshot reservation");
    }

    size_t const matchedBlockCount = std::min(fullBlockCount, lease.mMatchedBlockHashes.size());
    ELLM_CHECK(std::equal(request.fullBlockHashes.begin(),
                   request.fullBlockHashes.begin() + static_cast<std::ptrdiff_t>(matchedBlockCount),
                   lease.mMatchedBlockHashes.begin()),
        "Hybrid context cache publication does not match the acquired logical prefix");

    std::optional<RecordId> const existing = mRecords.findHybrid(request.checkpoint);
    if (existing.has_value())
    {
        CacheRecord const& record = mRecords.get(*existing);
        mRecords.touch(*existing);
        return PublishResult{
            PublishStatus::kExistingRecord, existing, record.basePagePath, static_cast<int32_t>(fullBlockCount)};
    }

    BaseProjection projection;
    if (lease.mHybridHasAttention)
    {
        projection = prepareBaseProjection(mBaseIndex, request.fullBlockHashes, lease.mBasePages);
    }

    CacheRecord record;
    record.key = CacheRecordKey{request.checkpoint.exactPrefixDigest, static_cast<int32_t>(fullBlockCount)};
    record.logicalBlockHashes = request.fullBlockHashes;
    record.basePagePath = projection.canonicalPages;
    record.recurrentSnapshotSlot = request.snapshots.recurrentSnapshotSlot;
    record.partialKvSnapshotSlot = request.snapshots.partialKvSnapshotSlot;
    record.exactCheckpointLength = request.checkpoint.exactLength;

    PreparedPublication publication;
    publication.canonicalBasePages = projection.canonicalPages;
    publication.missingBaseMappings = std::move(projection.missingMappings);
    publication.record = std::move(record);
    publication.cacheResources = publication.record.resources();
    publication.recordLimitVictim = selectRecordLimitVictim(mRecords);
    publication.publishedBaseFullBlockCount = static_cast<int32_t>(fullBlockCount);
    return commitPreparedPublication(std::move(publication));
}

PublishResult ContextCacheManager::publishHybridMtp(CacheRequestLease& lease, HybridPublishRequest const& request)
{
    ELLM_CHECK(lease.valid() && lease.mManager == this, "Context cache lease does not belong to this manager");
    ELLM_CHECK(
        lease.mMode == ReusePlanMode::kHybridMtp, "Hybrid+spec context cache publication requires a combined lease");

    ELLM_CHECK(
        request.checkpoint.exactLength > 0, "Hybrid+spec context cache publication identity does not match its lease");
    // The coordinator computes the publishable full-block count using the mode's futureDependencyTokens; trust
    // the hash vector size as the authoritative block count rather than recomputing locally.
    size_t const fullBlockCount = request.fullBlockHashes.size();
    bool const hasPartialSnapshot = request.snapshots.partialKvSnapshotSlot.has_value();
    ELLM_CHECK(request.snapshots.recurrentSnapshotSlot >= 0,
        "Hybrid+spec context cache publication has no recurrent snapshot");
    ELLM_CHECK(fullBlockCount <= lease.mBasePages.size() && fullBlockCount <= lease.mSpecPages.size(),
        "Hybrid+spec context cache publication exceeds its paired base/draft page paths");

    auto ownsActiveResource = [&](ResourceId const& resource) {
        return std::find(lease.mActiveResources.begin(), lease.mActiveResources.end(), resource)
            != lease.mActiveResources.end();
    };
    ELLM_CHECK(
        ownsActiveResource(ResourceId{ResourceType::kRecurrentSnapshot, request.snapshots.recurrentSnapshotSlot}),
        "Hybrid+spec context cache lease does not own the recurrent snapshot reservation");
    if (hasPartialSnapshot)
    {
        ELLM_CHECK(
            ownsActiveResource(ResourceId{ResourceType::kPartialKvSnapshot, *request.snapshots.partialKvSnapshotSlot}),
            "Hybrid+spec context cache lease does not own the bundled partial KV snapshot reservation");
    }

    size_t const matchedBlockCount = std::min(fullBlockCount, lease.mMatchedBlockHashes.size());
    ELLM_CHECK(std::equal(request.fullBlockHashes.begin(),
                   request.fullBlockHashes.begin() + static_cast<std::ptrdiff_t>(matchedBlockCount),
                   lease.mMatchedBlockHashes.begin()),
        "Hybrid+spec context cache publication does not match the acquired logical prefix");

    std::optional<RecordId> const existing = mRecords.findHybrid(request.checkpoint);
    if (existing.has_value())
    {
        CacheRecord const& record = mRecords.get(*existing);
        mRecords.touch(*existing);
        return PublishResult{
            PublishStatus::kExistingRecord, existing, record.basePagePath, static_cast<int32_t>(fullBlockCount)};
    }

    BaseProjection projection = prepareBaseProjection(mBaseIndex, request.fullBlockHashes, lease.mBasePages);

    std::vector<PageId> draftPages(
        lease.mSpecPages.begin(), lease.mSpecPages.begin() + static_cast<std::ptrdiff_t>(fullBlockCount));

    CacheRecord record;
    record.key = CacheRecordKey{request.checkpoint.exactPrefixDigest, static_cast<int32_t>(fullBlockCount)};
    record.logicalBlockHashes = request.fullBlockHashes;
    record.basePagePath = projection.canonicalPages;
    record.specState = SpecPagedStateRecord{std::move(draftPages)};
    record.recurrentSnapshotSlot = request.snapshots.recurrentSnapshotSlot;
    record.partialKvSnapshotSlot = request.snapshots.partialKvSnapshotSlot;
    record.exactCheckpointLength = request.checkpoint.exactLength;

    PreparedPublication publication;
    publication.canonicalBasePages = projection.canonicalPages;
    publication.missingBaseMappings = std::move(projection.missingMappings);
    publication.record = std::move(record);
    publication.cacheResources = publication.record.resources();
    publication.recordLimitVictim = selectRecordLimitVictim(mRecords);
    publication.publishedBaseFullBlockCount = static_cast<int32_t>(fullBlockCount);
    return commitPreparedPublication(std::move(publication));
}
ResourcePools const& ContextCacheManager::pools() const noexcept
{
    return mPools;
}

BlockTree const& ContextCacheManager::baseIndex() const noexcept
{
    return mBaseIndex;
}

SpecStateIndex const& ContextCacheManager::specIndex() const noexcept
{
    return mSpecIndex;
}

CacheRecordStore const& ContextCacheManager::records() const noexcept
{
    return mRecords;
}

ContextCacheManagerMetrics const& ContextCacheManager::metrics() const noexcept
{
    return mMetrics;
}

void ContextCacheManager::releaseLease(CacheRequestLease& lease) noexcept
{
    lease.mManager = nullptr;
    for (ResourceId const& resource : lease.mActiveResources)
    {
        mPools.releaseActiveRef(resource);
        if (resource.type == ResourceType::kBaseKvPage)
        {
            bool const released = mBaseIndex.releaseActiveRef(resource.index);
            LOG_DEBUG("releaseLease: releaseActiveRef page=%d released=%s", resource.index,
                released ? "yes" : "no (not indexed or no ref)");
        }
    }
    lease.mMode = ReusePlanMode::kVanilla;
    lease.mMatchedBlockHashes.clear();
    lease.mActiveResources.clear();
    lease.mBasePages.clear();
    lease.mSpecPages.clear();
    lease.mSpecReplayDependency.reset();
    lease.mHybridHasAttention = false;
    lease.mRecurrentSnapshotBinding.reset();
    lease.mPartialKvSnapshotBinding.reset();
    lease.mSwaState.reset();
}

void ContextCacheManager::evictRecord(RecordId id)
{
    ResourceDemand const freeBefore{mPools.freeCount(ResourceType::kBaseKvPage),
        mPools.freeCount(ResourceType::kDraftKvPage), mPools.freeCount(ResourceType::kRecurrentSnapshot),
        mPools.freeCount(ResourceType::kPartialKvSnapshot), mPools.freeCount(ResourceType::kSwaKvPage)};
    CacheRecord const record = mRecords.erase(id);
    if (record.specState.has_value())
    {
        mSpecIndex.paged().erase(record);
    }
    for (PageId const page : record.basePagePath)
    {
        // A prior tree-leaf eviction may have already freed this page; a tree cacheRef of 0 means the node
        // is gone and this record no longer owns it.
        if (mBaseIndex.cacheRefCount(page) == 0)
        {
            continue;
        }
        bool const lastOwner = releaseBaseOwnership(mPools, mBaseIndex, page);
        LOG_DEBUG("evictRecord: releaseCacheRef page=%d treeCacheRef=%d", page, mBaseIndex.cacheRefCount(page));
        if (lastOwner)
        {
            mBaseIndex.erasePage(page);
        }
    }

    // Endpoint annotations live on the record's terminal base node. When that node is erased above its annotations go
    // with it, but when it survives (a descendant record still references it as a prefix) its endpoint annotations now
    // describe snapshot slots / a draft path that this eviction is releasing back to their pools. Read each annotation
    // to confirm it still describes this record's just-released resources, then clear it so a later prefix hit on the
    // surviving node cannot rebind a reclaimed slot.
    if (!record.basePagePath.empty())
    {
        PageId const terminalPage = record.basePagePath.back();
        if (mBaseIndex.cacheRefCount(terminalPage) > 0)
        {
            if (record.recurrentSnapshotSlot.has_value())
            {
                std::any const* const stored
                    = mBaseIndex.getAnnotation(terminalPage, NodeAnnotationKey::kRecurrentSnapshot);
                if (stored != nullptr && std::any_cast<int32_t>(*stored) == *record.recurrentSnapshotSlot)
                {
                    mBaseIndex.removeAnnotation(terminalPage, NodeAnnotationKey::kRecurrentSnapshot);
                }
            }
            if (record.partialKvSnapshotSlot.has_value())
            {
                std::any const* const stored
                    = mBaseIndex.getAnnotation(terminalPage, NodeAnnotationKey::kPartialKvSnapshot);
                if (stored != nullptr && std::any_cast<int32_t>(*stored) == *record.partialKvSnapshotSlot)
                {
                    mBaseIndex.removeAnnotation(terminalPage, NodeAnnotationKey::kPartialKvSnapshot);
                }
            }
            if (record.specState.has_value() && !record.specState->pagePath.empty())
            {
                std::any const* const stored = mBaseIndex.getAnnotation(terminalPage, NodeAnnotationKey::kDraftPath);
                if (stored != nullptr && std::any_cast<std::vector<PageId>>(*stored) == record.specState->pagePath)
                {
                    mBaseIndex.removeAnnotation(terminalPage, NodeAnnotationKey::kDraftPath);
                }
            }
        }
    }

    if (record.specState.has_value())
    {
        for (PageId const page : record.specState->pagePath)
        {
            mPools.releaseCacheRef(ResourceId{ResourceType::kDraftKvPage, page});
        }
    }
    if (record.recurrentSnapshotSlot.has_value())
    {
        mPools.releaseCacheRef(ResourceId{ResourceType::kRecurrentSnapshot, *record.recurrentSnapshotSlot});
    }
    if (record.partialKvSnapshotSlot.has_value())
    {
        mPools.releaseCacheRef(ResourceId{ResourceType::kPartialKvSnapshot, *record.partialKvSnapshotSlot});
    }
    if (record.swaWindowState.has_value())
    {
        for (SwaPageBinding const& binding : record.swaWindowState->pageBindings)
        {
            mPools.releaseCacheRef(ResourceId{ResourceType::kSwaKvPage, binding.page});
        }
    }

    ResourceDemand const freeAfter{mPools.freeCount(ResourceType::kBaseKvPage),
        mPools.freeCount(ResourceType::kDraftKvPage), mPools.freeCount(ResourceType::kRecurrentSnapshot),
        mPools.freeCount(ResourceType::kPartialKvSnapshot), mPools.freeCount(ResourceType::kSwaKvPage)};
    ++mMetrics.evictedRecords;
    mMetrics.reclaimedBaseKvPages += static_cast<uint64_t>(freeAfter.baseKvPages - freeBefore.baseKvPages);
    mMetrics.reclaimedDraftKvPages += static_cast<uint64_t>(freeAfter.draftKvPages - freeBefore.draftKvPages);
    mMetrics.reclaimedRecurrentSnapshots
        += static_cast<uint64_t>(freeAfter.recurrentSnapshotSlots - freeBefore.recurrentSnapshotSlots);
    mMetrics.reclaimedPartialKvSnapshots
        += static_cast<uint64_t>(freeAfter.partialKvSnapshotSlots - freeBefore.partialKvSnapshotSlots);
    mMetrics.reclaimedSwaKvPages += static_cast<uint64_t>(freeAfter.swaKvPages - freeBefore.swaKvPages);
    // Checkpoint records only: one attention-only acquisition can evict many records.
    if (record.exactCheckpointLength.has_value())
    {
        LOG_INFO("Context cache eviction #%llu: least recently used checkpoint at %d tokens",
            static_cast<unsigned long long>(mMetrics.evictedRecords), *record.exactCheckpointLength);
    }
}

void ContextCacheManager::applyTreeEviction(
    TreeEvictionPlan const& plan, std::vector<PageId> const& excludePages, std::optional<RecordId> protectedRecord)
{
    // Track pages explicitly freed by tree-leaf eviction so the dissolution loop can skip them without relying on
    // defensive no-op behavior from cacheRefCount/erasePage on already-removed pages.
    std::vector<PageId> treeFreedPages;
    if (plan.basePagesToEvict > 0)
    {
        treeFreedPages = mBaseIndex.evictLeaves(plan.basePagesToEvict, excludePages);
        for (PageId const page : treeFreedPages)
        {
            // evictLeaves only returns tree-owned leaves, so each freed page holds exactly the derived pool
            // reservation. Release it unconditionally — the pool's underflow check turns any ledger
            // divergence into a hard failure instead of a silently skipped release.
            mPools.releaseCacheRef(ResourceId{ResourceType::kBaseKvPage, page});
        }
        mMetrics.reclaimedBaseKvPages += static_cast<uint64_t>(treeFreedPages.size());
    }
    for (RecordId const id : plan.recordVictims)
    {
        evictRecord(id);
    }

    // Dissolve records that reference any base page whose tree ownership dropped to 0 (page was freed by
    // tree-leaf eviction or record eviction above). Records sharing only a prefix with the active lease are
    // NOT dissolved — they may extend further and remain useful for future requests.
    std::unordered_set<PageId> freedPageSet(treeFreedPages.begin(), treeFreedPages.end());
    std::vector<RecordId> dissolvedRecords;
    for (RecordId const id : mRecords.lruToMru())
    {
        if (protectedRecord.has_value() && id == *protectedRecord)
        {
            continue;
        }
        CacheRecord const& record = mRecords.get(id);
        if (record.basePagePath.empty())
        {
            continue;
        }
        bool shouldDissolve = false;
        for (PageId const page : record.basePagePath)
        {
            // Page was already removed from the tree by evictLeaves — record is stale.
            if (freedPageSet.count(page) > 0)
            {
                shouldDissolve = true;
                break;
            }
            // Page lost all owners via record eviction above; the tree node cacheRef is the authority.
            if (mBaseIndex.cacheRefCount(page) == 0)
            {
                shouldDissolve = true;
                break;
            }
        }
        if (shouldDissolve)
        {
            dissolvedRecords.push_back(id);
        }
    }
    for (RecordId const id : dissolvedRecords)
    {
        evictRecord(id);
    }
}

void ContextCacheManager::releaseLeaseResource(CacheRequestLease& lease, ResourceId resource)
{
    auto const activeResource = std::find(lease.mActiveResources.begin(), lease.mActiveResources.end(), resource);
    ELLM_CHECK(
        activeResource != lease.mActiveResources.end(), "Context cache lease does not own the resource being retired");
    lease.mActiveResources.erase(activeResource);
    mPools.releaseActiveRef(resource);
    if (resource.type == ResourceType::kBaseKvPage)
    {
        mBaseIndex.releaseActiveRef(resource.index);
    }
}

} // namespace rt
} // namespace trt_edgellm
