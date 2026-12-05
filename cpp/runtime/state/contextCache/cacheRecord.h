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

#pragma once

#include "runtime/state/contextCache/blockHash.h"
#include "runtime/state/contextCache/contextCacheTypes.h"
#include "runtime/state/swaKVCacheState.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace trt_edgellm
{
namespace rt
{

class BlockTree;

//! Exact lookup identity for one published sequence-state checkpoint.
//!
//! The terminal chained hash plus full-block count identifies one logical endpoint in this runtime-local cache.
struct CacheRecordKey
{
    BlockHash terminalHash{};
    int32_t fullBlockCount{};
};

inline bool operator==(CacheRecordKey const& lhs, CacheRecordKey const& rhs) noexcept
{
    return lhs.terminalHash == rhs.terminalHash && lhs.fullBlockCount == rhs.fullBlockCount;
}

//! Exact identity of an atomic recurrent checkpoint.
struct HybridCheckpointKey
{
    BlockHash exactPrefixDigest{};
    int32_t exactLength{};
};

inline bool operator==(HybridCheckpointKey const& lhs, HybridCheckpointKey const& rhs) noexcept
{
    return lhs.exactPrefixDigest == rhs.exactPrefixDigest && lhs.exactLength == rhs.exactLength;
}

//! Full-page speculative state retained by one published record.
struct SpecPagedStateRecord
{
    std::vector<PageId> pagePath;
};

inline bool operator==(SpecPagedStateRecord const& lhs, SpecPagedStateRecord const& rhs) noexcept
{
    return lhs.pagePath == rhs.pagePath;
}

} // namespace rt
} // namespace trt_edgellm

namespace std
{

template <>
struct hash<trt_edgellm::rt::CacheRecordKey>
{
    size_t operator()(trt_edgellm::rt::CacheRecordKey const& key) const noexcept
    {
        constexpr size_t kHASH_COMBINE_CONSTANT = static_cast<size_t>(0x9E3779B97F4A7C15ULL);
        size_t combined = hash<trt_edgellm::rt::Hash128>{}(key.terminalHash);
        size_t const fullBlockCountHash = hash<int32_t>{}(key.fullBlockCount);
        combined ^= fullBlockCountHash + kHASH_COMBINE_CONSTANT + (combined << 6U) + (combined >> 2U);
        return combined;
    }
};

template <>
struct hash<trt_edgellm::rt::HybridCheckpointKey>
{
    size_t operator()(trt_edgellm::rt::HybridCheckpointKey const& key) const noexcept
    {
        constexpr size_t kHASH_COMBINE_CONSTANT = static_cast<size_t>(0x9E3779B97F4A7C15ULL);
        size_t combined = hash<trt_edgellm::rt::Hash128>{}(key.exactPrefixDigest);
        auto combine
            = [&](size_t value) { combined ^= value + kHASH_COMBINE_CONSTANT + (combined << 6U) + (combined >> 2U); };
        combine(hash<int32_t>{}(key.exactLength));
        return combined;
    }
};

} // namespace std

namespace trt_edgellm
{
namespace rt
{

//! Complete reusable state retained at one publication endpoint.
//!
//! A record stores a full base path, optional method-specific speculative state, an optional bounded-SWA endpoint, and
//! any recurrent or partial-page snapshots. ContextCacheManager gives each listed resource one cache reference, so
//! evicting a branch releases only that record's ownership while shared ancestors remain resident through other
//! records.
struct CacheRecord
{
    RecordId id{};
    CacheRecordKey key{};
    std::vector<BlockHash> logicalBlockHashes;
    std::vector<PageId> basePagePath;
    std::optional<SpecPagedStateRecord> specState;
    std::optional<int32_t> recurrentSnapshotSlot;
    std::optional<int32_t> partialKvSnapshotSlot;
    std::optional<int32_t> exactCheckpointLength;
    std::optional<SwaWindowState> swaWindowState;

    std::vector<ResourceId> resources() const;
    std::optional<HybridCheckpointKey> hybridKey() const;
};

struct RecordInsertResult
{
    RecordId id{};
    bool inserted{};
};

//! Owns complete cache records and their exact-key index. Record eviction order is not a second LRU: it derives from
//! the shared BlockTree access clock so a base-page hit refreshes its owning record's recency with no extra
//! bookkeeping.
//!
//! The store owns host metadata but does not modify ResourcePools references or base/draft lookup indices; those
//! cross-component updates belong to ContextCacheManager. Each record carries a monotonic recency stamp taken from the
//! tree clock at insert and touch. lruToMru() folds that stamp together with the live tree recency of the record's
//! terminal base page, so a record with a recently walked base path sorts toward MRU. Records with no base path
//! (hybrid checkpoints) rank purely by their stamp. An exact duplicate reuses the existing record and restamps it.
//! When constructed without a tree (standalone tests) the stamp alone orders records, matching a plain insertion LRU.
class CacheRecordStore
{
public:
    //! If non-null, `tree` supplies the shared recency clock and must outlive this store. A null tree selects the
    //! standalone fallback clock used by unit tests, where records order purely by insertion/touch sequence.
    explicit CacheRecordStore(int32_t maxRecords, BlockTree const* tree = nullptr);
    CacheRecordStore(CacheRecordStore const&) = delete;
    CacheRecordStore& operator=(CacheRecordStore const&) = delete;
    CacheRecordStore(CacheRecordStore&&) = delete;
    CacheRecordStore& operator=(CacheRecordStore&&) = delete;

    //! Insert with the strong exception guarantee. An exact duplicate is touched, not replaced.
    //! This store does not enforce maxRecords; the manager may hold one transient extra during atomic publication.
    RecordInsertResult insert(CacheRecord record);
    std::optional<RecordId> find(CacheRecordKey const& key) const;
    std::optional<RecordId> findHybrid(HybridCheckpointKey const& key) const;
    //! Ready checkpoint lengths in descending order, excluding exact-input and longer endpoints.
    std::vector<int32_t> hybridCandidateLengths(int32_t inputTokenCount) const;
    CacheRecord const& get(RecordId id) const;
    bool contains(RecordId id) const noexcept;
    //! Attach coherent speculative state to a base-only record without changing base identity or record ownership.
    void setSpecState(RecordId id, SpecPagedStateRecord state);
    void touch(RecordId id);
    CacheRecord erase(RecordId id);
    //! Record IDs ordered least-recently-used first, most-recently-used last. Order reflects the shared tree clock:
    //! each record's effective recency is the larger of its own stamp and the live access recency of its terminal
    //! base page, so a base-page hit alone moves the owning record toward MRU.
    std::vector<RecordId> lruToMru() const;
    size_t size() const noexcept;
    int32_t maxRecords() const noexcept;

private:
    //! Advance the shared tree clock, or an internal counter when no tree is attached.
    uint64_t nextRecencyStamp() const;
    //! Effective recency used for eviction ordering: max of the record's own stamp and its terminal base page recency.
    uint64_t effectiveRecency(CacheRecord const& record, uint64_t recencySeq) const;

    struct Entry
    {
        CacheRecord record;
        uint64_t recencySeq{};
    };

    RecordId mNextId{1};
    int32_t mMaxRecords{};
    BlockTree const* mTree{};
    mutable uint64_t mFallbackClock{};
    std::unordered_map<RecordId, Entry> mRecords;
    std::unordered_map<CacheRecordKey, RecordId> mExactIndex;
    std::unordered_map<HybridCheckpointKey, RecordId> mHybridIndex;
};

} // namespace rt
} // namespace trt_edgellm
