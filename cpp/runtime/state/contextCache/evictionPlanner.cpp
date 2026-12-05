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

#include "runtime/state/contextCache/evictionPlanner.h"

#include "common/checkMacros.h"
#include "runtime/state/contextCache/blockTree.h"
#include "runtime/state/contextCache/cacheRecord.h"
#include "runtime/state/contextCache/resourcePools.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <unordered_map>

namespace trt_edgellm
{
namespace rt
{
namespace
{

constexpr std::array<ResourceType, 5> kRESOURCE_TYPES{ResourceType::kBaseKvPage, ResourceType::kDraftKvPage,
    ResourceType::kRecurrentSnapshot, ResourceType::kPartialKvSnapshot, ResourceType::kSwaKvPage};

} // namespace

TreeEvictionPlan EvictionPlanner::planWithTree(ResourceDemand const& demand, ResourcePools const& pools,
    BlockTree const& tree, CacheRecordStore const& records, std::vector<PageId> const& excludePages,
    std::optional<RecordId> mruRecord)
{
    ELLM_CHECK(demand.isNonNegative(), "Context cache eviction demand must be non-negative");

    // Base pages: try tree-leaf eviction first, then fall back to record eviction for any shortfall.
    int32_t const baseFree = pools.freeCount(ResourceType::kBaseKvPage);
    int32_t const baseDeficit = std::max(0, demand.baseKvPages - baseFree);
    int32_t const evictableFromTree = (baseDeficit > 0) ? tree.evictableLeafCount(excludePages) : 0;
    int32_t const basePagesToEvictFromTree = std::min(baseDeficit, evictableFromTree);
    int32_t const remainingBaseDeficit = baseDeficit - basePagesToEvictFromTree;

    // Non-base + remaining base demand that must come from record eviction.
    ResourceDemand recordDemand{remainingBaseDeficit, demand.draftKvPages, demand.recurrentSnapshotSlots,
        demand.partialKvSnapshotSlots, demand.swaKvPages};

    TreeEvictionPlan result;
    result.basePagesToEvict = basePagesToEvictFromTree;

    // Check if record eviction is needed at all.
    bool const recordEvictionNeeded = recordDemand.baseKvPages > 0 || recordDemand.draftKvPages > 0
        || recordDemand.recurrentSnapshotSlots > 0 || recordDemand.partialKvSnapshotSlots > 0
        || recordDemand.swaKvPages > 0;

    if (!recordEvictionNeeded)
    {
        // Tree leaves (if any) plus free pool pages satisfy all demand.
        result.feasible = true;
        return result;
    }

    // Check if free pools already cover the record demand.
    if (pools.freeCount(ResourceType::kBaseKvPage) + basePagesToEvictFromTree >= demand.baseKvPages
        && pools.freeCount(ResourceType::kDraftKvPage) >= recordDemand.draftKvPages
        && pools.freeCount(ResourceType::kRecurrentSnapshot) >= recordDemand.recurrentSnapshotSlots
        && pools.freeCount(ResourceType::kPartialKvSnapshot) >= recordDemand.partialKvSnapshotSlots
        && pools.freeCount(ResourceType::kSwaKvPage) >= recordDemand.swaKvPages && remainingBaseDeficit <= 0)
    {
        result.feasible = true;
        return result;
    }

    // Walk records LRU→MRU, simulate releases of ALL resource types for the remaining demand.
    std::unordered_map<ResourceId, int32_t> simulatedCacheRefs;
    std::vector<RecordId> evictionOrder = records.lruToMru();
    if (mruRecord.has_value())
    {
        auto const hit = std::find(evictionOrder.begin(), evictionOrder.end(), *mruRecord);
        ELLM_CHECK(hit != evictionOrder.end(), "Context cache MRU override record does not exist");
        evictionOrder.erase(hit);
        evictionOrder.push_back(*mruRecord);
    }

    for (RecordId const recordId : evictionOrder)
    {
        result.recordVictims.push_back(recordId);
        for (ResourceId const& resource : records.get(recordId).resources())
        {
            auto simulatedRef = simulatedCacheRefs.find(resource);
            if (simulatedRef == simulatedCacheRefs.end())
            {
                // Base pages are owned per-record by the tree node cacheRef; the pool only carries a 0/1
                // reservation. Seed the simulation from the authoritative per-record count so a prefix shared
                // by N records is not mistaken for a single owner.
                int32_t const startRef = (resource.type == ResourceType::kBaseKvPage)
                    ? tree.cacheRefCount(resource.index)
                    : pools.cacheRefCount(resource);
                simulatedRef = simulatedCacheRefs.emplace(resource, startRef).first;
            }
            ELLM_CHECK(
                simulatedRef->second > 0, "Context cache eviction record releases a resource with no cache reference");
            --simulatedRef->second;
            if (simulatedRef->second == 0 && pools.activeRefCount(resource) == 0)
            {
                ++result.nonBaseReclaimed.get(resource.type);
            }
        }

        // Check if the remaining demand (after tree-leaf eviction) is satisfied by record eviction.
        // Use recordDemand (which already subtracted basePagesToEvictFromTree) to avoid double-counting.
        bool satisfied = true;
        for (ResourceType const type : kRESOURCE_TYPES)
        {
            int64_t const available
                = static_cast<int64_t>(pools.freeCount(type)) + static_cast<int64_t>(result.nonBaseReclaimed.get(type));
            int64_t const required = (type == ResourceType::kBaseKvPage) ? static_cast<int64_t>(recordDemand.get(type))
                                                                         : static_cast<int64_t>(demand.get(type));
            if (available < required)
            {
                satisfied = false;
                break;
            }
        }
        if (satisfied)
        {
            result.feasible = true;
            return result;
        }
    }
    return TreeEvictionPlan{};
}

} // namespace rt
} // namespace trt_edgellm
