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

#include "runtime/state/contextCache/blockTree.h"
#include "runtime/state/contextCache/cacheRecord.h"
#include "runtime/state/contextCache/resourcePools.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace trt_edgellm::rt;

namespace
{

constexpr BlockHash kHASH_A{0x1111111111111111ULL, 0xAAAAAAAAAAAAAAAAULL};
constexpr BlockHash kHASH_B{0x2222222222222222ULL, 0xBBBBBBBBBBBBBBBBULL};
constexpr BlockHash kHASH_C{0x3333333333333333ULL, 0xCCCCCCCCCCCCCCCCULL};
constexpr BlockHash kHASH_D{0x4444444444444444ULL, 0xDDDDDDDDDDDDDDDDULL};

std::vector<ResourceId> allocateResources(ResourcePools& pools, ResourceDemand const& demand)
{
    auto resources = pools.allocate(demand);
    if (!resources.has_value())
    {
        throw std::runtime_error("Test resource allocation failed");
    }
    return std::move(*resources);
}

void releaseActiveRefs(ResourcePools& pools, std::vector<ResourceId> const& resources)
{
    for (ResourceId const& resource : resources)
    {
        pools.releaseActiveRef(resource);
    }
}

} // namespace

TEST(ContextCacheEvictionPlannerTests, TreePlanSatisfiesBaseDemandFromLeaves)
{
    // 4 base page capacity, all allocated and cached in tree.
    ResourcePools pools(ResourceDemand{4, 0, 0, 0});
    auto resources = allocateResources(pools, ResourceDemand{4, 0, 0, 0});

    BlockTree tree;
    CacheRecordStore records(4);
    // Insert as two branches: A→B and A→C→D (pages 0,1 and 0,2,3)
    tree.insertPath({kHASH_A, kHASH_B}, {resources[0].index, resources[1].index});
    tree.insertPath({kHASH_A, kHASH_C, kHASH_D}, {resources[0].index, resources[2].index, resources[3].index});
    // Add cache refs before releasing active refs (pool requires resource to be allocated).
    for (auto const& r : resources)
    {
        pools.addCacheRef(r);
        tree.addCacheRef(r.index);
    }
    // Extra cache ref on shared page A (two paths use it).
    pools.addCacheRef(resources[0]);
    tree.addCacheRef(resources[0].index);
    releaseActiveRefs(pools, resources);

    // Record owning pages 0,1.
    CacheRecord record1;
    record1.basePagePath = {resources[0].index, resources[1].index};
    record1.logicalBlockHashes = {kHASH_A, kHASH_B};
    record1.key = CacheRecordKey{kHASH_B, 2};
    records.insert(std::move(record1));

    // Record owning pages 0,2,3.
    CacheRecord record2;
    record2.basePagePath = {resources[0].index, resources[2].index, resources[3].index};
    record2.logicalBlockHashes = {kHASH_A, kHASH_C, kHASH_D};
    record2.key = CacheRecordKey{kHASH_D, 3};
    records.insert(std::move(record2));

    // Demand 2 base pages. Free count is 0, but tree has evictable leaves (B, D).
    TreeEvictionPlan const plan = EvictionPlanner::planWithTree(ResourceDemand{2, 0, 0, 0}, pools, tree, records, {});

    EXPECT_TRUE(plan.feasible);
    EXPECT_EQ(plan.basePagesToEvict, 2);
    EXPECT_TRUE(plan.recordVictims.empty());
}

TEST(ContextCacheEvictionPlannerTests, TreePlanFeasibleWithFreePages)
{
    // 4 base capacity, 2 allocated/cached, 2 free.
    ResourcePools pools(ResourceDemand{4, 0, 0, 0});
    auto resources = allocateResources(pools, ResourceDemand{2, 0, 0, 0});

    BlockTree tree;
    CacheRecordStore records(2);
    tree.insertPath({kHASH_A, kHASH_B}, {resources[0].index, resources[1].index});
    for (auto const& r : resources)
    {
        pools.addCacheRef(r);
        tree.addCacheRef(r.index);
    }
    releaseActiveRefs(pools, resources);

    // Demand 2 base pages — satisfied from free pool alone.
    TreeEvictionPlan const plan = EvictionPlanner::planWithTree(ResourceDemand{2, 0, 0, 0}, pools, tree, records, {});

    EXPECT_TRUE(plan.feasible);
    EXPECT_EQ(plan.basePagesToEvict, 0);
    EXPECT_TRUE(plan.recordVictims.empty());
}

TEST(ContextCacheEvictionPlannerTests, TreePlanFallsBackToRecordsForNonBase)
{
    // Need draft pages — must evict records.
    ResourcePools pools(ResourceDemand{2, 2, 0, 0});
    auto resources = allocateResources(pools, ResourceDemand{2, 2, 0, 0});

    BlockTree tree;
    CacheRecordStore records(2);

    // Pages are base: resources[0], resources[1]. Draft: resources[2], resources[3].
    tree.insertPath({kHASH_A, kHASH_B}, {resources[0].index, resources[1].index});
    for (int i = 0; i < 2; ++i)
    {
        pools.addCacheRef(resources[i]);
        tree.addCacheRef(resources[i].index);
    }
    pools.addCacheRef(resources[2]);
    pools.addCacheRef(resources[3]);
    releaseActiveRefs(pools, resources);

    // Record with draft pages.
    CacheRecord record;
    record.basePagePath = {resources[0].index, resources[1].index};
    record.specState = SpecPagedStateRecord{{resources[2].index, resources[3].index}};
    record.logicalBlockHashes = {kHASH_A, kHASH_B};
    record.key = CacheRecordKey{kHASH_B, 2};
    auto const inserted = records.insert(std::move(record));

    // Demand 1 draft page.
    TreeEvictionPlan const plan = EvictionPlanner::planWithTree(ResourceDemand{0, 1, 0, 0}, pools, tree, records, {});

    EXPECT_TRUE(plan.feasible);
    EXPECT_EQ(plan.basePagesToEvict, 0);
    ASSERT_EQ(plan.recordVictims.size(), 1U);
    EXPECT_EQ(plan.recordVictims[0], inserted.id);
}

TEST(ContextCacheEvictionPlannerTests, TreePlanInfeasibleWhenNotEnoughLeaves)
{
    // 2 base pages, all cached, but all have active refs.
    ResourcePools pools(ResourceDemand{2, 0, 0, 0});
    auto resources = allocateResources(pools, ResourceDemand{2, 0, 0, 0});
    // Keep active refs — don't release.

    BlockTree tree;
    CacheRecordStore records(2);
    tree.insertPath({kHASH_A, kHASH_B}, {resources[0].index, resources[1].index});
    for (auto const& r : resources)
    {
        pools.addCacheRef(r);
        tree.addCacheRef(r.index);
        tree.addActiveRef(r.index);
    }

    // Demand 1 base page. Free=0, evictable leaves=0 (all active-pinned).
    TreeEvictionPlan const plan = EvictionPlanner::planWithTree(ResourceDemand{1, 0, 0, 0}, pools, tree, records, {});

    EXPECT_FALSE(plan.feasible);
}

TEST(ContextCacheEvictionPlannerTests, TreePlanExcludesActiveRefPages)
{
    // 3 base pages: two are leaves, one is pinned.
    ResourcePools pools(ResourceDemand{3, 0, 0, 0});
    auto resources = allocateResources(pools, ResourceDemand{3, 0, 0, 0});

    BlockTree tree;
    CacheRecordStore records(2);
    // A→B, A→C as two branches.
    tree.insertPath({kHASH_A, kHASH_B}, {resources[0].index, resources[1].index});
    tree.insertPath({kHASH_A, kHASH_C}, {resources[0].index, resources[2].index});
    for (auto const& r : resources)
    {
        pools.addCacheRef(r);
        tree.addCacheRef(r.index);
    }
    pools.addCacheRef(resources[0]);
    tree.addCacheRef(resources[0].index);
    releaseActiveRefs(pools, resources);

    // Pin page B via active ref in tree.
    tree.addActiveRef(resources[1].index);

    // Demand 2 base pages. Only 1 leaf is evictable (C, not B).
    TreeEvictionPlan const plan = EvictionPlanner::planWithTree(ResourceDemand{2, 0, 0, 0}, pools, tree, records, {});

    // Only 1 evictable leaf (C), need 2 — infeasible.
    EXPECT_FALSE(plan.feasible);
}

TEST(ContextCacheEvictionPlannerTests, TreePlanExcludesPagesInExcludeList)
{
    ResourcePools pools(ResourceDemand{3, 0, 0, 0});
    auto resources = allocateResources(pools, ResourceDemand{3, 0, 0, 0});

    BlockTree tree;
    CacheRecordStore records(2);
    tree.insertPath({kHASH_A, kHASH_B}, {resources[0].index, resources[1].index});
    tree.insertPath({kHASH_A, kHASH_C}, {resources[0].index, resources[2].index});
    for (auto const& r : resources)
    {
        pools.addCacheRef(r);
        tree.addCacheRef(r.index);
    }
    pools.addCacheRef(resources[0]);
    tree.addCacheRef(resources[0].index);
    releaseActiveRefs(pools, resources);

    // Exclude page B from eviction.
    std::vector<PageId> exclude = {resources[1].index};
    TreeEvictionPlan const plan
        = EvictionPlanner::planWithTree(ResourceDemand{2, 0, 0, 0}, pools, tree, records, exclude);

    // Only C is evictable, need 2 — infeasible.
    EXPECT_FALSE(plan.feasible);
}
