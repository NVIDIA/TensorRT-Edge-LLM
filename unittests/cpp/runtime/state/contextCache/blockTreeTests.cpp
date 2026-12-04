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

#include "runtime/state/contextCache/blockTree.h"

#include <gtest/gtest.h>

#include <any>
#include <cstdint>
#include <string>
#include <vector>

using namespace trt_edgellm::rt;

namespace
{

constexpr BlockHash kHASH_A{0x1111111111111111ULL, 0xAAAAAAAAAAAAAAAAULL};
constexpr BlockHash kHASH_B{0x2222222222222222ULL, 0xBBBBBBBBBBBBBBBBULL};
constexpr BlockHash kHASH_C{0x3333333333333333ULL, 0xCCCCCCCCCCCCCCCCULL};
constexpr BlockHash kHASH_D{0x4444444444444444ULL, 0xDDDDDDDDDDDDDDDDULL};
constexpr BlockHash kHASH_E{0x5555555555555555ULL, 0xEEEEEEEEEEEEEEEEULL};

class BlockTreeTest : public ::testing::Test
{
protected:
    BlockTree tree;
};

TEST_F(BlockTreeTest, EmptyTreeLookupReturnsNothing)
{
    auto const result = tree.lookupPrefix({kHASH_A, kHASH_B});
    EXPECT_TRUE(result.pageIds.empty());
    EXPECT_TRUE(result.matchedHashes.empty());
}

TEST_F(BlockTreeTest, EmptyTreeSizeIsZero)
{
    EXPECT_EQ(tree.size(), 0U);
}

TEST_F(BlockTreeTest, InsertSinglePathAndLookup)
{
    std::vector<BlockHash> hashes = {kHASH_A, kHASH_B, kHASH_C};
    std::vector<PageId> pages = {10, 20, 30};

    auto const canonical = tree.insertPath(hashes, pages);
    ASSERT_EQ(canonical.size(), 3U);
    EXPECT_EQ(canonical[0], 10);
    EXPECT_EQ(canonical[1], 20);
    EXPECT_EQ(canonical[2], 30);
    EXPECT_EQ(tree.size(), 3U);

    auto const result = tree.lookupPrefix(hashes);
    ASSERT_EQ(result.pageIds.size(), 3U);
    EXPECT_EQ(result.pageIds[0], 10);
    EXPECT_EQ(result.pageIds[1], 20);
    EXPECT_EQ(result.pageIds[2], 30);
    ASSERT_EQ(result.matchedHashes.size(), 3U);
    EXPECT_EQ(result.matchedHashes[0], kHASH_A);
    EXPECT_EQ(result.matchedHashes[1], kHASH_B);
    EXPECT_EQ(result.matchedHashes[2], kHASH_C);
}

TEST_F(BlockTreeTest, InsertOverlappingPathsFirstCommitterWins)
{
    std::vector<BlockHash> path1 = {kHASH_A, kHASH_B, kHASH_C};
    std::vector<PageId> pages1 = {10, 20, 30};
    tree.insertPath(path1, pages1);

    // Overlapping path shares first two hashes but uses different pages.
    std::vector<BlockHash> path2 = {kHASH_A, kHASH_B, kHASH_D};
    std::vector<PageId> pages2 = {99, 88, 77};

    auto const canonical = tree.insertPath(path2, pages2);
    // First two already existed — first committer wins.
    EXPECT_EQ(canonical[0], 10);
    EXPECT_EQ(canonical[1], 20);
    // Third is new.
    EXPECT_EQ(canonical[2], 77);
    EXPECT_EQ(tree.size(), 4U);
}

TEST_F(BlockTreeTest, InsertSamePathTwiceNoDuplicates)
{
    std::vector<BlockHash> hashes = {kHASH_A, kHASH_B};
    std::vector<PageId> pages = {10, 20};

    tree.insertPath(hashes, pages);
    auto const canonical = tree.insertPath(hashes, {99, 88});

    // First committer wins — original pages returned.
    EXPECT_EQ(canonical[0], 10);
    EXPECT_EQ(canonical[1], 20);
    EXPECT_EQ(tree.size(), 2U);
}

TEST_F(BlockTreeTest, LookupStopsAtFirstMiss)
{
    tree.insertPath({kHASH_A, kHASH_B}, {10, 20});

    // Lookup with a hash that doesn't exist after the first two.
    auto const result = tree.lookupPrefix({kHASH_A, kHASH_B, kHASH_C});
    ASSERT_EQ(result.pageIds.size(), 2U);
    EXPECT_EQ(result.pageIds[0], 10);
    EXPECT_EQ(result.pageIds[1], 20);
}

TEST_F(BlockTreeTest, LookupMissesFromStart)
{
    tree.insertPath({kHASH_A, kHASH_B}, {10, 20});

    auto const result = tree.lookupPrefix({kHASH_C, kHASH_D});
    EXPECT_TRUE(result.pageIds.empty());
}

TEST_F(BlockTreeTest, EvictLeavesBasic)
{
    // Insert two independent branches: A→B and A→C
    tree.insertPath({kHASH_A, kHASH_B}, {10, 20});
    tree.insertPath({kHASH_A, kHASH_C}, {10, 30});

    // B and C are leaves. Evict 1 leaf.
    auto const freed = tree.evictLeaves(1, {});
    ASSERT_EQ(freed.size(), 1U);
    EXPECT_EQ(tree.size(), 2U);
}

TEST_F(BlockTreeTest, EvictLeavesCascadesToParent)
{
    // Single chain: A → B → C
    tree.insertPath({kHASH_A, kHASH_B, kHASH_C}, {10, 20, 30});
    EXPECT_EQ(tree.size(), 3U);

    // Only C is a leaf. Evict it.
    auto freed = tree.evictLeaves(1, {});
    ASSERT_EQ(freed.size(), 1U);
    EXPECT_EQ(freed[0], 30);
    EXPECT_EQ(tree.size(), 2U);

    // Now B is a leaf. Evict it.
    freed = tree.evictLeaves(1, {});
    ASSERT_EQ(freed.size(), 1U);
    EXPECT_EQ(freed[0], 20);
    EXPECT_EQ(tree.size(), 1U);

    // Now A is a leaf. Evict it.
    freed = tree.evictLeaves(1, {});
    ASSERT_EQ(freed.size(), 1U);
    EXPECT_EQ(freed[0], 10);
    EXPECT_EQ(tree.size(), 0U);
}

TEST_F(BlockTreeTest, EvictExcludePages)
{
    tree.insertPath({kHASH_A, kHASH_B}, {10, 20});
    tree.insertPath({kHASH_A, kHASH_C}, {10, 30});

    // Exclude page 20 (node B). Only C should be evicted.
    auto const freed = tree.evictLeaves(2, {20});
    ASSERT_EQ(freed.size(), 1U);
    EXPECT_EQ(freed[0], 30);
}

TEST_F(BlockTreeTest, LruOrderingOlderEvictedFirst)
{
    // Insert A→B first, then A→C. B is older leaf than C.
    tree.insertPath({kHASH_A, kHASH_B}, {10, 20});
    tree.insertPath({kHASH_A, kHASH_C}, {10, 30});

    // First eviction should get B (older).
    auto const freed = tree.evictLeaves(1, {});
    ASSERT_EQ(freed.size(), 1U);
    EXPECT_EQ(freed[0], 20);
}

TEST_F(BlockTreeTest, LookupPromotesInLru)
{
    // Insert A→B first, then A→C.
    tree.insertPath({kHASH_A, kHASH_B}, {10, 20});
    tree.insertPath({kHASH_A, kHASH_C}, {10, 30});

    // Access B via lookup — promotes it to MRU.
    tree.lookupPrefix({kHASH_A, kHASH_B});

    // Now C should be evicted first (it's the LRU leaf).
    auto const freed = tree.evictLeaves(1, {});
    ASSERT_EQ(freed.size(), 1U);
    EXPECT_EQ(freed[0], 30);
}

TEST_F(BlockTreeTest, EvictMoreThanAvailable)
{
    tree.insertPath({kHASH_A}, {10});

    auto const freed = tree.evictLeaves(5, {});
    ASSERT_EQ(freed.size(), 1U);
    EXPECT_EQ(freed[0], 10);
    EXPECT_EQ(tree.size(), 0U);
}

TEST_F(BlockTreeTest, EvictFromEmptyTree)
{
    auto const freed = tree.evictLeaves(3, {});
    EXPECT_TRUE(freed.empty());
}

TEST_F(BlockTreeTest, SingleLookupFindsInsertedHash)
{
    tree.insert(kHASH_A, 10);
    auto const result = tree.lookup(kHASH_A);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(*result, 10);
}

TEST_F(BlockTreeTest, SingleLookupReturnsNulloptForMissing)
{
    EXPECT_FALSE(tree.lookup(kHASH_A).has_value());
}

TEST_F(BlockTreeTest, SingleInsertFirstCommitterWins)
{
    auto const first = tree.insert(kHASH_A, 10);
    auto const second = tree.insert(kHASH_A, 99);

    EXPECT_TRUE(first.inserted);
    EXPECT_EQ(first.canonicalPage, 10);
    EXPECT_FALSE(second.inserted);
    EXPECT_EQ(second.canonicalPage, 10);
    EXPECT_EQ(tree.size(), 1U);
}

TEST_F(BlockTreeTest, ErasePageRemovesNode)
{
    tree.insert(kHASH_A, 10);
    EXPECT_EQ(tree.size(), 1U);

    tree.erasePage(10);
    EXPECT_EQ(tree.size(), 0U);
    EXPECT_FALSE(tree.lookup(kHASH_A).has_value());
}

TEST_F(BlockTreeTest, ErasePageAbsentIsNoop)
{
    tree.insert(kHASH_A, 10);
    tree.erasePage(99);
    EXPECT_EQ(tree.size(), 1U);
}

TEST_F(BlockTreeTest, ErasePageCascadesParentToLru)
{
    tree.insertPath({kHASH_A, kHASH_B}, {10, 20});
    // B is the only leaf; A is not in LRU.
    tree.erasePage(20);
    EXPECT_EQ(tree.size(), 1U);

    // A should now be a leaf in LRU and evictable.
    auto const freed = tree.evictLeaves(1, {});
    ASSERT_EQ(freed.size(), 1U);
    EXPECT_EQ(freed[0], 10);
}

// --- Refcount tests ---

TEST_F(BlockTreeTest, ActiveRefCountDefaultsToZero)
{
    tree.insert(kHASH_A, 10);
    EXPECT_EQ(tree.activeRefCount(10), 0);
    EXPECT_EQ(tree.cacheRefCount(10), 0);
}

TEST_F(BlockTreeTest, AddAndReleaseActiveRef)
{
    tree.insert(kHASH_A, 10);
    tree.addActiveRef(10);
    EXPECT_EQ(tree.activeRefCount(10), 1);
    tree.addActiveRef(10);
    EXPECT_EQ(tree.activeRefCount(10), 2);
    tree.releaseActiveRef(10);
    EXPECT_EQ(tree.activeRefCount(10), 1);
    tree.releaseActiveRef(10);
    EXPECT_EQ(tree.activeRefCount(10), 0);
}

TEST_F(BlockTreeTest, AddAndReleaseCacheRef)
{
    tree.insert(kHASH_A, 10);
    tree.addCacheRef(10);
    EXPECT_EQ(tree.cacheRefCount(10), 1);
    tree.addCacheRef(10);
    EXPECT_EQ(tree.cacheRefCount(10), 2);
    tree.releaseCacheRef(10);
    EXPECT_EQ(tree.cacheRefCount(10), 1);
    tree.releaseCacheRef(10);
    EXPECT_EQ(tree.cacheRefCount(10), 0);
}

TEST_F(BlockTreeTest, RefCountOnUnindexedPageReturnsZero)
{
    EXPECT_EQ(tree.activeRefCount(99), 0);
    EXPECT_EQ(tree.cacheRefCount(99), 0);
}

TEST_F(BlockTreeTest, InsertPathNodesHaveZeroRefCounts)
{
    tree.insertPath({kHASH_A, kHASH_B, kHASH_C}, {10, 20, 30});
    EXPECT_EQ(tree.activeRefCount(10), 0);
    EXPECT_EQ(tree.cacheRefCount(10), 0);
    EXPECT_EQ(tree.activeRefCount(20), 0);
    EXPECT_EQ(tree.cacheRefCount(30), 0);
}

// --- Annotation tests ---

TEST_F(BlockTreeTest, SetAndGetAnnotation)
{
    tree.insert(kHASH_A, 10);
    tree.setAnnotation(10, NodeAnnotation{NodeAnnotationKey::kRecurrentSnapshot, 42});

    auto const* payload = tree.getAnnotation(10, NodeAnnotationKey::kRecurrentSnapshot);
    ASSERT_NE(payload, nullptr);
    ASSERT_TRUE(payload->has_value());
    EXPECT_EQ(std::any_cast<int>(*payload), 42);
}

TEST_F(BlockTreeTest, GetAnnotationMissingKeyReturnsNull)
{
    tree.insert(kHASH_A, 10);
    EXPECT_EQ(tree.getAnnotation(10, NodeAnnotationKey::kRecurrentSnapshot), nullptr);
}

TEST_F(BlockTreeTest, GetAnnotationMissingPageReturnsNull)
{
    EXPECT_EQ(tree.getAnnotation(99, NodeAnnotationKey::kRecurrentSnapshot), nullptr);
}

TEST_F(BlockTreeTest, SetAnnotationReplacesExisting)
{
    tree.insert(kHASH_A, 10);
    tree.setAnnotation(10, NodeAnnotation{NodeAnnotationKey::kDraftPath, std::string("old")});
    tree.setAnnotation(10, NodeAnnotation{NodeAnnotationKey::kDraftPath, std::string("new")});

    auto const* payload = tree.getAnnotation(10, NodeAnnotationKey::kDraftPath);
    ASSERT_NE(payload, nullptr);
    EXPECT_EQ(std::any_cast<std::string>(*payload), "new");
}

TEST_F(BlockTreeTest, MultipleAnnotationKeysCoexist)
{
    tree.insert(kHASH_A, 10);
    tree.setAnnotation(10, NodeAnnotation{NodeAnnotationKey::kRecurrentSnapshot, 1});
    tree.setAnnotation(10, NodeAnnotation{NodeAnnotationKey::kDraftPath, 2});

    auto const* snap = tree.getAnnotation(10, NodeAnnotationKey::kRecurrentSnapshot);
    auto const* draft = tree.getAnnotation(10, NodeAnnotationKey::kDraftPath);
    ASSERT_NE(snap, nullptr);
    ASSERT_NE(draft, nullptr);
    EXPECT_EQ(std::any_cast<int>(*snap), 1);
    EXPECT_EQ(std::any_cast<int>(*draft), 2);
}

TEST_F(BlockTreeTest, RemoveAnnotation)
{
    tree.insert(kHASH_A, 10);
    tree.setAnnotation(10, NodeAnnotation{NodeAnnotationKey::kPartialKvSnapshot, 99});
    tree.removeAnnotation(10, NodeAnnotationKey::kPartialKvSnapshot);
    EXPECT_EQ(tree.getAnnotation(10, NodeAnnotationKey::kPartialKvSnapshot), nullptr);
}

TEST_F(BlockTreeTest, RemoveAnnotationLeavesOthers)
{
    tree.insert(kHASH_A, 10);
    tree.setAnnotation(10, NodeAnnotation{NodeAnnotationKey::kRecurrentSnapshot, 1});
    tree.setAnnotation(10, NodeAnnotation{NodeAnnotationKey::kDraftPath, 2});
    tree.removeAnnotation(10, NodeAnnotationKey::kRecurrentSnapshot);

    EXPECT_EQ(tree.getAnnotation(10, NodeAnnotationKey::kRecurrentSnapshot), nullptr);
    auto const* draft = tree.getAnnotation(10, NodeAnnotationKey::kDraftPath);
    ASSERT_NE(draft, nullptr);
    EXPECT_EQ(std::any_cast<int>(*draft), 2);
}

TEST_F(BlockTreeTest, ErasePageClearsAnnotations)
{
    tree.insert(kHASH_A, 10);
    tree.setAnnotation(10, NodeAnnotation{NodeAnnotationKey::kRecurrentSnapshot, 42});
    tree.erasePage(10);
    EXPECT_EQ(tree.getAnnotation(10, NodeAnnotationKey::kRecurrentSnapshot), nullptr);
}

// --- evictableLeafCount tests ---

TEST_F(BlockTreeTest, EvictableLeafCountBasic)
{
    tree.insertPath({kHASH_A, kHASH_B}, {10, 20});
    tree.insertPath({kHASH_A, kHASH_C}, {10, 30});
    // B and C are leaves; A is interior.
    EXPECT_EQ(tree.evictableLeafCount({}), 2);
}

TEST_F(BlockTreeTest, EvictableLeafCountExcludesPages)
{
    tree.insertPath({kHASH_A, kHASH_B}, {10, 20});
    tree.insertPath({kHASH_A, kHASH_C}, {10, 30});
    EXPECT_EQ(tree.evictableLeafCount({20}), 1);
    EXPECT_EQ(tree.evictableLeafCount({20, 30}), 0);
}

TEST_F(BlockTreeTest, EvictableLeafCountRespectsActiveRef)
{
    tree.insertPath({kHASH_A, kHASH_B}, {10, 20});
    tree.insertPath({kHASH_A, kHASH_C}, {10, 30});
    tree.addActiveRef(20);
    EXPECT_EQ(tree.evictableLeafCount({}), 1);
    tree.releaseActiveRef(20);
    EXPECT_EQ(tree.evictableLeafCount({}), 2);
}

TEST_F(BlockTreeTest, EvictableLeafCountEmptyTree)
{
    EXPECT_EQ(tree.evictableLeafCount({}), 0);
}

// --- evictLeaves respects activeRef ---

TEST_F(BlockTreeTest, EvictLeavesSkipsActivePinnedPages)
{
    tree.insertPath({kHASH_A, kHASH_B}, {10, 20});
    tree.insertPath({kHASH_A, kHASH_C}, {10, 30});
    tree.addActiveRef(20);

    // Request eviction of 2 but page 20 is pinned.
    auto const freed = tree.evictLeaves(2, {});
    ASSERT_EQ(freed.size(), 1U);
    EXPECT_EQ(freed[0], 30);
    EXPECT_EQ(tree.size(), 2U);
}

TEST_F(BlockTreeTest, EvictLeavesEvictsAfterActiveRefReleased)
{
    tree.insertPath({kHASH_A, kHASH_B}, {10, 20});
    tree.addActiveRef(20);

    auto freed = tree.evictLeaves(1, {});
    EXPECT_TRUE(freed.empty());

    tree.releaseActiveRef(20);
    freed = tree.evictLeaves(1, {});
    ASSERT_EQ(freed.size(), 1U);
    EXPECT_EQ(freed[0], 20);
}

} // namespace
