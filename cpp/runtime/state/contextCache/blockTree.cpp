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

#include "common/checkMacros.h"
#include "common/logger.h"

#include <algorithm>
#include <cstddef>
#include <unordered_set>

namespace trt_edgellm
{
namespace rt
{

std::optional<PageId> BlockTree::lookup(BlockHash const& hash) const
{
    auto const it = mNodes.find(hash);
    if (it == mNodes.end())
    {
        return std::nullopt;
    }
    return it->second.page;
}

BaseInsertResult BlockTree::insert(BlockHash hash, PageId proposedPage)
{
    auto const it = mNodes.find(hash);
    if (it != mNodes.end())
    {
        return BaseInsertResult{it->second.page, false};
    }

    ELLM_CHECK(proposedPage >= 0, "Cannot index a negative context cache page ID");
    ELLM_CHECK(mReverse.find(proposedPage) == mReverse.end(), "Context cache page is already indexed by another block");

    TreeNode node;
    node.page = proposedPage;
    node.parentHash = kCHAIN_ROOT;
    node.lastAccessSeq = ++mAccessSeq;
    mNodes.emplace(hash, std::move(node));
    mReverse.emplace(proposedPage, hash);
    addToLru(hash);
    return BaseInsertResult{proposedPage, true};
}

void BlockTree::erasePage(PageId page)
{
    auto const reverseIt = mReverse.find(page);
    if (reverseIt == mReverse.end())
    {
        return;
    }
    BlockHash const hash = reverseIt->second;
    mReverse.erase(reverseIt);

    auto const nodeIt = mNodes.find(hash);
    if (nodeIt == mNodes.end())
    {
        return;
    }

    BlockHash const parentHash = nodeIt->second.parentHash;

    // Remove from parent's child list.
    auto parentIt = mNodes.find(parentHash);
    if (parentIt != mNodes.end())
    {
        auto& children = parentIt->second.childHashes;
        children.erase(std::remove(children.begin(), children.end(), hash), children.end());
        if (children.empty())
        {
            addToLru(parentHash);
        }
    }

    // Remove from LRU.
    removeFromLru(hash);

    // Remove node.
    mNodes.erase(nodeIt);
}

BaseLookupResult BlockTree::lookupPrefix(std::vector<BlockHash> const& hashes) const
{
    BaseLookupResult result;

    for (auto const& hash : hashes)
    {
        auto const it = mNodes.find(hash);
        if (it == mNodes.end())
        {
            break;
        }
        result.pageIds.push_back(it->second.page);
        result.matchedHashes.push_back(hash);
        it->second.lastAccessSeq = ++mAccessSeq;
        promoteToMru(hash);
    }
    return result;
}

std::vector<PageId> BlockTree::insertPath(std::vector<BlockHash> const& hashes, std::vector<PageId> const& pages)
{
    ELLM_CHECK(hashes.size() == pages.size(), "insertPath: hashes and pages must have equal length");

    // Pre-validate: check for reverse-map conflicts before mutating the tree.
    for (size_t i = 0; i < hashes.size(); ++i)
    {
        if (mNodes.find(hashes[i]) == mNodes.end())
        {
            ELLM_CHECK(
                mReverse.find(pages[i]) == mReverse.end(), "Context cache page is already indexed by another block");
        }
    }

    std::vector<PageId> canonicalPages;
    canonicalPages.reserve(hashes.size());

    for (size_t i = 0; i < hashes.size(); ++i)
    {
        BlockHash const& hash = hashes[i];
        auto const it = mNodes.find(hash);

        if (it != mNodes.end())
        {
            // First-committer-wins: existing node keeps its page.
            canonicalPages.push_back(it->second.page);
            it->second.lastAccessSeq = ++mAccessSeq;
            promoteToMru(hash);

            // Adopt orphan: if this existing node has no parent link but a predecessor exists in the path,
            // establish the parent-child relationship. This fixes nodes originally created via single insert().
            if (i > 0 && it->second.parentHash == kCHAIN_ROOT)
            {
                BlockHash const& predecessorHash = hashes[i - 1];
                auto parentIt = mNodes.find(predecessorHash);
                if (parentIt != mNodes.end())
                {
                    it->second.parentHash = predecessorHash;
                    auto& children = parentIt->second.childHashes;
                    if (std::find(children.begin(), children.end(), hash) == children.end())
                    {
                        children.push_back(hash);
                        removeFromLru(predecessorHash);
                    }
                }
            }
            continue;
        }

        // Create new node.
        TreeNode node;
        node.page = pages[i];
        node.parentHash = (i == 0) ? kCHAIN_ROOT : hashes[i - 1];
        node.lastAccessSeq = ++mAccessSeq;

        mNodes.emplace(hash, std::move(node));
        mReverse.emplace(pages[i], hash);

        // Link as child of parent (if parent exists in the tree).
        if (i > 0)
        {
            auto parentIt = mNodes.find(hashes[i - 1]);
            if (parentIt != mNodes.end())
            {
                parentIt->second.childHashes.push_back(hash);
                // Parent gained a child — remove from LRU if present.
                removeFromLru(hashes[i - 1]);
            }
        }

        // New node is a leaf — add to LRU (MRU end).
        addToLru(hash);
        canonicalPages.push_back(pages[i]);
    }

    return canonicalPages;
}

int32_t BlockTree::evictableLeafCount(std::vector<PageId> const& excludePages) const
{
    std::unordered_set<PageId> excluded(excludePages.begin(), excludePages.end());
    int32_t count = 0;

    for (auto const& hash : mLru)
    {
        auto const nodeIt = mNodes.find(hash);
        if (nodeIt == mNodes.end())
        {
            continue;
        }
        if (excluded.count(nodeIt->second.page) > 0)
        {
            continue;
        }
        if (nodeIt->second.activeRefCount > 0)
        {
            continue;
        }
        if (nodeIt->second.cacheRefCount > 1)
        {
            continue;
        }
        ++count;
    }
    return count;
}

std::vector<PageId> BlockTree::evictLeaves(int32_t count, std::vector<PageId> const& excludePages)
{
    std::unordered_set<PageId> excluded(excludePages.begin(), excludePages.end());
    std::vector<PageId> freed;

    auto it = mLru.begin();
    while (it != mLru.end() && static_cast<int32_t>(freed.size()) < count)
    {
        BlockHash const hash = *it;
        auto nodeIt = mNodes.find(hash);
        if (nodeIt == mNodes.end())
        {
            // Stale entry — remove and continue.
            it = mLru.erase(it);
            mLruIndex.erase(hash);
            continue;
        }

        // Skip if page is excluded.
        if (excluded.count(nodeIt->second.page) > 0)
        {
            ++it;
            continue;
        }

        // Skip if page is pinned by an in-flight request.
        if (nodeIt->second.activeRefCount > 0)
        {
            ++it;
            continue;
        }

        // Skip if page is shared by multiple records (won't free the pool resource).
        if (nodeIt->second.cacheRefCount > 1)
        {
            ++it;
            continue;
        }

        // Evict this leaf.
        PageId const freedPage = nodeIt->second.page;
        BlockHash const parentHash = nodeIt->second.parentHash;

        // Remove from LRU.
        it = mLru.erase(it);
        mLruIndex.erase(hash);

        // Remove from parent's child list.
        auto parentIt = mNodes.find(parentHash);
        if (parentIt != mNodes.end())
        {
            auto& children = parentIt->second.childHashes;
            children.erase(std::remove(children.begin(), children.end(), hash), children.end());

            // If parent becomes childless, add it to LRU (MRU end).
            if (children.empty())
            {
                addToLru(parentHash);
            }
        }

        // Remove from reverse map and node map.
        mReverse.erase(freedPage);
        mNodes.erase(nodeIt);
        freed.push_back(freedPage);
    }

    if (!freed.empty())
    {
        LOG_DEBUG("BlockTree::evictLeaves: evicted %zu/%d leaves (treeSize=%zu)", freed.size(), count, mNodes.size());
    }
    return freed;
}

size_t BlockTree::size() const noexcept
{
    return mNodes.size();
}

uint64_t BlockTree::tick() const noexcept
{
    return ++mAccessSeq;
}

uint64_t BlockTree::nodeRecency(PageId page) const
{
    TreeNode const* node = findNode(page);
    return node != nullptr ? node->lastAccessSeq : 0;
}

TreeNode const* BlockTree::findNode(PageId page) const
{
    auto const reverseIt = mReverse.find(page);
    if (reverseIt == mReverse.end())
    {
        return nullptr;
    }
    auto const nodeIt = mNodes.find(reverseIt->second);
    if (nodeIt == mNodes.end())
    {
        return nullptr;
    }
    return &nodeIt->second;
}

void BlockTree::promoteToMru(BlockHash const& hash) const
{
    auto const indexIt = mLruIndex.find(hash);
    if (indexIt != mLruIndex.end())
    {
        mLru.erase(indexIt->second);
        mLru.push_back(hash);
        indexIt->second = std::prev(mLru.end());
    }
}

void BlockTree::addToLru(BlockHash const& hash)
{
    // Only add if not already present.
    if (mLruIndex.find(hash) == mLruIndex.end())
    {
        mLru.push_back(hash);
        mLruIndex[hash] = std::prev(mLru.end());
    }
}

void BlockTree::removeFromLru(BlockHash const& hash)
{
    auto const indexIt = mLruIndex.find(hash);
    if (indexIt != mLruIndex.end())
    {
        mLru.erase(indexIt->second);
        mLruIndex.erase(indexIt);
    }
}

bool BlockTree::addActiveRef(PageId page)
{
    auto const reverseIt = mReverse.find(page);
    if (reverseIt == mReverse.end())
    {
        return false;
    }
    auto const nodeIt = mNodes.find(reverseIt->second);
    ELLM_CHECK(nodeIt != mNodes.end(), "Reverse map references a missing node");
    ++nodeIt->second.activeRefCount;
    return true;
}

bool BlockTree::releaseActiveRef(PageId page)
{
    auto const reverseIt = mReverse.find(page);
    if (reverseIt == mReverse.end())
    {
        return false;
    }
    auto const nodeIt = mNodes.find(reverseIt->second);
    ELLM_CHECK(nodeIt != mNodes.end(), "Reverse map references a missing node");
    if (nodeIt->second.activeRefCount == 0)
    {
        return false;
    }
    --nodeIt->second.activeRefCount;
    return true;
}

void BlockTree::addCacheRef(PageId page)
{
    auto const reverseIt = mReverse.find(page);
    ELLM_CHECK(reverseIt != mReverse.end(), "Cannot add cache ref to unindexed page");
    auto const nodeIt = mNodes.find(reverseIt->second);
    ELLM_CHECK(nodeIt != mNodes.end(), "Reverse map references a missing node");
    ++nodeIt->second.cacheRefCount;
}

void BlockTree::releaseCacheRef(PageId page)
{
    auto const reverseIt = mReverse.find(page);
    ELLM_CHECK(reverseIt != mReverse.end(), "Cannot release cache ref from unindexed page");
    auto const nodeIt = mNodes.find(reverseIt->second);
    ELLM_CHECK(nodeIt != mNodes.end(), "Reverse map references a missing node");
    ELLM_CHECK(nodeIt->second.cacheRefCount > 0, "Cache reference count underflow");
    --nodeIt->second.cacheRefCount;
}

int32_t BlockTree::activeRefCount(PageId page) const
{
    TreeNode const* node = findNode(page);
    return node != nullptr ? node->activeRefCount : 0;
}

int32_t BlockTree::cacheRefCount(PageId page) const
{
    TreeNode const* node = findNode(page);
    return node != nullptr ? node->cacheRefCount : 0;
}

void BlockTree::setAnnotation(PageId page, NodeAnnotation annotation)
{
    auto const reverseIt = mReverse.find(page);
    ELLM_CHECK(reverseIt != mReverse.end(), "Cannot annotate unindexed page");
    auto const nodeIt = mNodes.find(reverseIt->second);
    ELLM_CHECK(nodeIt != mNodes.end(), "Reverse map references a missing node");

    auto& annotations = nodeIt->second.annotations;
    for (auto& existing : annotations)
    {
        if (existing.key == annotation.key)
        {
            existing.payload = std::move(annotation.payload);
            return;
        }
    }
    annotations.push_back(std::move(annotation));
}

std::any const* BlockTree::getAnnotation(PageId page, NodeAnnotationKey key) const
{
    TreeNode const* node = findNode(page);
    if (node == nullptr)
    {
        return nullptr;
    }
    for (auto const& annotation : node->annotations)
    {
        if (annotation.key == key)
        {
            return &annotation.payload;
        }
    }
    return nullptr;
}

void BlockTree::removeAnnotation(PageId page, NodeAnnotationKey key)
{
    auto const reverseIt = mReverse.find(page);
    if (reverseIt == mReverse.end())
    {
        return;
    }
    auto const nodeIt = mNodes.find(reverseIt->second);
    if (nodeIt == mNodes.end())
    {
        return;
    }
    auto& annotations = nodeIt->second.annotations;
    annotations.erase(
        std::remove_if(annotations.begin(), annotations.end(), [key](NodeAnnotation const& a) { return a.key == key; }),
        annotations.end());
}

} // namespace rt
} // namespace trt_edgellm
