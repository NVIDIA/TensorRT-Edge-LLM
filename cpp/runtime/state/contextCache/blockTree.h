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
#include "runtime/state/contextCache/blockIndex.h"
#include "runtime/state/contextCache/contextCacheTypes.h"

#include <any>
#include <cstddef>
#include <cstdint>
#include <list>
#include <optional>
#include <unordered_map>
#include <vector>

namespace trt_edgellm
{
namespace rt
{

//! Typed key for node annotations. Each subsystem registers a unique tag.
enum class NodeAnnotationKey : uint8_t
{
    kRecurrentSnapshot,
    kPartialKvSnapshot,
    kDraftPath,
};

//! Per-node annotation slot holding subsystem-specific state.
//!
//! Annotations are opaque payloads attached to tree nodes by their owning subsystem (hybrid snapshots, spec draft
//! state, media artifacts). The tree does not interpret annotation contents; it only provides storage and lifetime
//! tied to the node.
struct NodeAnnotation
{
    NodeAnnotationKey key{};
    std::any payload;
};

struct TreeNode
{
    PageId page{};
    BlockHash parentHash{};
    std::vector<BlockHash> childHashes;
    //! Monotonic access stamp from BlockTree::mAccessSeq. Higher == more recently accessed. Written by every walk
    //! (lookup/insert); read by nodeRecency() so records can derive their recency from their terminal base node.
    mutable uint64_t lastAccessSeq{};
    int32_t activeRefCount{};
    int32_t cacheRefCount{};
    std::vector<NodeAnnotation> annotations;
};

struct TreeLookupResult
{
    std::vector<PageId> pages;
    std::vector<BlockHash> matchedHashes;
};

//! Radix-tree block cache mapping hash chains to KV pages.
//!
//! Supports prefix lookup, first-committer-wins insertion, and LRU leaf eviction.
class BlockTree
{
public:
    //! Walk the hash sequence and return all consecutively matched pages.
    BaseLookupResult lookupPrefix(std::vector<BlockHash> const& hashes) const;

    //! Single-hash lookup returning the canonical page if present.
    std::optional<PageId> lookup(BlockHash const& hash) const;

    //! Single-hash first-committer-wins insertion. Finds parent automatically from existing tree state.
    BaseInsertResult insert(BlockHash hash, PageId proposedPage);

    //! Remove the node holding this page; cascades parent to LRU if it becomes childless.
    void erasePage(PageId page);

    //! Insert a complete root-to-leaf path of hashes with corresponding pages.
    //! hashes[0] is always a root-level block (its parent is kCHAIN_ROOT); subsequent entries chain from their
    //! predecessor. Callers must NOT pass a suffix — the full logical path is required for correct parent linkage.
    //! Returns canonical pages (first-committer-wins: existing nodes keep their original page).
    std::vector<PageId> insertPath(std::vector<BlockHash> const& hashes, std::vector<PageId> const& pages);

    //! Count leaves eligible for eviction: not in excludePages and activeRefCount == 0.
    int32_t evictableLeafCount(std::vector<PageId> const& excludePages) const;

    //! Evict up to `count` leaf nodes, skipping excluded or active-pinned pages. Returns freed pages.
    std::vector<PageId> evictLeaves(int32_t count, std::vector<PageId> const& excludePages);

    //! Number of nodes in the tree.
    size_t size() const noexcept;

    //! Advance and return the monotonic access clock. Each call yields a strictly larger value than the previous.
    //! Callers use this to stamp externally owned recency (e.g. a record's publish sequence) on the same timeline as
    //! tree-node access recency, so eviction order can be compared across tree and non-tree state. Const because the
    //! clock is cache/recency bookkeeping, mutated on logically-const walks just like the LRU list.
    uint64_t tick() const noexcept;

    //! Monotonic access stamp of the node owning this page, or 0 if the page is not indexed. Higher == more recent.
    uint64_t nodeRecency(PageId page) const;

    //! Increment the active reference count for the node owning this page. Returns false if the page is not indexed.
    bool addActiveRef(PageId page);
    //! Decrement the active reference count. Returns false if the page is not indexed.
    bool releaseActiveRef(PageId page);
    //! Increment the cache reference count (published record ownership).
    void addCacheRef(PageId page);
    //! Decrement the cache reference count.
    void releaseCacheRef(PageId page);
    //! Query reference counts for the node owning this page.
    int32_t activeRefCount(PageId page) const;
    int32_t cacheRefCount(PageId page) const;

    //! Attach an annotation to the node owning this page. Replaces any existing annotation with the same key.
    void setAnnotation(PageId page, NodeAnnotation annotation);
    //! Retrieve an annotation by key from the node owning this page. Returns nullptr if absent.
    std::any const* getAnnotation(PageId page, NodeAnnotationKey key) const;
    //! Remove an annotation by key from the node owning this page.
    void removeAnnotation(PageId page, NodeAnnotationKey key);

private:
    //! Resolve the node owning this page via the reverse map, or nullptr if the page is not indexed.
    TreeNode const* findNode(PageId page) const;

    void promoteToMru(BlockHash const& hash) const;
    void addToLru(BlockHash const& hash);
    void removeFromLru(BlockHash const& hash);

    std::unordered_map<BlockHash, TreeNode> mNodes;
    std::unordered_map<PageId, BlockHash> mReverse;
    mutable std::list<BlockHash> mLru; // front = LRU (evict first), back = MRU
    mutable std::unordered_map<BlockHash, std::list<BlockHash>::iterator> mLruIndex;
    //! Monotonic access clock. Advanced on every node access and on explicit tick(); never wraps in practice.
    mutable uint64_t mAccessSeq{};
};

} // namespace rt
} // namespace trt_edgellm
