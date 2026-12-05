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

#include "tokenEncoder.h"
#include "common/inputLimits.h"
#include "tokenizerUtils.h"
#include <cassert>
#include <cstdio>
#include <limits>
#include <queue>
#include <stdexcept>

namespace trt_edgellm
{
namespace tokenizer
{

namespace
{

template <typename PairRank>
void mergePiece(std::string const& piece, std::vector<std::pair<int, Rank>>& parts, PairRank const& pairRank)
{
    struct Link
    {
        int previous;
        int next;
        uint32_t generation{0};
    };
    struct Candidate
    {
        Rank rank;
        int left;
        int right;
        uint32_t generation;
    };
    auto const lowerPriority = [](Candidate const& left, Candidate const& right) {
        // Original offsets retain live-span order, including after merges.
        return left.rank > right.rank || (left.rank == right.rank && left.left > right.left);
    };
    int const end = static_cast<int>(parts.size() - 1);
    auto const maxRank = std::numeric_limits<Rank>::max();
    std::vector<Link> links(parts.size());
    std::vector<Candidate> initial;
    initial.reserve(parts.size());
    for (int i = 0; i <= end; ++i)
    {
        links[i] = {i - 1, i == end ? -1 : i + 1, 0};
        if (parts[i].second != maxRank)
        {
            initial.push_back({parts[i].second, i, i + 1, 0});
        }
    }
    std::priority_queue<Candidate, std::vector<Candidate>, decltype(lowerPriority)> pending(
        lowerPriority, std::move(initial));
    auto const refresh = [&](int left) {
        auto& link = links[left];
        ++link.generation;
        int const right = link.next;
        if (right == end)
        {
            return;
        }
        int const following = links[right].next;
        auto const rank = pairRank(piece.substr(parts[left].first, parts[right].first - parts[left].first),
            piece.substr(parts[right].first, parts[following].first - parts[right].first));
        if (rank != maxRank)
        {
            pending.push({rank, left, right, link.generation});
        }
    };
    while (!pending.empty())
    {
        auto const candidate = pending.top();
        pending.pop();
        auto& left = links[candidate.left];
        // A neighboring merge can invalidate a rank without changing its endpoints.
        if (left.next != candidate.right || left.generation != candidate.generation)
        {
            continue;
        }
        left.next = links[candidate.right].next;
        links[left.next].previous = candidate.left;
        links[candidate.right].next = -1;
        refresh(candidate.left);
        if (left.previous >= 0)
        {
            refresh(left.previous);
        }
    }
    size_t output = 0;
    for (int i = 0; i >= 0; i = links[i].next)
    {
        parts[output++] = parts[i];
    }
    parts.resize(output);
}

} // namespace

// Size limits for token encoder processing
constexpr size_t LARGE_PIECE_WARNING_BYTES = 65536; // 64KB warning threshold

TokenEncoder::TokenEncoder(Type type) noexcept
    : mType(type)
    , mVocabSize(0)
{
}

bool TokenEncoder::initialize(TokenToRanks const& vocab, TokenToRanks const& specialTokens)
{
    if (vocab.empty())
    {
        return false;
    }

    mEncoder = vocab;
    mSpecialTokensEncoder = specialTokens;

    // Build reverse mappings using utility function
    mDecoder = reverseEncoder(mEncoder);
    mSpecialTokensDecoder = reverseEncoder(mSpecialTokensEncoder);

    // Calculate vocab size as total number of tokens
    mVocabSize = mEncoder.size() + mSpecialTokensEncoder.size();
    return true;
}

bool TokenEncoder::encode(std::string const& piece, std::vector<Rank>& output) const noexcept
{
    if (piece.empty())
    {
        return true;
    }

    if (piece.size() > limits::tokenizer::kMaxTokenPieceSizeBytes)
    {
        LOG_ERROR("Input text piece too large: %zu bytes", piece.size());
        return false;
    }

    if (piece.size() > LARGE_PIECE_WARNING_BYTES) // 64KB warning per piece
    {
        LOG_WARNING("Very large piece encountered: %zu bytes", piece.size());
    }

    try
    {
        switch (mType)
        {
        case BPE: bytePairEncode(piece, output); break;
        default: LOG_ERROR("Unknown or unsupported encoder type: %s", getTypeString(mType).c_str()); return false;
        }
        return true;
    }
    catch (std::exception const& e)
    {
        LOG_ERROR("TokenEncoder::encode failed on piece: %s", piece.c_str());
        return false;
    }
}

bool TokenEncoder::decode(std::vector<Rank> const& tokens, std::string& output, bool skipSpecialTokens) const noexcept
{
    try
    {
        output.clear();
        output.reserve(tokens.size() * 4); // Rough estimate

        for (Rank token : tokens)
        {
            if (skipSpecialTokens && isSkippableSpecial(token))
            {
                continue;
            }

            // An added token can also live in the base vocab (Nemotron), so its
            // definition has to win before the base-vocab lookup.
            auto addedIt = mSpecialTokensDecoder.find(token);
            if (addedIt != mSpecialTokensDecoder.end())
            {
                output += addedIt->second;
                continue;
            }

            auto vocabIt = mDecoder.find(token);
            if (vocabIt != mDecoder.end())
            {
                output += vocabIt->second;
                continue;
            }

            if (skipSpecialTokens)
            {
                continue;
            }

            LOG_ERROR("Unknown token %d during decode", token);
            return false;
        }
        return true;
    }
    catch (std::exception const& e)
    {
        LOG_ERROR("TokenEncoder::decode failed: %s", e.what());
        return false;
    }
}

bool TokenEncoder::hasToken(std::string const& token) const noexcept
{
    return mEncoder.find(token) != mEncoder.end() || mSpecialTokensEncoder.find(token) != mSpecialTokensEncoder.end();
}

Rank TokenEncoder::getTokenRank(std::string const& token) const noexcept
{
    auto it = mEncoder.find(token);
    if (it != mEncoder.end())
    {
        return it->second;
    }

    auto specialIt = mSpecialTokensEncoder.find(token);
    if (specialIt != mSpecialTokensEncoder.end())
    {
        return specialIt->second;
    }

    return -1; // Token not found
}

std::string TokenEncoder::getRankToken(Rank rank) const
{
    auto it = mDecoder.find(rank);
    if (it != mDecoder.end())
    {
        return it->second;
    }

    auto specialIt = mSpecialTokensDecoder.find(rank);
    if (specialIt != mSpecialTokensDecoder.end())
    {
        return specialIt->second;
    }

    return ""; // Rank not found
}

void TokenEncoder::bytePairEncode(std::string const& piece, std::vector<Rank>& output) const
{
    if (piece.empty())
    {
        return;
    }

    // Check if the piece is already in vocabulary
    auto it = mEncoder.find(piece);
    if (it != mEncoder.end())
    {
        output.emplace_back(it->second);
        return;
    }

    // Initialize parts vector with (start_position, rank) pairs
    // "rank" here is used as merge priority — either vocab rank (tiktoken-style)
    // or explicit merge priority from the merges list (SentencePiece-style).
    std::vector<std::pair<int, Rank>> parts;
    parts.reserve(piece.size() + 1);

    auto const MAX_RANK = std::numeric_limits<Rank>::max();
    bool hasMerge = false;

    // Helper: get the merge priority for a pair of adjacent substrings.
    // When mUseMergePriorities is true, look up using null-byte separated key (left + '\0' + right)
    // to avoid ambiguity when different (left, right) splits produce the same concatenation.
    // Otherwise fall back to vocabulary rank lookup on the concatenated string (tiktoken-style).
    auto getPairPriority = [&](std::string const& left, std::string const& right) -> Rank {
        if (mUseMergePriorities)
        {
            std::string key = left;
            key += '\0';
            key += right;
            auto mergeIt = mMergePriorities.find(key);
            return (mergeIt != mMergePriorities.end()) ? mergeIt->second : MAX_RANK;
        }
        else
        {
            std::string merged = left + right;
            auto vocabIt = mEncoder.find(merged);
            return (vocabIt != mEncoder.end()) ? vocabIt->second : MAX_RANK;
        }
    };

    // Build character boundary positions.
    // For tiktoken-style (byte-level BPE), each byte is a unit.
    // For SentencePiece-style (merge priorities), each UTF-8 character is a unit.
    std::vector<int> charPositions;
    if (mUseMergePriorities)
    {
        // Split at UTF-8 character boundaries
        for (size_t pos = 0; pos < piece.size();)
        {
            charPositions.push_back(static_cast<int>(pos));
            unsigned char c = static_cast<unsigned char>(piece[pos]);
            if (c < 0x80)
                pos += 1;
            else if ((c & 0xE0) == 0xC0)
                pos += 2;
            else if ((c & 0xF0) == 0xE0)
                pos += 3;
            else
                pos += 4;
        }
        charPositions.push_back(static_cast<int>(piece.size()));
    }
    else
    {
        // Byte-level: each byte is a unit
        for (size_t i = 0; i <= piece.size(); ++i)
        {
            charPositions.push_back(static_cast<int>(i));
        }
    }

    // Initialize with bigram priorities (pairs of adjacent characters/bytes)
    size_t numChars = charPositions.size() - 1; // number of initial units
    if (numChars <= 1)
    {
        // Single character or empty piece: no merges possible, push raw token lookup.
        auto it = mEncoder.find(piece);
        if (it != mEncoder.end())
        {
            output.push_back(it->second);
        }
        return;
    }
    for (size_t i = 0; i < numChars - 1; ++i)
    {
        std::string left(piece.begin() + charPositions[i], piece.begin() + charPositions[i + 1]);
        std::string right(piece.begin() + charPositions[i + 1], piece.begin() + charPositions[i + 2]);
        Rank rank = getPairPriority(left, right);

        hasMerge |= rank != MAX_RANK;
        parts.emplace_back(charPositions[i], rank);
    }

    // Add sentinel values
    parts.emplace_back(charPositions[numChars - 1], MAX_RANK);
    parts.emplace_back(charPositions[numChars], MAX_RANK);

    if (hasMerge)
    {
        mergePiece(piece, parts, getPairPriority);
    }

    // Collect final tokens
    for (size_t i = 0; i < parts.size() - 1; ++i)
    {
        std::string token(piece.begin() + parts[i].first, piece.begin() + parts[i + 1].first);
        auto tokenIt = mEncoder.find(token);
        if (tokenIt != mEncoder.end())
        {
            output.emplace_back(tokenIt->second);
        }
        else if (mByteFallback)
        {
            // Encode each byte as <0xNN> token
            for (unsigned char byte : token)
            {
                char buf[8];
                snprintf(buf, sizeof(buf), "<0x%02X>", byte);
                auto byteIt = mEncoder.find(buf);
                if (byteIt != mEncoder.end())
                {
                    output.emplace_back(byteIt->second);
                }
                else
                {
                    LOG_ERROR("Byte fallback token not found: '%s'", buf);
                    return;
                }
            }
        }
        else
        {
            LOG_ERROR("Token not found in encoder during bytePairEncode: '%s'", token.c_str());
            return;
        }
    }
}

std::string TokenEncoder::getTypeString(Type type) const
{
    switch (type)
    {
    case BPE: return "BPE";
    default: return "UNKNOWN";
    }
}

} // namespace tokenizer
} // namespace trt_edgellm
