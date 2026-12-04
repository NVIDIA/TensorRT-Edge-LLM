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

#include "tokenizer/tokenEncoder.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace trt_edgellm::tokenizer;

namespace
{

using Priorities = std::unordered_map<std::string, Rank>;

std::string pairKey(std::string const& left, std::string const& right)
{
    return left + '\0' + right;
}

std::vector<Rank> referenceEncode(
    std::string const& piece, TokenToRanks const& vocab, Priorities const* priorities, bool byteFallback)
{
    if (piece.empty())
    {
        return {};
    }
    auto const whole = vocab.find(piece);
    if (whole != vocab.end())
    {
        return {whole->second};
    }
    std::vector<std::string> spans;
    for (size_t offset = 0; offset < piece.size();)
    {
        auto const byte = static_cast<unsigned char>(piece[offset]);
        size_t const width = !priorities || byte < 0x80 ? 1 : (byte < 0xE0 ? 2 : (byte < 0xF0 ? 3 : 4));
        spans.push_back(piece.substr(offset, width));
        offset += width;
    }
    while (spans.size() > 1)
    {
        size_t selected = spans.size();
        Rank minimum = std::numeric_limits<Rank>::max();
        for (size_t i = 0; i + 1 < spans.size(); ++i)
        {
            auto const& ranks = priorities ? *priorities : vocab;
            auto const found = ranks.find(priorities ? pairKey(spans[i], spans[i + 1]) : spans[i] + spans[i + 1]);
            if (found != ranks.end() && found->second < minimum)
            {
                selected = i;
                minimum = found->second;
            }
        }
        if (selected == spans.size())
        {
            break;
        }
        spans[selected] += spans[selected + 1];
        spans.erase(spans.begin() + selected + 1);
    }
    std::vector<Rank> result;
    for (auto const& span : spans)
    {
        auto const token = vocab.find(span);
        if (token != vocab.end())
        {
            result.push_back(token->second);
        }
        else if (byteFallback)
        {
            for (unsigned char const byte : span)
            {
                char name[8];
                std::snprintf(name, sizeof(name), "<0x%02X>", byte);
                result.push_back(vocab.at(name));
            }
        }
        else
        {
            throw std::runtime_error("Invalid reference fixture: final token absent");
        }
    }
    return result;
}

void expectExact(std::string const& piece, TokenToRanks const& vocab, Priorities const* priorities, bool byteFallback,
    std::vector<Rank> const& expected)
{
    TokenEncoder encoder;
    ASSERT_TRUE(encoder.initialize(vocab));
    if (priorities)
    {
        encoder.setMergePriorities(*priorities);
    }
    encoder.setByteFallback(byteFallback);
    std::vector<Rank> actual{123456};
    auto withPrefix = expected;
    withPrefix.insert(withPrefix.begin(), 123456);
    ASSERT_TRUE(encoder.encode(piece, actual));
    EXPECT_EQ(actual, withPrefix);
}

} // namespace

TEST(TokenEncoderBpeTest, KeepsLeftmostEqualPriorityOnLongPieces)
{
    // Given identical vocabulary, priorities and a long piece with tied merges, when encoding, then exact old IDs
    // are preserved, including the leftmost tie-break.
    TokenToRanks const vocab{{"a", 1}, {"aa", 2}, {"|", 3}};
    Priorities const priorities{{pairKey("a", "a"), 0}};
    std::string text;
    std::vector<Rank> expected;
    for (int i = 0; i < 1025; ++i)
    {
        text += "aaa|";
        expected.insert(expected.end(), {2, 1, 3});
    }
    expectExact(text, vocab, nullptr, false, expected);
    expectExact(text, vocab, &priorities, false, expected);
}

TEST(TokenEncoderBpeTest, PreservesMergeOrderForSmallAndLongPieces)
{
    // Given identical vocabulary, merge priorities and text, when encoding small or long pieces, then token IDs
    // exactly match the old leftmost-minimum merge sequence.
    std::mt19937 random(1227);
    TokenToRanks vocab;
    Priorities priorities;
    std::vector<std::string> words{""};
    Rank id = 0;
    for (int length = 1; length <= 4; ++length)
    {
        std::vector<std::string> next;
        for (auto const& prefix : words)
        {
            for (char const letter : std::string("abcd"))
            {
                auto const word = prefix + letter;
                vocab.emplace(word, id++);
                for (size_t split = 1; split < word.size(); ++split)
                {
                    priorities.emplace(pairKey(word.substr(0, split), word.substr(split)), random() % 7);
                }
                next.push_back(word);
            }
        }
        words = std::move(next);
    }
    for (size_t const length : {0, 1, 5, 6, 7, 8, 16, 31, 64, 127, 1023, 1024, 1025, 4097})
    {
        std::string text(length, 'a');
        for (auto& letter : text)
        {
            letter = "abcd"[random() % 4];
        }
        SCOPED_TRACE(length);
        for (auto const* mode : std::array<Priorities const*, 2>{nullptr, &priorities})
        {
            expectExact(text, vocab, mode, false, referenceEncode(text, vocab, mode, false));
        }
    }
}

TEST(TokenEncoderBpeTest, PreservesUtf8AndByteFallbackOnLongPieces)
{
    // Given identical vocabulary, priorities and long UTF-8 text with byte fallback, when encoding, then exact old
    // token IDs are preserved in both byte-level and explicit-priority modes.
    TokenToRanks vocab{{"a", 1}, {"|", 2}, {"a|", 3}, {"é", 4}, {"é☃", 5}, {"🙂a", 6}};
    for (unsigned int byte = 0; byte < 256; ++byte)
    {
        char name[8];
        std::snprintf(name, sizeof(name), "<0x%02X>", byte);
        vocab.emplace(name, 1000 + byte);
    }
    Priorities const priorities{{pairKey("é", "☃"), 0}, {pairKey("🙂", "a"), 1}, {pairKey("a", "|"), 2}};
    std::string text;
    for (int i = 0; i < 401; ++i)
    {
        text += "é☃🙂a|Ω";
    }
    for (auto const* mode : std::array<Priorities const*, 2>{nullptr, &priorities})
    {
        expectExact(text, vocab, mode, true, referenceEncode(text, vocab, mode, true));
    }
}

TEST(TokenEncoderBpeTest, PreservesEmbeddedNullMergeKeysOnLongPieces)
{
    // Given identical vocabulary, priorities and long text containing NUL bytes, when encoding, then exact old IDs
    // are preserved with the existing merge-key encoding.
    TokenToRanks const vocab{{"a", 1}, {"b", 2}, {"|", 3}, {std::string(1, '\0'), 4}, {std::string("a\0", 2), 5},
        {std::string("\0b", 2), 6}, {std::string("a\0b", 3), 7}};
    Priorities const priorities{{pairKey("a", std::string(1, '\0')), 1}, {pairKey(std::string("a\0", 2), "b"), 0}};
    std::string text;
    for (int i = 0; i < 513; ++i)
    {
        text += std::string("a\0b|", 4);
    }
    for (auto const* mode : std::array<Priorities const*, 2>{nullptr, &priorities})
    {
        expectExact(text, vocab, mode, false, referenceEncode(text, vocab, mode, false));
    }
}

TEST(TokenEncoderBpeTest, PreservesWholePieceVocabularyHit)
{
    // Given identical vocabulary, priorities and a long piece already in vocabulary, when encoding, then the exact
    // old whole-piece token ID is preserved regardless of available lower-priority merges.
    std::string const text(2048, 'a');
    TokenToRanks const vocab{{"a", 1}, {"aa", 2}, {text, 3}};
    Priorities const priorities{{pairKey("a", "a"), 0}};
    expectExact(text, vocab, nullptr, false, {3});
    expectExact(text, vocab, &priorities, false, {3});
}
