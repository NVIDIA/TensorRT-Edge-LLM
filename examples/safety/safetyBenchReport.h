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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace trt_edgellm::safety_bench
{

//! Population stddev, upper median and sorted[min(floor(N*p), N-1)] percentiles, as in llm_bench reports.
struct SampleStatistics
{
    std::size_t count{0};
    double min{0.0};
    double max{0.0};
    double mean{0.0};
    double stddev{0.0};
    double median{0.0};
    double p95{0.0};
    double p99{0.0};
};

inline SampleStatistics computeStatistics(std::vector<double> values)
{
    SampleStatistics stats;
    stats.count = values.size();
    if (values.empty())
    {
        return stats;
    }
    std::sort(values.begin(), values.end());
    double sum{0.0};
    for (double const value : values)
    {
        sum += value;
    }
    auto const count = static_cast<double>(values.size());
    stats.mean = sum / count;
    double squares{0.0};
    for (double const value : values)
    {
        squares += (value - stats.mean) * (value - stats.mean);
    }
    stats.stddev = std::sqrt(squares / count);
    stats.min = values.front();
    stats.max = values.back();
    auto const rank = [&values](double fraction) {
        auto const index = static_cast<std::size_t>(std::floor(static_cast<double>(values.size()) * fraction));
        return values[std::min(index, values.size() - 1)];
    };
    stats.median = values[values.size() / 2];
    stats.p95 = rank(0.95);
    stats.p99 = rank(0.99);
    return stats;
}

//! Streaming SHA-256 (FIPS 180-4) used to identify engines and inputs in reports.
class Sha256
{
public:
    void update(void const* data, std::size_t size) noexcept
    {
        auto const* bytes = static_cast<uint8_t const*>(data);
        totalBytes += size;
        for (std::size_t i = 0; i < size; ++i)
        {
            block[blockFill++] = bytes[i];
            if (blockFill == kBLOCK_BYTES)
            {
                compress();
                blockFill = 0;
            }
        }
    }

    std::string hexDigest()
    {
        uint64_t const bitCount = totalBytes * 8U;
        uint8_t const padding{0x80};
        update(&padding, 1);
        uint8_t const zero{0};
        while (blockFill != kBLOCK_BYTES - 8U)
        {
            update(&zero, 1);
        }
        for (int shift = 56; shift >= 0; shift -= 8)
        {
            uint8_t const byte = static_cast<uint8_t>(bitCount >> shift);
            update(&byte, 1);
        }
        constexpr char kHEX[] = "0123456789abcdef";
        std::string digest;
        for (uint32_t const word : state)
        {
            for (int shift = 28; shift >= 0; shift -= 4)
            {
                digest.push_back(kHEX[(word >> shift) & 0xFU]);
            }
        }
        return digest;
    }

private:
    static constexpr std::size_t kBLOCK_BYTES{64};

    static uint32_t rotr(uint32_t value, uint32_t count) noexcept
    {
        return (value >> count) | (value << (32U - count));
    }

    void compress() noexcept
    {
        static constexpr std::array<uint32_t, 64> kROUND{0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b,
            0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc,
            0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1,
            0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
            0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814,
            0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
        std::array<uint32_t, 64> schedule{};
        for (std::size_t i = 0; i < 16; ++i)
        {
            schedule[i] = (static_cast<uint32_t>(block[4 * i]) << 24) | (static_cast<uint32_t>(block[4 * i + 1]) << 16)
                | (static_cast<uint32_t>(block[4 * i + 2]) << 8) | static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (std::size_t i = 16; i < 64; ++i)
        {
            uint32_t const s0 = rotr(schedule[i - 15], 7) ^ rotr(schedule[i - 15], 18) ^ (schedule[i - 15] >> 3);
            uint32_t const s1 = rotr(schedule[i - 2], 17) ^ rotr(schedule[i - 2], 19) ^ (schedule[i - 2] >> 10);
            schedule[i] = schedule[i - 16] + s0 + schedule[i - 7] + s1;
        }
        auto working = state;
        for (std::size_t i = 0; i < 64; ++i)
        {
            uint32_t const s1 = rotr(working[4], 6) ^ rotr(working[4], 11) ^ rotr(working[4], 25);
            uint32_t const choice = (working[4] & working[5]) ^ (~working[4] & working[6]);
            uint32_t const temp1 = working[7] + s1 + choice + kROUND[i] + schedule[i];
            uint32_t const s0 = rotr(working[0], 2) ^ rotr(working[0], 13) ^ rotr(working[0], 22);
            uint32_t const majority = (working[0] & working[1]) ^ (working[0] & working[2]) ^ (working[1] & working[2]);
            uint32_t const temp2 = s0 + majority;
            working[7] = working[6];
            working[6] = working[5];
            working[5] = working[4];
            working[4] = working[3] + temp1;
            working[3] = working[2];
            working[2] = working[1];
            working[1] = working[0];
            working[0] = temp1 + temp2;
        }
        for (std::size_t i = 0; i < state.size(); ++i)
        {
            state[i] += working[i];
        }
    }

    std::array<uint32_t, 8> state{
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::array<uint8_t, kBLOCK_BYTES> block{};
    std::size_t blockFill{0};
    uint64_t totalBytes{0};
};

inline std::string sha256Bytes(std::string_view bytes)
{
    Sha256 hash;
    hash.update(bytes.data(), bytes.size());
    return hash.hexDigest();
}

inline std::string sha256File(std::filesystem::path const& path)
{
    std::ifstream input(path, std::ios::binary);
    if (!input)
    {
        throw std::runtime_error("Cannot open file for hashing: " + path.string());
    }
    Sha256 hash;
    std::vector<char> buffer(1U << 20U);
    while (input)
    {
        input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        hash.update(buffer.data(), static_cast<std::size_t>(input.gcount()));
    }
    if (input.bad())
    {
        throw std::runtime_error("Cannot read file for hashing: " + path.string());
    }
    return hash.hexDigest();
}

} // namespace trt_edgellm::safety_bench
