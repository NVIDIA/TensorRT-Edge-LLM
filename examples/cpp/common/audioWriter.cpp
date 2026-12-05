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

#include "audioWriter.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <tensorrt_edgellm/common/logger.h>

using namespace trt_edgellm;

// WAV file header structure
struct WavHeader
{
    // RIFF chunk descriptor
    char riffTag[4];   // "RIFF"
    uint32_t fileSize; // File size - 8
    char waveTag[4];   // "WAVE"

    // fmt sub-chunk
    char fmtTag[4];         // "fmt "
    uint32_t fmtSize;       // Size of fmt chunk (16 for PCM)
    uint16_t audioFormat;   // Audio format (1 = PCM)
    uint16_t numChannels;   // Number of channels
    uint32_t sampleRate;    // Sample rate
    uint32_t byteRate;      // = sampleRate * numChannels * bitsPerSample/8
    uint16_t blockAlign;    // = numChannels * bitsPerSample/8
    uint16_t bitsPerSample; // Bits per sample

    // data sub-chunk
    char dataTag[4];   // "data"
    uint32_t dataSize; // = numSamples * numChannels * bitsPerSample/8
};

// ═══════════════════════════════════════════════════════════════════════════
//        StreamingAudioWriter
// ═══════════════════════════════════════════════════════════════════════════

bool StreamingAudioWriter::open(std::string const& filepath)
{
    mSampleRate = kDefaultAudioSampleRate;
    mNumChannels = 1;
    mTotalSamples = 0;
    mFinalized = false;

    mFile.open(filepath, std::ios::binary);
    if (!mFile.is_open())
    {
        LOG_ERROR("StreamingAudioWriter: failed to open %s", filepath.c_str());
        return false;
    }

    WavHeader header{};
    std::memcpy(header.riffTag, "RIFF", 4);
    std::memcpy(header.waveTag, "WAVE", 4);
    std::memcpy(header.fmtTag, "fmt ", 4);
    std::memcpy(header.dataTag, "data", 4);
    header.audioFormat = 1;
    header.numChannels = 1;
    header.sampleRate = static_cast<uint32_t>(mSampleRate);
    header.bitsPerSample = 16;
    header.byteRate = header.sampleRate * header.numChannels * header.bitsPerSample / 8;
    header.blockAlign = header.numChannels * header.bitsPerSample / 8;
    header.fmtSize = 16;
    header.dataSize = 0;
    header.fileSize = 36;

    mFile.write(reinterpret_cast<char const*>(&header), sizeof(WavHeader));
    return mFile.good();
}

bool StreamingAudioWriter::appendPcm16(std::string const& pcm16)
{
    if (!mFile.is_open() || mFinalized)
    {
        LOG_ERROR("StreamingAudioWriter: file not open or already finalized");
        return false;
    }

    int64_t const numSamples = static_cast<int64_t>(pcm16.size() / sizeof(int16_t));
    if (numSamples == 0)
    {
        return true;
    }

    mFile.write(pcm16.data(), numSamples * static_cast<int64_t>(sizeof(int16_t)));
    mTotalSamples += numSamples;

    return mFile.good();
}

void StreamingAudioWriter::setFormat(int32_t sampleRate, int32_t numChannels)
{
    mSampleRate = sampleRate;
    mNumChannels = numChannels;
}

void StreamingAudioWriter::finalize()
{
    if (mFinalized || !mFile.is_open())
    {
        return;
    }
    mFinalized = true;

    // WAV RIFF format caps chunk sizes at uint32_t; clamp to avoid silent truncation past ~4 GB.
    uint32_t const dataSize = static_cast<uint32_t>(
        std::min(mTotalSamples * static_cast<int64_t>(sizeof(int16_t)), static_cast<int64_t>(UINT32_MAX - 36)));
    uint32_t const fileSize = 36 + dataSize;

    mFile.seekp(4, std::ios::beg);
    mFile.write(reinterpret_cast<char const*>(&fileSize), sizeof(uint32_t));

    // The format fields of the fmt chunk, which open() wrote for mono at kDefaultAudioSampleRate.
    auto const numChannels = static_cast<uint16_t>(mNumChannels);
    auto const sampleRate = static_cast<uint32_t>(mSampleRate);
    auto const blockAlign = static_cast<uint16_t>(numChannels * sizeof(int16_t));
    uint32_t const byteRate = sampleRate * blockAlign;
    mFile.seekp(22, std::ios::beg);
    mFile.write(reinterpret_cast<char const*>(&numChannels), sizeof(uint16_t));
    mFile.write(reinterpret_cast<char const*>(&sampleRate), sizeof(uint32_t));
    mFile.write(reinterpret_cast<char const*>(&byteRate), sizeof(uint32_t));
    mFile.write(reinterpret_cast<char const*>(&blockAlign), sizeof(uint16_t));

    mFile.seekp(40, std::ios::beg);
    mFile.write(reinterpret_cast<char const*>(&dataSize), sizeof(uint32_t));

    mFile.close();
}

StreamingAudioWriter::~StreamingAudioWriter()
{
    finalize();
}
