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

#include "common/cudaUtils.h"
#include "kernels/speculative/cpSpecKernels.h"
#include "kernels/speculative/dsparkKernels.h"
#include "kernels/talkerMLPKernels/talkerMLPKernels.h"
#include "testUtils.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace trt_edgellm;
using namespace trt_edgellm::kernel;

namespace
{

constexpr int32_t kCodebookSize = 2048;
constexpr int32_t kCpTopK = 50;
constexpr float kCpTopP = 0.8F;
constexpr float kCpTemperature = 0.9F;

std::vector<float> randomLogits(int32_t rows, int32_t vocabSize, uint32_t seed, float scale = 4.0F)
{
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, scale);
    std::vector<float> out(static_cast<size_t>(rows) * vocabSize);
    for (auto& value : out)
    {
        value = dist(rng);
    }
    return out;
}

//! Both kernels are run on the same logits; the CP path must reproduce the
//! DSpark reference distribution it specialises.
void expectSameDistribution(std::vector<float> const& logitsHost, int32_t rows, int32_t vocabSize, float temperature,
    int32_t topK, float topP, float atol)
{
    cudaStream_t stream = nullptr;
    auto logits = rt::Tensor({rows, vocabSize}, rt::DeviceType::kGPU, DataType::kFLOAT);
    auto reference = rt::Tensor({rows, vocabSize}, rt::DeviceType::kGPU, DataType::kFLOAT);
    auto actual = rt::Tensor({rows, vocabSize}, rt::DeviceType::kGPU, DataType::kFLOAT);
    copyHostToDevice<float>(logits, logitsHost);

    dsparkLogitsToProbabilities(logits, reference, rows, vocabSize, temperature, topK, topP, stream);
    cpSpecTopKTopPProbs(logits, actual, rows, vocabSize, temperature, topK, topP, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto const refHost = copyDeviceToHost<float>(reference);
    auto const actHost = copyDeviceToHost<float>(actual);
    ASSERT_EQ(refHost.size(), actHost.size());

    for (int32_t row = 0; row < rows; ++row)
    {
        double totalVariation = 0.0;
        double refSum = 0.0;
        double actSum = 0.0;
        for (int32_t v = 0; v < vocabSize; ++v)
        {
            size_t const idx = static_cast<size_t>(row) * vocabSize + v;
            EXPECT_NEAR(actHost[idx], refHost[idx], atol) << "row=" << row << " token=" << v;
            totalVariation += std::abs(static_cast<double>(actHost[idx]) - refHost[idx]);
            refSum += refHost[idx];
            actSum += actHost[idx];
        }
        EXPECT_NEAR(refSum, 1.0, 1e-4) << "row=" << row;
        EXPECT_NEAR(actSum, 1.0, 1e-4) << "row=" << row;
        EXPECT_LT(0.5 * totalVariation, 1e-4) << "row=" << row;
    }
}

} // namespace

TEST(CpSpecKernels, TopKTopPMatchesDSparkOnCodebookSizedRows)
{
    constexpr int32_t rows = 8;
    expectSameDistribution(randomLogits(rows, kCodebookSize, 1234U), rows, kCodebookSize, kCpTemperature, kCpTopK,
        kCpTopP, /*atol=*/1e-5F);
}

TEST(CpSpecKernels, TopKTopPMatchesDSparkWithoutTopP)
{
    constexpr int32_t rows = 4;
    expectSameDistribution(randomLogits(rows, kCodebookSize, 99U), rows, kCodebookSize, kCpTemperature, kCpTopK,
        /*topP=*/1.0F, /*atol=*/1e-5F);
}

TEST(CpSpecKernels, TopKTopPMatchesDSparkOnPeakedRows)
{
    // Peaked rows are the CP's normal regime and drive the nucleus down to a
    // handful of tokens, which exercises the top-p truncation boundary.
    constexpr int32_t rows = 4;
    expectSameDistribution(randomLogits(rows, kCodebookSize, 7U, /*scale=*/12.0F), rows, kCodebookSize, kCpTemperature,
        kCpTopK, kCpTopP, /*atol=*/1e-5F);
}

TEST(CpSpecKernels, TopKTopPHalfLogitsMatchTheFloatPath)
{
    // The runtime feeds the lm_head GEMV output straight in as FP16; rounding the
    // reference input to half first isolates the dtype path from precision loss.
    cudaStream_t stream = nullptr;
    constexpr int32_t rows = 4;
    auto const raw = randomLogits(rows, kCodebookSize, 31337U);
    std::vector<float> rounded(raw.size());
    std::vector<__half> halves(raw.size());
    for (size_t i = 0; i < raw.size(); ++i)
    {
        halves[i] = __float2half(raw[i]);
        rounded[i] = __half2float(halves[i]);
    }

    auto floatLogits = rt::Tensor({rows, kCodebookSize}, rt::DeviceType::kGPU, DataType::kFLOAT);
    auto halfLogits = rt::Tensor({rows, kCodebookSize}, rt::DeviceType::kGPU, DataType::kHALF);
    auto reference = rt::Tensor({rows, kCodebookSize}, rt::DeviceType::kGPU, DataType::kFLOAT);
    auto actual = rt::Tensor({rows, kCodebookSize}, rt::DeviceType::kGPU, DataType::kFLOAT);
    copyHostToDevice<float>(floatLogits, rounded);
    copyHostToDevice<__half>(halfLogits, halves);

    dsparkLogitsToProbabilities(floatLogits, reference, rows, kCodebookSize, kCpTemperature, kCpTopK, kCpTopP, stream);
    cpSpecTopKTopPProbs(halfLogits, actual, rows, kCodebookSize, kCpTemperature, kCpTopK, kCpTopP, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto const refHost = copyDeviceToHost<float>(reference);
    auto const actHost = copyDeviceToHost<float>(actual);
    for (int32_t row = 0; row < rows; ++row)
    {
        double totalVariation = 0.0;
        for (int32_t v = 0; v < kCodebookSize; ++v)
        {
            size_t const idx = static_cast<size_t>(row) * kCodebookSize + v;
            totalVariation += std::abs(static_cast<double>(actHost[idx]) - refHost[idx]);
        }
        EXPECT_LT(0.5 * totalVariation, 1e-4) << "row=" << row;
    }
}

TEST(CpSpecKernels, TopKTopPGreedyTemperatureCollapsesToArgmax)
{
    cudaStream_t stream = nullptr;
    constexpr int32_t rows = 1;
    constexpr int32_t vocabSize = 8;

    auto logits = rt::Tensor({rows, vocabSize}, rt::DeviceType::kGPU, DataType::kFLOAT);
    auto probabilities = rt::Tensor({rows, vocabSize}, rt::DeviceType::kGPU, DataType::kFLOAT);
    copyHostToDevice<float>(logits, {1.0F, 5.0F, 2.0F, 0.0F, 4.0F, 3.0F, -1.0F, 2.5F});

    cpSpecTopKTopPProbs(logits, probabilities, rows, vocabSize, /*temperature=*/0.0F, kCpTopK, kCpTopP, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto const host = copyDeviceToHost<float>(probabilities);
    EXPECT_NEAR(host[1], 1.0F, 1e-6F);
    for (int32_t v = 0; v < vocabSize; ++v)
    {
        if (v != 1)
        {
            EXPECT_NEAR(host[v], 0.0F, 1e-6F) << "token=" << v;
        }
    }
}

TEST(CpSpecKernels, SampleRowsDrawsFromTheGivenDistribution)
{
    cudaStream_t stream = nullptr;
    constexpr int32_t rows = 4096;
    constexpr int32_t vocabSize = 4;

    auto probabilities = rt::Tensor({rows, vocabSize}, rt::DeviceType::kGPU, DataType::kFLOAT);
    auto uniforms = rt::Tensor({rows}, rt::DeviceType::kGPU, DataType::kFLOAT);
    auto tokenIds = rt::Tensor({rows}, rt::DeviceType::kGPU, DataType::kINT32);

    std::vector<float> const target{0.5F, 0.25F, 0.125F, 0.125F};
    std::vector<float> probsHost(static_cast<size_t>(rows) * vocabSize);
    for (int32_t r = 0; r < rows; ++r)
    {
        std::copy(target.begin(), target.end(), probsHost.begin() + static_cast<size_t>(r) * vocabSize);
    }
    copyHostToDevice<float>(probabilities, probsHost);
    dsparkFillUniforms(uniforms, rows, /*philoxSeed=*/0xC0FFEEULL, /*philoxOffset=*/0ULL, stream);
    cpSpecSampleRows(probabilities, uniforms.dataPointer<float>(), tokenIds, rows, vocabSize, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto const drawn = copyDeviceToHost<int32_t>(tokenIds);
    std::vector<int32_t> counts(vocabSize, 0);
    for (auto id : drawn)
    {
        ASSERT_GE(id, 0);
        ASSERT_LT(id, vocabSize);
        ++counts[id];
    }
    for (int32_t v = 0; v < vocabSize; ++v)
    {
        EXPECT_NEAR(static_cast<float>(counts[v]) / rows, target[v], 0.03F) << "token=" << v;
    }
}

// Given draft probability rows for three batches of two drafts each, and the tokens one packed draw picks
// When the same rows and uniforms are drawn again two per group into rows of stride five, from column one onward
// Then every token lands at its batch's row and draft column with the packed draw's value, and the columns no draft
//      owns keep what they held
TEST(CpSpecKernels, SampleRowsWritesEachGroupIntoItsOwnRow)
{
    cudaStream_t stream = nullptr;
    constexpr int32_t groups = 3;
    constexpr int32_t rowsPerGroup = 2;
    constexpr int32_t rows = groups * rowsPerGroup;
    constexpr int32_t groupStride = 5;
    constexpr int32_t sentinel = -7;

    auto probabilities = rt::Tensor({rows, kCodebookSize}, rt::DeviceType::kGPU, DataType::kFLOAT);
    auto uniforms = rt::Tensor({rows}, rt::DeviceType::kGPU, DataType::kFLOAT);
    auto packed = rt::Tensor({rows}, rt::DeviceType::kGPU, DataType::kINT32);
    auto wide = rt::Tensor({groups, groupStride}, rt::DeviceType::kGPU, DataType::kINT32);
    auto logits = rt::Tensor({rows, kCodebookSize}, rt::DeviceType::kGPU, DataType::kFLOAT);
    copyHostToDevice<float>(logits, randomLogits(rows, kCodebookSize, 2026U));
    cpSpecTopKTopPProbs(logits, probabilities, rows, kCodebookSize, kCpTemperature, kCpTopK, kCpTopP, stream);
    dsparkFillUniforms(uniforms, rows, /*philoxSeed=*/0xD1CEULL, /*philoxOffset=*/0ULL, stream);
    copyHostToDevice<int32_t>(wide, std::vector<int32_t>(groups * groupStride, sentinel));

    cpSpecSampleRows(probabilities, uniforms.dataPointer<float>(), packed, rows, kCodebookSize, stream);
    rt::Tensor fromColumnOne(
        wide.dataPointer<int32_t>() + 1, rt::Coords{groups * groupStride - 1}, rt::DeviceType::kGPU, DataType::kINT32);
    cpSpecSampleRows(probabilities, uniforms.dataPointer<float>(), fromColumnOne, rows, kCodebookSize, stream,
        rowsPerGroup, groupStride);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto const packedHost = copyDeviceToHost<int32_t>(packed);
    auto const wideHost = copyDeviceToHost<int32_t>(wide);
    for (int32_t g = 0; g < groups; ++g)
    {
        for (int32_t column = 0; column < groupStride; ++column)
        {
            int32_t const draft = column - 1;
            int32_t const expected
                = draft >= 0 && draft < rowsPerGroup ? packedHost[g * rowsPerGroup + draft] : sentinel;
            EXPECT_EQ(wideHost[g * groupStride + column], expected) << "group=" << g << " column=" << column;
        }
    }
}

// Given one round whose draft rows equal its target rows, so the verifier accepts whatever token it reads, and its
//       draft tokens laid out in rows of stride five from column one onward, with junk in the columns between
// When the verifier reads the tokens at that stride, and again packed at the proposal length
// Then every batch commits exactly its drafted tokens in order, followed by the bonus code the packed layout commits
TEST(CpSpecKernels, ProbabilisticAcceptReadsDraftTokensAtTheirOwnStride)
{
    cudaStream_t stream = nullptr;
    constexpr int32_t batchSize = 8;
    constexpr int32_t proposalLen = 3;
    constexpr int32_t verifyLen = proposalLen + 1;
    constexpr int32_t uniformStride = 2 * proposalLen + 1;
    constexpr int32_t tokenStride = 5;
    constexpr int32_t vocabSize = 64;
    constexpr int32_t junk = vocabSize - 1;

    auto targetLogits = rt::Tensor({batchSize * verifyLen, vocabSize}, rt::DeviceType::kGPU, DataType::kFLOAT);
    copyHostToDevice<float>(targetLogits, randomLogits(batchSize * verifyLen, vocabSize, 77U));
    auto targetProbs = rt::Tensor({batchSize, verifyLen, vocabSize}, rt::DeviceType::kGPU, DataType::kFLOAT);
    cpSpecTopKTopPProbs(
        targetLogits, targetProbs, batchSize * verifyLen, vocabSize, kCpTemperature, kCpTopK, kCpTopP, stream);

    auto const targetHost = copyDeviceToHost<float>(targetProbs);
    std::vector<float> draftHost(static_cast<size_t>(batchSize) * proposalLen * vocabSize);
    std::vector<int32_t> packedHost(static_cast<size_t>(batchSize) * proposalLen);
    std::vector<int32_t> wideHost(static_cast<size_t>(batchSize) * tokenStride, junk);
    std::mt19937 rng(78U);
    std::uniform_int_distribution<int32_t> tokenDist(0, junk - 1);
    for (int32_t b = 0; b < batchSize; ++b)
    {
        for (int32_t t = 0; t < proposalLen; ++t)
        {
            std::copy_n(targetHost.begin() + (static_cast<size_t>(b) * verifyLen + t) * vocabSize, vocabSize,
                draftHost.begin() + (static_cast<size_t>(b) * proposalLen + t) * vocabSize);
            int32_t const token = tokenDist(rng);
            packedHost[static_cast<size_t>(b) * proposalLen + t] = token;
            wideHost[static_cast<size_t>(b) * tokenStride + 1 + t] = token;
        }
    }
    auto draftProbs = rt::Tensor({batchSize, proposalLen, vocabSize}, rt::DeviceType::kGPU, DataType::kFLOAT);
    copyHostToDevice<float>(draftProbs, draftHost);
    auto packedIds = rt::Tensor({batchSize, proposalLen}, rt::DeviceType::kGPU, DataType::kINT32);
    auto wideIds = rt::Tensor({batchSize, tokenStride}, rt::DeviceType::kGPU, DataType::kINT32);
    auto proposalLengths = rt::Tensor({batchSize}, rt::DeviceType::kGPU, DataType::kINT32);
    auto acceptUniforms = rt::Tensor({batchSize, uniformStride}, rt::DeviceType::kGPU, DataType::kFLOAT);
    copyHostToDevice<int32_t>(packedIds, packedHost);
    copyHostToDevice<int32_t>(wideIds, wideHost);
    copyHostToDevice<int32_t>(proposalLengths, std::vector<int32_t>(batchSize, proposalLen));
    dsparkFillUniforms(acceptUniforms, batchSize * uniformStride, /*philoxSeed=*/0x51ED270BULL, 5ULL, stream);

    auto packedAccepted = rt::Tensor({batchSize, verifyLen}, rt::DeviceType::kGPU, DataType::kINT32);
    auto packedLength = rt::Tensor({batchSize}, rt::DeviceType::kGPU, DataType::kINT32);
    auto wideAccepted = rt::Tensor({batchSize, verifyLen}, rt::DeviceType::kGPU, DataType::kINT32);
    auto wideLength = rt::Tensor({batchSize}, rt::DeviceType::kGPU, DataType::kINT32);
    cpSpecProbabilisticAccept(targetProbs, draftProbs, packedIds, proposalLengths, acceptUniforms.dataPointer<float>(),
        packedAccepted, packedLength, batchSize, proposalLen, proposalLen, proposalLen, vocabSize, stream);
    rt::Tensor fromColumnOne(wideIds.dataPointer<int32_t>() + 1, rt::Coords{batchSize * tokenStride - 1},
        rt::DeviceType::kGPU, DataType::kINT32);
    cpSpecProbabilisticAccept(targetProbs, draftProbs, fromColumnOne, proposalLengths,
        acceptUniforms.dataPointer<float>(), wideAccepted, wideLength, batchSize, proposalLen, tokenStride, proposalLen,
        vocabSize, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto const packedLengthHost = copyDeviceToHost<int32_t>(packedLength);
    auto const wideLengthHost = copyDeviceToHost<int32_t>(wideLength);
    auto const packedAcceptedHost = copyDeviceToHost<int32_t>(packedAccepted);
    auto const wideAcceptedHost = copyDeviceToHost<int32_t>(wideAccepted);
    for (int32_t b = 0; b < batchSize; ++b)
    {
        EXPECT_EQ(packedLengthHost[b], verifyLen) << "batch=" << b;
        EXPECT_EQ(wideLengthHost[b], verifyLen) << "batch=" << b;
        for (int32_t t = 0; t < proposalLen; ++t)
        {
            EXPECT_EQ(wideAcceptedHost[b * verifyLen + t], packedHost[static_cast<size_t>(b) * proposalLen + t])
                << "batch=" << b << " pos=" << t;
        }
        EXPECT_EQ(wideAcceptedHost[b * verifyLen + proposalLen], packedAcceptedHost[b * verifyLen + proposalLen])
            << "batch=" << b;
    }
}

TEST(CpSpecKernels, ProbabilisticAcceptMatchesDSparkVerdicts)
{
    cudaStream_t stream = nullptr;
    constexpr int32_t batchSize = 16;
    constexpr int32_t vocabSize = 64;
    constexpr int32_t proposalLen = 3;
    constexpr int32_t verifyLen = proposalLen + 1;
    constexpr int32_t uniformStride = 2 * proposalLen + 1;

    auto targetProbs = rt::Tensor({batchSize, verifyLen, vocabSize}, rt::DeviceType::kGPU, DataType::kFLOAT);
    auto draftProbs = rt::Tensor({batchSize, proposalLen, vocabSize}, rt::DeviceType::kGPU, DataType::kFLOAT);
    auto draftIds = rt::Tensor({batchSize, proposalLen}, rt::DeviceType::kGPU, DataType::kINT32);
    auto proposalLengths = rt::Tensor({batchSize}, rt::DeviceType::kGPU, DataType::kINT32);
    auto acceptUniforms = rt::Tensor({batchSize, uniformStride}, rt::DeviceType::kGPU, DataType::kFLOAT);
    auto refIds = rt::Tensor({batchSize, verifyLen}, rt::DeviceType::kGPU, DataType::kINT32);
    auto refLen = rt::Tensor({batchSize}, rt::DeviceType::kGPU, DataType::kINT32);
    auto actIds = rt::Tensor({batchSize, verifyLen}, rt::DeviceType::kGPU, DataType::kINT32);
    auto actLen = rt::Tensor({batchSize}, rt::DeviceType::kGPU, DataType::kINT32);

    std::mt19937 rng(4242U);
    std::uniform_real_distribution<float> dist(0.05F, 1.0F);
    auto makeRows = [&](int32_t rows) {
        std::vector<float> out(static_cast<size_t>(rows) * vocabSize);
        for (int32_t r = 0; r < rows; ++r)
        {
            float sum = 0.0F;
            for (int32_t v = 0; v < vocabSize; ++v)
            {
                float const p = dist(rng);
                out[static_cast<size_t>(r) * vocabSize + v] = p;
                sum += p;
            }
            for (int32_t v = 0; v < vocabSize; ++v)
            {
                out[static_cast<size_t>(r) * vocabSize + v] /= sum;
            }
        }
        return out;
    };
    copyHostToDevice<float>(targetProbs, makeRows(batchSize * verifyLen));
    copyHostToDevice<float>(draftProbs, makeRows(batchSize * proposalLen));

    std::vector<int32_t> ids(static_cast<size_t>(batchSize) * proposalLen);
    std::uniform_int_distribution<int32_t> tokenDist(0, vocabSize - 1);
    for (auto& id : ids)
    {
        id = tokenDist(rng);
    }
    copyHostToDevice<int32_t>(draftIds, ids);
    copyHostToDevice<int32_t>(proposalLengths, std::vector<int32_t>(batchSize, proposalLen));
    dsparkFillUniforms(acceptUniforms, batchSize * uniformStride, /*philoxSeed=*/0x51ED270BULL, 0ULL, stream);

    dsparkProbabilisticAccept(targetProbs, draftProbs, draftIds, proposalLengths, acceptUniforms, refIds, refLen,
        batchSize, proposalLen, proposalLen, vocabSize, stream);
    cpSpecProbabilisticAccept(targetProbs, draftProbs, draftIds, proposalLengths, acceptUniforms.dataPointer<float>(),
        actIds, actLen, batchSize, proposalLen, proposalLen, proposalLen, vocabSize, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto const refLenHost = copyDeviceToHost<int32_t>(refLen);
    auto const actLenHost = copyDeviceToHost<int32_t>(actLen);
    auto const refIdsHost = copyDeviceToHost<int32_t>(refIds);
    auto const actIdsHost = copyDeviceToHost<int32_t>(actIds);
    for (int32_t b = 0; b < batchSize; ++b)
    {
        EXPECT_EQ(actLenHost[b], refLenHost[b]) << "batch=" << b;
        for (int32_t i = 0; i < refLenHost[b]; ++i)
        {
            EXPECT_EQ(actIdsHost[b * verifyLen + i], refIdsHost[b * verifyLen + i]) << "batch=" << b << " pos=" << i;
        }
    }
}

TEST(CpSpecKernels, GroupedHeadLinearMatchesAnFp32Reference)
{
    // Each verify position is scored by a different lm_head, which the engine's single
    // lm_head_idx gather cannot express, so the runtime applies the heads itself. Check
    // the fused per-row GEMV against an FP32 host reference.
    cudaStream_t stream = nullptr;
    constexpr int32_t numHeads = 4;
    constexpr int32_t hiddenDim = 1024;
    constexpr int32_t outputDim = 512;
    constexpr int32_t rows = 3;
    std::vector<int32_t> const hiddenSel{0, 1, 2};
    std::vector<int32_t> const headSel{1, 3, 2};

    std::mt19937 rng(20260818U);
    std::normal_distribution<float> dist(0.0F, 0.05F);
    auto fill = [&](size_t n) {
        std::vector<__half> v(n);
        for (auto& x : v)
        {
            x = __float2half(dist(rng));
        }
        return v;
    };
    auto const hiddensHost = fill(static_cast<size_t>(rows) * hiddenDim);
    auto const headsHost = fill(static_cast<size_t>(numHeads) * outputDim * hiddenDim);

    auto hiddens = rt::Tensor({rows, hiddenDim}, rt::DeviceType::kGPU, DataType::kHALF);
    auto heads = rt::Tensor({numHeads, outputDim, hiddenDim}, rt::DeviceType::kGPU, DataType::kHALF);
    auto rowHidden = rt::Tensor({rows}, rt::DeviceType::kGPU, DataType::kINT32);
    auto rowHead = rt::Tensor({rows}, rt::DeviceType::kGPU, DataType::kINT32);
    auto fused = rt::Tensor({rows, outputDim}, rt::DeviceType::kGPU, DataType::kHALF);
    copyHostToDevice<__half>(hiddens, hiddensHost);
    copyHostToDevice<__half>(heads, headsHost);
    copyHostToDevice<int32_t>(rowHidden, hiddenSel);
    copyHostToDevice<int32_t>(rowHead, headSel);

    invokeGroupedHeadLinear(static_cast<__half const*>(hiddens.rawPointer()), heads, rowHidden.dataPointer<int32_t>(),
        rowHead.dataPointer<int32_t>(), rows, hiddenDim, outputDim, fused, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto const fusedHost = copyDeviceToHost<__half>(fused);

    for (int32_t r = 0; r < rows; ++r)
    {
        int32_t refArgmax = 0;
        int32_t gpuArgmax = 0;
        float refBest = -1e30F;
        float gpuBest = -1e30F;
        for (int32_t o = 0; o < outputDim; ++o)
        {
            double acc = 0.0;
            for (int32_t d = 0; d < hiddenDim; ++d)
            {
                acc += static_cast<double>(__half2float(hiddensHost[hiddenSel[r] * hiddenDim + d]))
                    * __half2float(headsHost[(static_cast<size_t>(headSel[r]) * outputDim + o) * hiddenDim + d]);
            }
            float const gpu = __half2float(fusedHost[static_cast<size_t>(r) * outputDim + o]);
            EXPECT_NEAR(gpu, static_cast<float>(acc), 5e-3F) << "row=" << r << " out=" << o;
            if (acc > refBest)
            {
                refBest = static_cast<float>(acc);
                refArgmax = o;
            }
            if (gpu > gpuBest)
            {
                gpuBest = gpu;
                gpuArgmax = o;
            }
        }
        EXPECT_EQ(gpuArgmax, refArgmax) << "row=" << r;
    }
}

TEST(CpSpecKernels, GatherCodecEmbedRowsHandlesTheProjectedTalkerWidth)
{
    // Checkpoints whose Talker and CodePredictor hidden sizes differ gather at the Talker
    // width into a staging buffer and project afterwards, so the gather must be width- and
    // table-agnostic rather than assuming the CodePredictor hidden size.
    cudaStream_t stream = nullptr;
    constexpr int32_t numTables = 4;
    constexpr int32_t codebook = 64;
    constexpr int32_t hiddenDim = 1280;
    constexpr int32_t batch = 2;
    constexpr int32_t rows = 3;
    constexpr int32_t codeStride = 8;

    std::mt19937 rng(4711U);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<std::vector<__half>> tablesHost(numTables);
    std::vector<rt::Tensor> tables;
    std::vector<void const*> tablePtrsHost(numTables);
    for (int32_t t = 0; t < numTables; ++t)
    {
        tablesHost[t].resize(static_cast<size_t>(codebook) * hiddenDim);
        for (auto& x : tablesHost[t])
        {
            x = __float2half(dist(rng));
        }
        tables.emplace_back(rt::Coords{codebook, hiddenDim}, rt::DeviceType::kGPU, DataType::kHALF);
        copyHostToDevice<__half>(tables.back(), tablesHost[t]);
        tablePtrsHost[t] = tables.back().rawPointer();
    }
    auto tablePtrs
        = rt::Tensor({static_cast<int64_t>(numTables * sizeof(void*))}, rt::DeviceType::kGPU, DataType::kINT8);
    CUDA_CHECK(
        cudaMemcpy(tablePtrs.rawPointer(), tablePtrsHost.data(), numTables * sizeof(void*), cudaMemcpyHostToDevice));

    std::vector<int32_t> codesHost(static_cast<size_t>(batch) * codeStride, 0);
    std::vector<int32_t> tableIdxHost(static_cast<size_t>(batch) * rows, 0);
    std::uniform_int_distribution<int32_t> codeDist(0, codebook - 1);
    std::uniform_int_distribution<int32_t> tblDist(0, numTables - 1);
    for (int32_t b = 0; b < batch; ++b)
    {
        for (int32_t i = 0; i < rows; ++i)
        {
            codesHost[static_cast<size_t>(b) * codeStride + i] = codeDist(rng);
            tableIdxHost[static_cast<size_t>(b) * rows + i] = tblDist(rng);
        }
    }
    auto codeIds = rt::Tensor({batch, codeStride}, rt::DeviceType::kGPU, DataType::kINT32);
    auto tableIdx = rt::Tensor({batch, rows}, rt::DeviceType::kGPU, DataType::kINT32);
    auto output = rt::Tensor({batch, rows, hiddenDim}, rt::DeviceType::kGPU, DataType::kHALF);
    copyHostToDevice<int32_t>(codeIds, codesHost);
    copyHostToDevice<int32_t>(tableIdx, tableIdxHost);

    invokeGatherCodecEmbedRows(codeIds, static_cast<__half const* const*>(tablePtrs.rawPointer()),
        tableIdx.dataPointer<int32_t>(), batch, rows, codeStride, hiddenDim, output, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto const got = copyDeviceToHost<__half>(output);
    for (int32_t b = 0; b < batch; ++b)
    {
        for (int32_t i = 0; i < rows; ++i)
        {
            int32_t const tbl = tableIdxHost[static_cast<size_t>(b) * rows + i];
            int32_t const code = codesHost[static_cast<size_t>(b) * codeStride + i];
            for (int32_t d = 0; d < hiddenDim; ++d)
            {
                float const expected = __half2float(tablesHost[tbl][static_cast<size_t>(code) * hiddenDim + d]);
                float const actual = __half2float(got[(static_cast<size_t>(b) * rows + i) * hiddenDim + d]);
                ASSERT_EQ(actual, expected) << "batch=" << b << " row=" << i << " dim=" << d;
            }
        }
    }
}

//! One CodePredictor speculative round, wired the way the runtime wires it:
//! stacked lm_heads produce the draft logits for the depths ahead of the committed
//! one, both sides are filtered into dense rows, the draft is sampled, and the
//! verifier decides how much of the frame the round commits.
namespace
{

struct MockRound
{
    std::vector<int32_t> acceptLength;
    std::vector<int32_t> committed;
    std::vector<int32_t> draftIds;
};

//! @param targetIsDraft feeds the verifier the draft distribution as the target, which is the
//!        p == q case where the accept test min(1, p/q) can never reject.
MockRound runMockRound(int32_t batchSize, int32_t verifyLen, int32_t vocabSize, bool targetIsDraft, uint32_t seed)
{
    cudaStream_t stream = nullptr;
    int32_t const proposalLen = verifyLen - 1;
    int32_t const uniformStride = 2 * proposalLen + 1;

    auto draftLogits = rt::Tensor({batchSize * proposalLen, vocabSize}, rt::DeviceType::kGPU, DataType::kFLOAT);
    auto targetLogits = rt::Tensor({batchSize * verifyLen, vocabSize}, rt::DeviceType::kGPU, DataType::kFLOAT);
    copyHostToDevice<float>(draftLogits, randomLogits(batchSize * proposalLen, vocabSize, seed));
    copyHostToDevice<float>(targetLogits, randomLogits(batchSize * verifyLen, vocabSize, seed + 1U));

    auto draftProbs = rt::Tensor({batchSize, proposalLen, vocabSize}, rt::DeviceType::kGPU, DataType::kFLOAT);
    auto targetProbs = rt::Tensor({batchSize, verifyLen, vocabSize}, rt::DeviceType::kGPU, DataType::kFLOAT);
    cpSpecTopKTopPProbs(
        draftLogits, draftProbs, batchSize * proposalLen, vocabSize, kCpTemperature, kCpTopK, kCpTopP, stream);
    cpSpecTopKTopPProbs(
        targetLogits, targetProbs, batchSize * verifyLen, vocabSize, kCpTemperature, kCpTopK, kCpTopP, stream);

    auto draftIds = rt::Tensor({batchSize, proposalLen}, rt::DeviceType::kGPU, DataType::kINT32);
    auto sampleUniforms = rt::Tensor({batchSize * proposalLen}, rt::DeviceType::kGPU, DataType::kFLOAT);
    dsparkFillUniforms(sampleUniforms, batchSize * proposalLen, /*philoxSeed=*/0x2718281ULL, seed, stream);
    cpSpecSampleRows(
        draftProbs, sampleUniforms.dataPointer<float>(), draftIds, batchSize * proposalLen, vocabSize, stream);

    auto proposalLengths = rt::Tensor({batchSize}, rt::DeviceType::kGPU, DataType::kINT32);
    auto acceptUniforms = rt::Tensor({batchSize, uniformStride}, rt::DeviceType::kGPU, DataType::kFLOAT);
    auto acceptedIds = rt::Tensor({batchSize, verifyLen}, rt::DeviceType::kGPU, DataType::kINT32);
    auto acceptLength = rt::Tensor({batchSize}, rt::DeviceType::kGPU, DataType::kINT32);
    copyHostToDevice<int32_t>(proposalLengths, std::vector<int32_t>(batchSize, proposalLen));
    dsparkFillUniforms(acceptUniforms, batchSize * uniformStride, /*philoxSeed=*/0x31415926ULL, seed, stream);

    // The p == q case still needs a verifyLen-shaped target, so reuse the draft rows for the
    // drafted depths; only the trailing bonus row comes from the target.
    if (targetIsDraft)
    {
        auto const draftHost = copyDeviceToHost<float>(draftProbs);
        auto targetHost = copyDeviceToHost<float>(targetProbs);
        for (int32_t b = 0; b < batchSize; ++b)
        {
            for (int32_t t = 0; t < proposalLen; ++t)
            {
                auto const src = (static_cast<size_t>(b) * proposalLen + t) * vocabSize;
                auto const dst = (static_cast<size_t>(b) * verifyLen + t) * vocabSize;
                std::copy_n(draftHost.begin() + src, vocabSize, targetHost.begin() + dst);
            }
        }
        copyHostToDevice<float>(targetProbs, targetHost);
    }

    cpSpecProbabilisticAccept(targetProbs, draftProbs, draftIds, proposalLengths, acceptUniforms.dataPointer<float>(),
        acceptedIds, acceptLength, batchSize, proposalLen, proposalLen, proposalLen, vocabSize, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    return MockRound{copyDeviceToHost<int32_t>(acceptLength), copyDeviceToHost<int32_t>(acceptedIds),
        copyDeviceToHost<int32_t>(draftIds)};
}

} // namespace

TEST(CpSpecKernels, MockRoundCommitsAtLeastOneCodeAndAtMostTheWindow)
{
    constexpr int32_t batchSize = 8;
    constexpr int32_t verifyLen = 4;
    auto const round = runMockRound(batchSize, verifyLen, kCodebookSize, /*targetIsDraft=*/false, 9001U);

    for (int32_t b = 0; b < batchSize; ++b)
    {
        // A round always commits the verified position, so the frame cannot stall even when
        // every draft is rejected.
        EXPECT_GE(round.acceptLength[b], 1) << "batch=" << b;
        EXPECT_LE(round.acceptLength[b], verifyLen) << "batch=" << b;

        // Everything before the last committed position is the draft that survived.
        for (int32_t i = 0; i + 1 < round.acceptLength[b]; ++i)
        {
            EXPECT_EQ(round.committed[b * verifyLen + i], round.draftIds[b * (verifyLen - 1) + i])
                << "batch=" << b << " pos=" << i;
            EXPECT_GE(round.committed[b * verifyLen + i], 0);
            EXPECT_LT(round.committed[b * verifyLen + i], kCodebookSize);
        }
    }
}

TEST(CpSpecKernels, MockRoundAcceptsEveryDraftWhenTargetEqualsDraft)
{
    constexpr int32_t batchSize = 8;
    constexpr int32_t verifyLen = 4;
    auto const round = runMockRound(batchSize, verifyLen, kCodebookSize, /*targetIsDraft=*/true, 4711U);

    for (int32_t b = 0; b < batchSize; ++b)
    {
        EXPECT_EQ(round.acceptLength[b], verifyLen) << "batch=" << b;
        for (int32_t i = 0; i + 1 < verifyLen; ++i)
        {
            EXPECT_EQ(round.committed[b * verifyLen + i], round.draftIds[b * (verifyLen - 1) + i])
                << "batch=" << b << " pos=" << i;
        }
    }
}

//! The host bookkeeping the speculative rounds ran before their state moved to the device: the reference the begin
//! and commit kernels must reproduce byte for byte.
namespace
{

constexpr int32_t kRoundCodebook = 16;
constexpr int32_t kRoundCpHidden = 32;
constexpr int32_t kRoundTalkerHidden = 48;
constexpr int32_t kIntSentinel = -9;

struct HostRoundState
{
    std::vector<int32_t> committed;
    std::vector<int32_t> baseLengths;
    std::vector<int32_t> frameCodes;    //!< [batch, numCodes]
    std::vector<int32_t> verifyCodeIds; //!< [batch, window]
    std::vector<half> ctx;              //!< [batch, cpHidden]
    std::vector<half> codecHiddens;     //!< [batch, numCodes + 1, talkerHidden]
};

struct HostRoundPlanes
{
    std::vector<int32_t> draftHidden;
    std::vector<int32_t> draftHead;
    std::vector<int32_t> verifyHidden;
    std::vector<int32_t> verifyHead;
    std::vector<int32_t> verifyTable;
    std::vector<int32_t> proposals;
    std::vector<int32_t> positions;
    std::vector<int32_t> queryStarts;
    std::vector<int32_t> queryLengths;
    std::vector<int32_t> pastLengths;
    std::vector<int32_t> attentionLengths;
    std::vector<int64_t> logitsRows;
};

HostRoundPlanes referenceRoundPlanes(HostRoundState const& state, int32_t n, int32_t numCodes)
{
    HostRoundPlanes planes;
    int32_t const batch = static_cast<int32_t>(state.committed.size());
    int32_t const seqLen = n + 1;
    for (int32_t b = 0; b < batch; ++b)
    {
        int32_t const m = state.committed[b];
        for (int32_t t = 0; t < n; ++t)
        {
            planes.draftHidden.push_back(b);
            planes.draftHead.push_back(std::clamp(m + t, 0, numCodes - 1));
        }
        for (int32_t i = 0; i < seqLen; ++i)
        {
            planes.verifyHidden.push_back(b * seqLen + i);
            planes.verifyHead.push_back(std::clamp(m + i, 0, numCodes - 1));
            planes.verifyTable.push_back(std::clamp(m - 1 + i, 0, numCodes - 1));
            planes.positions.push_back(state.baseLengths[b] + i);
        }
        planes.proposals.push_back(std::max(0, std::min(n, numCodes - m - 1)));
        planes.queryStarts.push_back(b * seqLen);
        planes.queryLengths.push_back(seqLen);
        planes.pastLengths.push_back(state.baseLengths[b]);
        planes.attentionLengths.push_back(state.baseLengths[b] + seqLen);
        planes.logitsRows.push_back(b * seqLen + seqLen - 1);
    }
    planes.queryStarts.push_back(batch * seqLen);
    return planes;
}

void copyHalfRow(
    std::vector<half>& target, size_t targetRow, std::vector<half> const& source, size_t sourceRow, int32_t width)
{
    std::copy_n(source.begin() + sourceRow * width, width, target.begin() + targetRow * width);
}

void referenceCommit(HostRoundState& state, std::vector<int32_t> const& acceptLength,
    std::vector<int32_t> const& acceptedIds, std::vector<half> const& verifyHidden,
    std::vector<std::vector<half>> const& tables, int32_t n, int32_t window, int32_t numCodes)
{
    int32_t const batch = static_cast<int32_t>(state.committed.size());
    int32_t const seqLen = n + 1;
    for (int32_t b = 0; b < batch; ++b)
    {
        int32_t const m = state.committed[b];
        int32_t const accepted = n == 0 ? 1 : acceptLength[b];
        int32_t const usable = std::min(accepted, numCodes - m);
        for (int32_t i = 0; i < usable; ++i)
        {
            int32_t const code = acceptedIds[b * seqLen + i];
            state.frameCodes[b * numCodes + m + i] = code;
            int32_t const position = m + 1 + i;
            if (position <= numCodes - 1)
            {
                copyHalfRow(state.codecHiddens, static_cast<size_t>(b) * (numCodes + 1) + position,
                    tables[position - 1], code, kRoundTalkerHidden);
            }
        }
        if (usable > 0)
        {
            state.baseLengths[b] += usable;
            state.verifyCodeIds[b * window] = acceptedIds[b * seqLen + usable - 1];
            copyHalfRow(state.ctx, b, verifyHidden, static_cast<size_t>(b) * seqLen + usable - 1, kRoundCpHidden);
        }
        state.committed[b] = m + usable;
    }
}

std::vector<half> randomHalves(size_t count, std::mt19937& rng)
{
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<half> values(count);
    for (auto& value : values)
    {
        value = __float2half(dist(rng));
    }
    return values;
}

bool sameHalves(std::vector<half> const& a, std::vector<half> const& b)
{
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(half)) == 0;
}

//! Device buffers of one frame's rounds, every one sentinel-filled before the frame starts.
struct DeviceRounds
{
    DeviceRounds(int32_t batch, int32_t window, int32_t numCodes)
        : status({1}, rt::DeviceType::kGPU, DataType::kINT32)
        , committed({batch}, rt::DeviceType::kGPU, DataType::kINT32)
        , baseLengths({batch}, rt::DeviceType::kGPU, DataType::kINT32)
        , frameCodes({batch, numCodes}, rt::DeviceType::kGPU, DataType::kINT32)
        , verifyCodeIds({batch, window}, rt::DeviceType::kGPU, DataType::kINT32)
        , ctx({batch, kRoundCpHidden}, rt::DeviceType::kGPU, DataType::kHALF)
        , codecHiddens({batch, numCodes + 1, kRoundTalkerHidden}, rt::DeviceType::kGPU, DataType::kHALF)
    {
        for (auto* plane : {&draftHidden, &draftHead, &verifyHidden, &verifyHead, &verifyTable, &positions})
        {
            *plane = rt::Tensor({batch * window}, rt::DeviceType::kGPU, DataType::kINT32);
            copyHostToDevice<int32_t>(*plane, std::vector<int32_t>(batch * window, kIntSentinel));
        }
        for (auto* plane : {&proposals, &queryLengths, &pastLengths, &attentionLengths})
        {
            *plane = rt::Tensor({batch}, rt::DeviceType::kGPU, DataType::kINT32);
            copyHostToDevice<int32_t>(*plane, std::vector<int32_t>(batch, kIntSentinel));
        }
        queryStarts = rt::Tensor({batch + 1}, rt::DeviceType::kGPU, DataType::kINT32);
        copyHostToDevice<int32_t>(queryStarts, std::vector<int32_t>(batch + 1, kIntSentinel));
        logitsRows = rt::Tensor({batch}, rt::DeviceType::kGPU, DataType::kINT64);
        copyHostToDevice<int64_t>(logitsRows, std::vector<int64_t>(batch, kIntSentinel));
    }

    rt::Tensor status;
    rt::Tensor committed;
    rt::Tensor baseLengths;
    rt::Tensor frameCodes;
    rt::Tensor verifyCodeIds;
    rt::Tensor ctx;
    rt::Tensor codecHiddens;
    rt::Tensor draftHidden;
    rt::Tensor draftHead;
    rt::Tensor verifyHidden;
    rt::Tensor verifyHead;
    rt::Tensor verifyTable;
    rt::Tensor proposals;
    rt::Tensor positions;
    rt::Tensor queryStarts;
    rt::Tensor queryLengths;
    rt::Tensor pastLengths;
    rt::Tensor attentionLengths;
    rt::Tensor logitsRows;
};

//! Compare the device state with the reference; returns how many arrays differ.
int32_t compareState(DeviceRounds& device, HostRoundState const& host)
{
    int32_t differing = 0;
    differing += copyDeviceToHost<int32_t>(device.committed) != host.committed;
    differing += copyDeviceToHost<int32_t>(device.baseLengths) != host.baseLengths;
    differing += copyDeviceToHost<int32_t>(device.frameCodes) != host.frameCodes;
    differing += copyDeviceToHost<int32_t>(device.verifyCodeIds) != host.verifyCodeIds;
    differing += !sameHalves(copyDeviceToHost<half>(device.ctx), host.ctx);
    differing += !sameHalves(copyDeviceToHost<half>(device.codecHiddens), host.codecHiddens);
    differing += copyDeviceToHost<int32_t>(device.status)[0] != 0;
    return differing;
}

//! Compare the round planes' written prefixes with the reference; returns how many planes differ.
int32_t comparePlanes(DeviceRounds& device, HostRoundPlanes const& host)
{
    auto prefixDiffers = [](rt::Tensor const& tensor, auto const& expected) {
        using Value = typename std::decay_t<decltype(expected)>::value_type;
        auto const actual = copyDeviceToHost<Value>(tensor);
        return !std::equal(expected.begin(), expected.end(), actual.begin());
    };
    int32_t differing = 0;
    differing += prefixDiffers(device.draftHidden, host.draftHidden);
    differing += prefixDiffers(device.draftHead, host.draftHead);
    differing += prefixDiffers(device.verifyHidden, host.verifyHidden);
    differing += prefixDiffers(device.verifyHead, host.verifyHead);
    differing += prefixDiffers(device.verifyTable, host.verifyTable);
    differing += prefixDiffers(device.proposals, host.proposals);
    differing += prefixDiffers(device.positions, host.positions);
    differing += prefixDiffers(device.queryStarts, host.queryStarts);
    differing += prefixDiffers(device.queryLengths, host.queryLengths);
    differing += prefixDiffers(device.pastLengths, host.pastLengths);
    differing += prefixDiffers(device.attentionLengths, host.attentionLengths);
    differing += prefixDiffers(device.logitsRows, host.logitsRows);
    return differing;
}

} // namespace

// Given random codec tables, prefill hidden rows and code_1 values, and rounds whose accept lengths, codes and verify
//       hidden rows are random, so rows finish their frames in different rounds and the last rounds draft nothing
// When a frame runs through the begin-frame, code_1, begin-round and commit kernels for cohorts of 1..4 rows, verify
//      windows of 2, 3, 4 and 8, and 15- and 31-code frames
// Then after every kernel the selectors, proposals, verify metadata, committed counts, base lengths, codes, verify
//      rows, contexts and codec-hidden windows equal what the host bookkeeping they replace computes
TEST(CpSpecKernels, RoundStateKernelsMatchTheHostBookkeeping)
{
    cudaStream_t stream = nullptr;
    int32_t draftlessRounds = 0;
    int32_t roundsAfterARowFinished = 0;
    for (int32_t numCodes : {15, 31})
    {
        for (int32_t window : {2, 3, 4, 8})
        {
            for (int32_t batch = 1; batch <= 4; ++batch)
            {
                std::mt19937 rng(static_cast<uint32_t>(numCodes * 1000 + window * 10 + batch));
                std::uniform_int_distribution<int32_t> codeDist(0, kRoundCodebook - 1);

                std::vector<std::vector<half>> tables;
                std::vector<rt::Tensor> deviceTables;
                std::vector<half const*> tablePointers;
                for (int32_t g = 0; g < numCodes; ++g)
                {
                    tables.push_back(randomHalves(static_cast<size_t>(kRoundCodebook) * kRoundTalkerHidden, rng));
                    deviceTables.emplace_back(
                        rt::Coords{kRoundCodebook, kRoundTalkerHidden}, rt::DeviceType::kGPU, DataType::kHALF);
                    copyHostToDevice<half>(deviceTables.back(), tables.back());
                    tablePointers.push_back(static_cast<half const*>(deviceTables.back().rawPointer()));
                }
                auto tablePointerArray = rt::Tensor(
                    {static_cast<int64_t>(numCodes * sizeof(half const*))}, rt::DeviceType::kGPU, DataType::kINT8);
                CUDA_CHECK(cudaMemcpy(tablePointerArray.rawPointer(), tablePointers.data(),
                    numCodes * sizeof(half const*), cudaMemcpyHostToDevice));

                auto const prefillHost = randomHalves(static_cast<size_t>(batch) * 2 * kRoundCpHidden, rng);
                std::vector<int32_t> codeOneHost(batch);
                for (auto& code : codeOneHost)
                {
                    code = codeDist(rng);
                }
                auto prefill = rt::Tensor({batch * 2, kRoundCpHidden}, rt::DeviceType::kGPU, DataType::kHALF);
                auto codeOne = rt::Tensor({batch}, rt::DeviceType::kGPU, DataType::kINT32);
                copyHostToDevice<half>(prefill, prefillHost);
                copyHostToDevice<int32_t>(codeOne, codeOneHost);

                DeviceRounds device(batch, window, numCodes);
                HostRoundState host;
                host.committed.assign(batch, kIntSentinel);
                host.baseLengths.assign(batch, kIntSentinel);
                host.frameCodes.assign(static_cast<size_t>(batch) * numCodes, kIntSentinel);
                host.verifyCodeIds.assign(static_cast<size_t>(batch) * window, kIntSentinel);
                host.ctx.assign(static_cast<size_t>(batch) * kRoundCpHidden, __float2half(5.0F));
                host.codecHiddens.assign(
                    static_cast<size_t>(batch) * (numCodes + 1) * kRoundTalkerHidden, __float2half(5.0F));
                copyHostToDevice<int32_t>(device.status, std::vector<int32_t>{kIntSentinel});
                copyHostToDevice<int32_t>(device.committed, host.committed);
                copyHostToDevice<int32_t>(device.baseLengths, host.baseLengths);
                copyHostToDevice<int32_t>(device.frameCodes, host.frameCodes);
                copyHostToDevice<int32_t>(device.verifyCodeIds, host.verifyCodeIds);
                copyHostToDevice<half>(device.ctx, host.ctx);
                copyHostToDevice<half>(device.codecHiddens, host.codecHiddens);

                CpSpecFrameState const state{device.status.dataPointer<int32_t>(),
                    device.committed.dataPointer<int32_t>(), device.baseLengths.dataPointer<int32_t>(),
                    device.frameCodes.dataPointer<int32_t>(), device.verifyCodeIds.dataPointer<int32_t>(),
                    static_cast<half*>(device.ctx.rawPointer()), static_cast<half*>(device.codecHiddens.rawPointer()),
                    static_cast<half const* const*>(tablePointerArray.rawPointer()), window, kRoundCpHidden,
                    kRoundTalkerHidden, numCodes};
                CpSpecRoundPlanes const planes{device.draftHidden.dataPointer<int32_t>(),
                    device.draftHead.dataPointer<int32_t>(), device.verifyHidden.dataPointer<int32_t>(),
                    device.verifyHead.dataPointer<int32_t>(), device.verifyTable.dataPointer<int32_t>(),
                    device.proposals.dataPointer<int32_t>(), device.positions.dataPointer<int32_t>(),
                    device.queryStarts.dataPointer<int32_t>(), device.queryLengths.dataPointer<int32_t>(),
                    device.pastLengths.dataPointer<int32_t>(), device.attentionLengths.dataPointer<int32_t>(),
                    device.logitsRows.dataPointer<int64_t>()};

                cpSpecBeginFrame(state, static_cast<half const*>(prefill.rawPointer()), batch, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                host.committed.assign(batch, 1);
                host.baseLengths.assign(batch, 2);
                for (int32_t b = 0; b < batch; ++b)
                {
                    copyHalfRow(host.ctx, b, prefillHost, static_cast<size_t>(b) * 2 + 1, kRoundCpHidden);
                }
                ASSERT_EQ(compareState(device, host), 0)
                    << "after begin-frame; codes=" << numCodes << " window=" << window << " batch=" << batch;

                cpSpecCommitCodeOne(state, codeOne.dataPointer<int32_t>(), batch, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                for (int32_t b = 0; b < batch; ++b)
                {
                    host.frameCodes[static_cast<size_t>(b) * numCodes] = codeOneHost[b];
                    host.verifyCodeIds[static_cast<size_t>(b) * window] = codeOneHost[b];
                    copyHalfRow(host.codecHiddens, static_cast<size_t>(b) * (numCodes + 1) + 1, tables[0],
                        codeOneHost[b], kRoundTalkerHidden);
                }
                ASSERT_EQ(compareState(device, host), 0)
                    << "after code_1; codes=" << numCodes << " window=" << window << " batch=" << batch;

                for (int32_t round = 0; *std::min_element(host.committed.begin(), host.committed.end()) < numCodes;
                    ++round)
                {
                    int32_t maxRemaining = 0;
                    for (int32_t m : host.committed)
                    {
                        maxRemaining = std::max(maxRemaining, numCodes - m);
                    }
                    int32_t const n = std::max(0, std::min(window - 1, maxRemaining - 1));
                    int32_t const seqLen = n + 1;
                    draftlessRounds += n == 0;
                    roundsAfterARowFinished
                        += *std::max_element(host.committed.begin(), host.committed.end()) == numCodes;

                    cpSpecBeginRound(state, planes, n, batch, stream);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    ASSERT_EQ(comparePlanes(device, referenceRoundPlanes(host, n, numCodes)), 0)
                        << "begin-round " << round << "; codes=" << numCodes << " window=" << window
                        << " batch=" << batch;

                    // A round without drafts must not read its accept lengths, so they hold junk here.
                    std::uniform_int_distribution<int32_t> acceptDist(1, seqLen);
                    std::vector<int32_t> acceptLengthHost(batch);
                    for (auto& accepted : acceptLengthHost)
                    {
                        accepted = n == 0 ? seqLen + 3 : acceptDist(rng);
                    }
                    std::vector<int32_t> acceptedHost(static_cast<size_t>(batch) * seqLen);
                    for (auto& code : acceptedHost)
                    {
                        code = codeDist(rng);
                    }
                    auto const verifyHiddenHost
                        = randomHalves(static_cast<size_t>(batch) * seqLen * kRoundCpHidden, rng);
                    auto acceptLength = rt::Tensor({batch}, rt::DeviceType::kGPU, DataType::kINT32);
                    auto accepted = rt::Tensor({batch, seqLen}, rt::DeviceType::kGPU, DataType::kINT32);
                    auto verifyHidden
                        = rt::Tensor({batch * seqLen, kRoundCpHidden}, rt::DeviceType::kGPU, DataType::kHALF);
                    copyHostToDevice<int32_t>(acceptLength, acceptLengthHost);
                    copyHostToDevice<int32_t>(accepted, acceptedHost);
                    copyHostToDevice<half>(verifyHidden, verifyHiddenHost);

                    cpSpecCommitRound(state, acceptLength.dataPointer<int32_t>(), accepted.dataPointer<int32_t>(),
                        static_cast<half const*>(verifyHidden.rawPointer()), n, batch, stream);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    referenceCommit(
                        host, acceptLengthHost, acceptedHost, verifyHiddenHost, tables, n, window, numCodes);
                    ASSERT_EQ(compareState(device, host), 0)
                        << "commit " << round << "; codes=" << numCodes << " window=" << window << " batch=" << batch;
                }
            }
        }
    }
    // Without these the clamps and the kept-prefix cut would go untested.
    EXPECT_GT(draftlessRounds, 0);
    EXPECT_GT(roundsAfterARowFinished, 0);
}

// Given a cohort of three rows past code_1, one round of two drafts, and an accept length one past the window for
//       the middle row
// When the round is committed
// Then the status reports the out-of-range length and the middle row keeps its state, while the others commit
TEST(CpSpecKernels, RoundCommitFlagsAnAcceptLengthPastTheWindow)
{
    cudaStream_t stream = nullptr;
    constexpr int32_t batch = 3;
    constexpr int32_t window = 3;
    constexpr int32_t numCodes = 15;
    constexpr int32_t n = 2;
    constexpr int32_t seqLen = n + 1;
    std::mt19937 rng(31U);

    std::vector<std::vector<half>> tables;
    std::vector<rt::Tensor> deviceTables;
    std::vector<half const*> tablePointers;
    for (int32_t g = 0; g < numCodes; ++g)
    {
        tables.push_back(randomHalves(static_cast<size_t>(kRoundCodebook) * kRoundTalkerHidden, rng));
        deviceTables.emplace_back(
            rt::Coords{kRoundCodebook, kRoundTalkerHidden}, rt::DeviceType::kGPU, DataType::kHALF);
        copyHostToDevice<half>(deviceTables.back(), tables.back());
        tablePointers.push_back(static_cast<half const*>(deviceTables.back().rawPointer()));
    }
    auto tablePointerArray
        = rt::Tensor({static_cast<int64_t>(numCodes * sizeof(half const*))}, rt::DeviceType::kGPU, DataType::kINT8);
    CUDA_CHECK(cudaMemcpy(
        tablePointerArray.rawPointer(), tablePointers.data(), numCodes * sizeof(half const*), cudaMemcpyHostToDevice));

    DeviceRounds device(batch, window, numCodes);
    HostRoundState host;
    host.committed.assign(batch, 1);
    host.baseLengths.assign(batch, 2);
    host.frameCodes.assign(static_cast<size_t>(batch) * numCodes, kIntSentinel);
    host.verifyCodeIds.assign(static_cast<size_t>(batch) * window, kIntSentinel);
    host.ctx = randomHalves(static_cast<size_t>(batch) * kRoundCpHidden, rng);
    host.codecHiddens.assign(static_cast<size_t>(batch) * (numCodes + 1) * kRoundTalkerHidden, __float2half(5.0F));
    copyHostToDevice<int32_t>(device.status, std::vector<int32_t>{0});
    copyHostToDevice<int32_t>(device.committed, host.committed);
    copyHostToDevice<int32_t>(device.baseLengths, host.baseLengths);
    copyHostToDevice<int32_t>(device.frameCodes, host.frameCodes);
    copyHostToDevice<int32_t>(device.verifyCodeIds, host.verifyCodeIds);
    copyHostToDevice<half>(device.ctx, host.ctx);
    copyHostToDevice<half>(device.codecHiddens, host.codecHiddens);
    CpSpecFrameState const state{device.status.dataPointer<int32_t>(), device.committed.dataPointer<int32_t>(),
        device.baseLengths.dataPointer<int32_t>(), device.frameCodes.dataPointer<int32_t>(),
        device.verifyCodeIds.dataPointer<int32_t>(), static_cast<half*>(device.ctx.rawPointer()),
        static_cast<half*>(device.codecHiddens.rawPointer()),
        static_cast<half const* const*>(tablePointerArray.rawPointer()), window, kRoundCpHidden, kRoundTalkerHidden,
        numCodes};

    std::vector<int32_t> const acceptLengthHost{2, seqLen + 1, seqLen};
    std::vector<int32_t> acceptedHost(static_cast<size_t>(batch) * seqLen);
    std::uniform_int_distribution<int32_t> codeDist(0, kRoundCodebook - 1);
    for (auto& code : acceptedHost)
    {
        code = codeDist(rng);
    }
    auto const verifyHiddenHost = randomHalves(static_cast<size_t>(batch) * seqLen * kRoundCpHidden, rng);
    auto acceptLength = rt::Tensor({batch}, rt::DeviceType::kGPU, DataType::kINT32);
    auto accepted = rt::Tensor({batch, seqLen}, rt::DeviceType::kGPU, DataType::kINT32);
    auto verifyHidden = rt::Tensor({batch * seqLen, kRoundCpHidden}, rt::DeviceType::kGPU, DataType::kHALF);
    copyHostToDevice<int32_t>(acceptLength, acceptLengthHost);
    copyHostToDevice<int32_t>(accepted, acceptedHost);
    copyHostToDevice<half>(verifyHidden, verifyHiddenHost);

    cpSpecCommitRound(state, acceptLength.dataPointer<int32_t>(), accepted.dataPointer<int32_t>(),
        static_cast<half const*>(verifyHidden.rawPointer()), n, batch, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // The reference commits the two in-range rows and leaves the middle one as it was.
    HostRoundState expected = host;
    HostRoundState middleKept = host;
    referenceCommit(expected, acceptLengthHost, acceptedHost, verifyHiddenHost, tables, n, window, numCodes);
    expected.committed[1] = middleKept.committed[1];
    expected.baseLengths[1] = middleKept.baseLengths[1];
    std::copy_n(middleKept.frameCodes.begin() + numCodes, numCodes, expected.frameCodes.begin() + numCodes);
    expected.verifyCodeIds[window] = middleKept.verifyCodeIds[window];
    std::copy_n(middleKept.ctx.begin() + kRoundCpHidden, kRoundCpHidden, expected.ctx.begin() + kRoundCpHidden);
    size_t const window1 = static_cast<size_t>(numCodes + 1) * kRoundTalkerHidden;
    std::copy_n(middleKept.codecHiddens.begin() + window1, window1, expected.codecHiddens.begin() + window1);

    EXPECT_EQ(copyDeviceToHost<int32_t>(device.status)[0], kCpSpecAcceptLengthOutOfRange);
    copyHostToDevice<int32_t>(device.status, std::vector<int32_t>{0});
    EXPECT_EQ(compareState(device, expected), 0);
}
