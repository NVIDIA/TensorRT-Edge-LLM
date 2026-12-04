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

#include "multimodal/lfm3/lfm3vlViTRunner.h"
#include "common/bindingNames.h"
#include "common/checkMacros.h"
#include "common/trtInterop.h"
#include "kernels/preprocessKernels/imageUtilKernels.h"
#include <algorithm>
#include <cmath>
#include <fstream>

namespace trt_edgellm::rt
{
namespace
{
int64_t patchIndex(int64_t row, int64_t col, int64_t width)
{
    return ((row / 2) * (width / 2) + col / 2) * 4 + (row % 2) * 2 + col % 2;
}
void fillPatchNeighbors(int32_t* output, int64_t base, int64_t row, int64_t col, int64_t height, int64_t width)
{
    for (int64_t dy = -1; dy <= 1; ++dy)
    {
        for (int64_t dx = -1; dx <= 1; ++dx)
        {
            bool const valid = row + dy >= 0 && row + dy < height && col + dx >= 0 && col + dx < width;
            output[(dy + 1) * 3 + dx + 1]
                = valid ? static_cast<int32_t>(base + patchIndex(row + dy, col + dx, width) + 1) : 0;
        }
    }
}

void fillFrameNeighbors(int32_t* output, int64_t base, int64_t height, int64_t width)
{
    for (int64_t row = 0; row < height; ++row)
    {
        for (int64_t col = 0; col < width; ++col)
        {
            int64_t const index = base + patchIndex(row, col, width);
            fillPatchNeighbors(output + index * 9, base, row, col, height, width);
        }
    }
}

std::tuple<int64_t, int64_t> shrinkSpatialDimensions(int64_t height, int64_t width, int64_t factor, double beta)
{
    return {std::max(factor, static_cast<int64_t>(std::floor(height / beta / factor)) * factor),
        std::max(factor, static_cast<int64_t>(std::floor(width / beta / factor)) * factor)};
}

std::tuple<int64_t, int64_t> providerSpatialDimensions(int64_t frames, int64_t height, int64_t width, int64_t factor,
    int64_t temporal, int64_t minPixels, int64_t maxPixels)
{
    int64_t const tBar = static_cast<int64_t>(std::nearbyint(static_cast<double>(frames) / temporal)) * temporal;
    int64_t const hBar = static_cast<int64_t>(std::nearbyint(static_cast<double>(height) / factor)) * factor;
    int64_t const wBar = static_cast<int64_t>(std::nearbyint(static_cast<double>(width) / factor)) * factor;
    if (tBar * hBar * wBar > maxPixels)
    {
        return shrinkSpatialDimensions(
            height, width, factor, std::sqrt(static_cast<double>(frames * height * width) / maxPixels));
    }
    if (tBar * hBar * wBar < minPixels)
    {
        double const beta = std::sqrt(static_cast<double>(minPixels) / (frames * height * width));
        return {static_cast<int64_t>(std::ceil(height * beta / factor)) * factor,
            static_cast<int64_t>(std::ceil(width * beta / factor)) * factor};
    }
    return {hBar, wBar};
}

std::tuple<int64_t, int64_t> normalizeMediaDimensions(
    int64_t height, int64_t width, int64_t factor, bool isVideo, int64_t maxRatio)
{
    if (isVideo && (height < factor || width < factor))
    {
        double const scale = std::max(static_cast<double>(factor) / height, static_cast<double>(factor) / width);
        height = static_cast<int64_t>(height * scale);
        width = static_cast<int64_t>(width * scale);
    }
    ELLM_CHECK(static_cast<double>(std::max(height, width)) / std::min(height, width) <= maxRatio,
        "LFM3-VL media aspect ratio exceeds the supported limit");
    return {height, width};
}
} // namespace

void fillLfm3SpatialIndices(int32_t* output, size_t patchCapacity, std::vector<VisionSpan> const& spans)
{
    for (auto const& span : spans)
    {
        auto const& grid = span.vit;
        ELLM_CHECK(grid.gridH > 0 && grid.gridW > 0 && grid.gridH % 2 == 0 && grid.gridW % 2 == 0,
            "LFM3-VL spatial grids require positive even dimensions");
        int64_t const frameSize = grid.gridH * grid.gridW;
        ELLM_CHECK(grid.patchStart >= 0 && grid.gridT > 0
                && grid.patchStart + grid.gridT * frameSize <= static_cast<int64_t>(patchCapacity),
            "LFM3-VL spatial grid exceeds the patch buffer");
        for (int64_t frame = 0; frame < grid.gridT; ++frame)
        {
            fillFrameNeighbors(output, grid.patchStart + frame * frameSize, grid.gridH, grid.gridW);
        }
    }
}

bool Lfm3VlViTRunner::validateExtraConfig(nlohmann::json const& config)
{
    auto const& vision = config.at("vision_config");
    ELLM_CHECK(vision.at("conv_kernel_size") == 3 && vision.at("spatial_merge_size") == 2,
        "LFM3-VL requires 3x3 spatial convolution and 2x2 merging");
    mVisionTheta = vision.at("rope_parameters").at("rope_theta").get<float>();
    std::ifstream input(mEngineDir + "/preprocessor_config.json");
    auto const processor = nlohmann::json::parse(input);
    auto const& imageSize = processor.at("image_processor").at("size");
    auto const& video = processor.at("video_processor");
    ELLM_CHECK(!video.value("cap_pixels_per_frame", false),
        "LFM3-VL requires the checkpoint's uncapped per-frame video resize policy");
    mMinImagePixels = imageSize.at("shortest_edge").get<int64_t>();
    mMaxImagePixels = imageSize.at("longest_edge").get<int64_t>();
    mMinVideoPixels = video.at("size").at("shortest_edge").get<int64_t>();
    mMaxVideoPixels = video.at("size").at("longest_edge").get<int64_t>();
    return true;
}

bool Lfm3VlViTRunner::usesMropePositions() const
{
    return false;
}

bool Lfm3VlViTRunner::expandsMediaByTokenId() const
{
    return true;
}

void Lfm3VlViTRunner::appendVideoTokens(std::vector<int32_t>& tokens, rt::imageUtils::ImageData const& video,
    std::vector<VisionSpan> const& spans, size_t& spanIdx, size_t spanEnd,
    trt_edgellm::tokenizer::Tokenizer const* tokenizer) const
{
    tokens.push_back(mConfig.visionStartTokenId);
    Qwen3VLViTRunner::appendVideoTokens(tokens, video, spans, spanIdx, spanEnd, tokenizer);
    tokens.push_back(mConfig.visionEndTokenId);
}

bool Lfm3VlViTRunner::allocateExtraBuffers(int64_t /*maxImageTokens*/)
{
    mSpatialIndices = Tensor({mConfig.maxHW, 9}, DeviceType::kGPU, DataType::kINT32, "Lfm3Vl::spatialIndices");
    mSpatialIndicesHost = Tensor({mConfig.maxHW, 9}, DeviceType::kCPU, DataType::kINT32, "Lfm3Vl::spatialIndicesHost");
    mOutputTensors.emplace_back(mOutputEmbedding);
    return mVisualContext->setTensorAddress(binding_names::kSpatialIndices, mSpatialIndices.rawPointer());
}

void Lfm3VlViTRunner::buildExtraInputs(
    std::vector<VisionSpan> const& spans, int64_t totalSeqLength, int64_t /*totalImageTokens*/, cudaStream_t stream)
{
    ELLM_CHECK(mSpatialIndices.reshape({totalSeqLength, 9}), "LFM3-VL spatial index capacity exceeded");
    ELLM_CHECK(mSpatialIndicesHost.reshape({totalSeqLength, 9}), "LFM3-VL spatial staging capacity exceeded");
    auto* indices = static_cast<int32_t*>(mSpatialIndicesHost.rawPointer());
    fillLfm3SpatialIndices(indices, static_cast<size_t>(totalSeqLength), spans);
    CUDA_CHECK(cudaMemcpyAsync(
        mSpatialIndices.rawPointer(), indices, totalSeqLength * 9 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
}

bool Lfm3VlViTRunner::bindExtraInputShapes()
{
    return mVisualContext->setInputShape(binding_names::kSpatialIndices, toTrtDims(mSpatialIndices.getShape()));
}

void Lfm3VlViTRunner::buildRotaryPosEmb(std::vector<VisionSpan> const& spans, cudaStream_t stream)
{
    for (auto const& span : spans)
    {
        kernel::initRotaryPosEmbQwenViT(mRotaryPosEmb, {span.vit.gridT, span.vit.gridH, span.vit.gridW},
            mConfig.mergeSize, span.vit.patchStart, mVisionTheta, 1.0F, stream);
    }
}

std::tuple<int64_t, int64_t> Lfm3VlViTRunner::getResizedImageSize(
    int64_t numFrames, bool isVideo, int64_t height, int64_t width, int64_t maxRatio)
{
    ELLM_CHECK(height > 0 && width > 0 && numFrames > 0, "LFM3-VL media dimensions must be positive");
    int64_t const factor = mConfig.patchSize * mConfig.mergeSize;
    std::tie(height, width) = normalizeMediaDimensions(height, width, factor, isVideo, maxRatio);
    int64_t const temporal = isVideo ? mConfig.temporalPatchSize : 1;
    int64_t const groups = isVideo ? (numFrames + temporal - 1) / temporal : 1;
    auto [hBar, wBar] = providerSpatialDimensions(isVideo ? numFrames : 1, height, width, factor, temporal,
        isVideo ? mMinVideoPixels : mMinImagePixels, isVideo ? mMaxVideoPixels : mMaxImagePixels);
    // Engine profiles are stricter than the provider's unconstrained preprocessing budget.
    int64_t const profilePixels = mConfig.maxImageTokensPerImage * factor * factor;
    if (groups * hBar * wBar > profilePixels)
    {
        std::tie(hBar, wBar) = shrinkSpatialDimensions(
            height, width, factor, std::sqrt(static_cast<double>(groups * height * width) / profilePixels));
    }
    ELLM_CHECK(groups * hBar * wBar <= profilePixels,
        "EDGELLM_BAD_MEDIA_COUNT: LFM3-VL video cannot fit the visual token profile");
    return {hBar, wBar};
}
} // namespace trt_edgellm::rt
