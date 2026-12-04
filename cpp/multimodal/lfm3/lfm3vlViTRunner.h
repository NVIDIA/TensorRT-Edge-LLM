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

#include "multimodal/qwen3/qwen3vlViTRunner.h"
#include <cstddef>

namespace trt_edgellm::rt
{
//! Fill one-based 3x3 patch neighborhoods in merge-block order; zero denotes padding.
void fillLfm3SpatialIndices(int32_t* output, size_t patchCapacity, std::vector<VisionSpan> const& spans);

//! Packed LFM3-VL vision with stateless spatial convolution and sequential language positions.
class Lfm3VlViTRunner : public Qwen3VLViTRunner
{
public:
    using Qwen3VLViTRunner::Qwen3VLViTRunner;

protected:
    bool validateExtraConfig(nlohmann::json const& config) override;
    bool usesMropePositions() const override;
    bool expandsMediaByTokenId() const override;
    void appendVideoTokens(std::vector<int32_t>& tokens, rt::imageUtils::ImageData const& video,
        std::vector<VisionSpan> const& spans, size_t& spanIdx, size_t spanEnd,
        trt_edgellm::tokenizer::Tokenizer const* tokenizer) const override;
    bool allocateExtraBuffers(int64_t maxImageTokens) override;
    void buildExtraInputs(std::vector<VisionSpan> const& spans, int64_t totalSeqLength, int64_t totalImageTokens,
        cudaStream_t stream) override;
    bool bindExtraInputShapes() override;
    void buildRotaryPosEmb(std::vector<VisionSpan> const& spans, cudaStream_t stream) override;
    std::tuple<int64_t, int64_t> getResizedImageSize(
        int64_t numFrames, bool isVideo, int64_t height, int64_t width, int64_t maxRatio = 200) override;

private:
    Tensor mSpatialIndices{};     //!< Frame-local 3x3 neighborhoods on the device.
    Tensor mSpatialIndicesHost{}; //!< Pinned staging, retained until the request stream completes.
    float mVisionTheta{1000000.0F};
    int64_t mMinImagePixels{65536};
    int64_t mMaxImagePixels{16777216};
    int64_t mMinVideoPixels{4096};
    int64_t mMaxVideoPixels{25165824};
};
} // namespace trt_edgellm::rt
