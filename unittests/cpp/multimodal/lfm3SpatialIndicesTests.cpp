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
#include <array>
#include <gtest/gtest.h>
#include <vector>

TEST(Lfm3SpatialIndicesTest, PreservesNonSquareFrameBoundaries)
{
    // Given non-square images and an odd sampled-frame video with a padded final temporal group.
    // When spatial neighborhoods are prepared in merge-block order.
    // Then every neighbor is the correct patch within its own frame, or zero padding.
    using namespace trt_edgellm::rt;
    std::vector<VisionSpan> spans(2);
    spans[0].vit = {1, 2, 4, 0};
    spans[1].vit = {3, 4, 2, 8};
    std::vector<int32_t> indices(32 * 9, -1);
    fillLfm3SpatialIndices(indices.data(), indices.size() / 9, spans);
    std::array<int32_t, 72> const firstFrame{0, 0, 0, 0, 1, 2, 0, 3, 4, 0, 0, 0, 1, 2, 5, 3, 4, 7, 0, 1, 2, 0, 3, 4, 0,
        0, 0, 1, 2, 5, 3, 4, 7, 0, 0, 0, 0, 0, 0, 2, 5, 6, 4, 7, 8, 0, 0, 0, 5, 6, 0, 7, 8, 0, 2, 5, 6, 4, 7, 8, 0, 0,
        0, 5, 6, 0, 7, 8, 0, 0, 0, 0};
    EXPECT_EQ(std::vector<int32_t>(indices.begin(), indices.begin() + 72),
        std::vector<int32_t>(firstFrame.begin(), firstFrame.end()));
    std::array<int32_t, 9> const firstCorner{0, 0, 0, 0, 9, 10, 0, 11, 12};
    EXPECT_EQ(std::vector<int32_t>(indices.begin() + 72, indices.begin() + 81),
        std::vector<int32_t>(firstCorner.begin(), firstCorner.end()));
    for (int32_t frame = 1; frame < 4; ++frame)
    {
        for (int32_t patch = 0; patch < 8; ++patch)
        {
            for (int32_t neighbor = 0; neighbor < 9; ++neighbor)
            {
                int32_t const value = indices[(frame * 8 + patch) * 9 + neighbor];
                EXPECT_TRUE(value == 0 || (value > frame * 8 && value <= (frame + 1) * 8));
            }
        }
    }
}
