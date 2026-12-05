# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""LFM3-VL provider resize policy bounded by the compiled visual profile."""
import math


def resized_shape(frames: int,
                  width: int,
                  height: int,
                  limits: dict,
                  *,
                  is_video: bool = True) -> tuple[int, int]:
    """Return height/width, retaining odd frame counts until temporal padding."""
    if min(frames, width, height) <= 0:
        raise ValueError("LFM3-VL media dimensions must be positive")
    factor = limits["patch_size"] * limits["merge_size"]
    temporal = limits.get("temporal_patch_size", 2) if is_video else 1
    if is_video and min(height, width) < factor:
        scale = max(factor / height, factor / width)
        height, width = int(height * scale), int(width * scale)
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            "LFM3-VL media aspect ratio exceeds the supported limit")
    processor = limits.get(
        "video_processor" if is_video else "image_processor", {})
    size = processor.get("size", {})
    minimum = size.get("shortest_edge", 4096 if is_video else 65536)
    maximum = size.get("longest_edge", 25165824 if is_video else 16777216)
    if is_video and processor.get("cap_pixels_per_frame", False):
        raise ValueError("LFM3-VL requires uncapped per-frame video resizing")
    h, w = round(height / factor) * factor, round(width / factor) * factor
    t = round(frames / temporal) * temporal if is_video else 1

    def shrink(beta):
        return (max(factor,
                    math.floor(height / beta / factor) * factor),
                max(factor,
                    math.floor(width / beta / factor) * factor))

    if t * h * w > maximum:
        h, w = shrink(math.sqrt(frames * height * width / maximum))
    elif t * h * w < minimum:
        beta = math.sqrt(minimum / (frames * height * width))
        h, w = math.ceil(height * beta / factor) * factor, math.ceil(
            width * beta / factor) * factor
    groups = math.ceil(frames / temporal) if is_video else 1
    cap = limits["max_image_tokens_per_image"] * factor**2
    if groups * h * w > cap:
        h, w = shrink(math.sqrt(groups * height * width / cap))
    if groups * h * w > cap:
        raise ValueError("LFM3-VL video cannot fit the visual token profile")
    return h, w


def visual_tokens(frames: int,
                  width: int,
                  height: int,
                  limits: dict,
                  *,
                  is_video: bool = True) -> int:
    """Count the exact merged tokens after provider resize and frame padding."""
    height, width = resized_shape(frames,
                                  width,
                                  height,
                                  limits,
                                  is_video=is_video)
    factor = limits["patch_size"] * limits["merge_size"]
    groups = math.ceil(frames /
                       limits.get("temporal_patch_size", 2)) if is_video else 1
    return groups * height * width // factor**2
