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

#include "runtime/streaming.h"

#include <gtest/gtest.h>

#include <string>
#include <utility>

using trt_edgellm::rt::VideoChunk;
using trt_edgellm::rt::VideoStreamChannel;

// Given a video channel built with a depth of one whose stream ended with a chunk of frames still queued
// When it is rearmed, and the producer then takes a buffer the size of that chunk's frames
// Then the producer gets the queued chunk's frames: the pixels of a video chunk are the buffer the channel recycles
TEST(VideoStreamChannelTest, ARearmedChannelRecyclesTheFramesStillQueued)
{
    VideoStreamChannel channel(1);
    VideoChunk queued;
    queued.rgb8 = std::string(4096, 'v');
    queued.numFrames = 1;
    channel.push(std::move(queued));
    channel.finish();

    channel.rearm();

    EXPECT_EQ(channel.takeBuffer(4096), std::string(4096, 'v'));
}
