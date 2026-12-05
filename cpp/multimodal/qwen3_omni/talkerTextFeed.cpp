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

#include "multimodal/qwen3_omni/talkerTextFeed.h"

#include "common/checkMacros.h"

#include <algorithm>
#include <string>

namespace trt_edgellm
{
namespace rt
{
namespace qwen3_omni
{
namespace
{

//! <|im_start|>, the role, the newline and the first reply token: the assistant rows the
//! segments prefill consumes. Trailing rows start after them.
constexpr int64_t kAssistantPrefillRows = 4;

} // namespace

TalkerTextFeed::TalkerTextFeed(Config const& config)
    : mConfig(config)
{
    ELLM_CHECK(mConfig.layout != Layout::kChunked || mConfig.chunkTokens > 0, "chunked feed needs a positive chunk");
    ELLM_CHECK(mConfig.layout != Layout::kSegments || mConfig.trailingCapacity >= 0,
        "segments feed needs a non-negative trailing capacity");
}

bool TalkerTextFeed::start(int32_t const* promptIds, int64_t promptLength)
{
    mPromptLength = promptLength;
    mAssistantStart = -1;
    mObserved = 0;
    mTextTokens = 0;
    mFinal = false;
    mTextEnded = false;
    mDiverged = false;
    for (int64_t i = promptLength - 2; i >= 0; --i)
    {
        if (promptIds[i] == mConfig.imStartId && promptIds[i + 1] == mConfig.assistantRoleId)
        {
            mAssistantStart = i;
            break;
        }
    }
    if (mAssistantStart < 0)
    {
        return false;
    }
    // Trailing rows are counted from the end of the prompt, which is where the reply starts only
    // when the prompt ends in the assistant header.
    return mConfig.layout != Layout::kSegments || mAssistantStart + kAssistantPrefillRows - 1 == promptLength;
}

void TalkerTextFeed::observe(int32_t const* reply, int64_t count, bool final)
{
    ELLM_CHECK(count >= mObserved,
        "a reply observation went backwards (" + std::to_string(count) + " < " + std::to_string(mObserved) + ")");
    ELLM_CHECK(!mFinal || count == mObserved, "a final reply grew");
    for (int64_t i = mObserved; i < count; ++i)
    {
        if (mTextEnded)
        {
            break;
        }
        if (reply[i] == mConfig.imStartId)
        {
            mDiverged = true;
            mTextEnded = true;
        }
        else if (reply[i] == mConfig.imEndId)
        {
            mTextEnded = true;
        }
        else
        {
            ++mTextTokens;
        }
    }
    mObserved = count;
    mFinal = final;
}

int64_t TalkerTextFeed::availableTrailing() const
{
    return mPromptLength + mObserved - (mAssistantStart + kAssistantPrefillRows);
}

bool TalkerTextFeed::prefillReady() const
{
    if (mFinal)
    {
        return true;
    }
    if (mConfig.layout == Layout::kSegments)
    {
        return availableTrailing() >= 0;
    }
    return mTextEnded || mTextTokens >= mConfig.chunkTokens;
}

bool TalkerTextFeed::emptyReply() const
{
    return mConfig.layout == Layout::kSegments && mFinal && availableTrailing() < 0;
}

bool TalkerTextFeed::decodeReady(int32_t step) const
{
    int64_t const available = availableTrailing();
    int64_t const capacity = mConfig.trailingCapacity;
    return mFinal || available >= capacity || step < std::min(available, capacity);
}

std::optional<int32_t> TalkerTextFeed::trailingCount() const
{
    int64_t const available = availableTrailing();
    if (available >= mConfig.trailingCapacity)
    {
        return mConfig.trailingCapacity;
    }
    if (mFinal)
    {
        return static_cast<int32_t>(std::max<int64_t>(available, 0));
    }
    return std::nullopt;
}

int32_t TalkerTextFeed::trailingRowsAvailable() const
{
    return static_cast<int32_t>(std::clamp<int64_t>(availableTrailing(), 0, mConfig.trailingCapacity));
}

bool TalkerTextFeed::reprefillReady(int32_t call) const
{
    return textSettled() || mTextTokens >= static_cast<int64_t>(call + 1) * mConfig.chunkTokens;
}

} // namespace qwen3_omni
} // namespace rt
} // namespace trt_edgellm
