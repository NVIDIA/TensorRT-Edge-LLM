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

#include <cstdint>
#include <optional>

namespace trt_edgellm
{
namespace rt
{
namespace qwen3_omni
{

/*!
 * @brief Decides when the talker holds enough of a streamed reply for its next step.
 *
 * Each decision waits until the rows the talker would build are the rows the non-streaming path
 * builds from the whole reply, so streaming changes when a frame is computed, never what it is.
 * "Not published yet" is never read as "the reply ended"; only a final observation says that.
 */
class TalkerTextFeed
{
public:
    enum class Layout : uint8_t
    {
        kSegments, //!< The prefill takes the first reply token; each decode step adds one trailing row.
        kChunked,  //!< Reply text enters in fixed chunks, through the prefill and each re-prefill.
    };

    struct Config
    {
        Layout layout{Layout::kSegments};
        int32_t imStartId{-1};
        int32_t assistantRoleId{-1};
        int32_t imEndId{-1};
        int32_t trailingCapacity{0}; //!< Segments: trailing rows that fit before tts_eos.
        int32_t chunkTokens{0};      //!< Chunked: reply tokens per call.
    };

    explicit TalkerTextFeed(Config const& config);

    //! Per request. False when the prompt has no assistant turn for the reply to extend, or, for
    //! segments, when that turn's header does not end the prompt.
    bool start(int32_t const* promptIds, int64_t promptLength);

    //! The reply published so far, a prefix of every later observation. final: nothing follows.
    void observe(int32_t const* reply, int64_t count, bool final);

    bool prefillReady() const;

    //! The reply ended before the token the prefill needs, so there is nothing to speak.
    bool emptyReply() const;

    //! Segments: decode step `step` has its trailing row, or the trailing count is settled.
    bool decodeReady(int32_t step) const;

    //! Segments: trailing rows ahead of tts_eos, once settled.
    std::optional<int32_t> trailingCount() const;

    //! Segments: trailing rows the published reply covers, at most the trailing capacity.
    int32_t trailingRowsAvailable() const;

    //! Chunked: re-prefill `call` (the first is 1) has its chunk, or the text is settled.
    bool reprefillReady(int32_t call) const;

    //! Chunked: reply tokens ahead of the first im_end seen so far.
    int64_t textTokens() const noexcept
    {
        return mTextTokens;
    }

    //! Chunked: textTokens() will not grow.
    bool textSettled() const noexcept
    {
        return mFinal || mTextEnded;
    }

    //! The reply generated an <|im_start|> before its text settled, which the non-streaming path
    //! would split into another segment. The caller must fail rather than speak something else.
    bool diverged() const noexcept
    {
        return mDiverged;
    }

private:
    //! Segments: trailing rows the published reply already covers.
    int64_t availableTrailing() const;

    Config mConfig;
    int64_t mPromptLength{0};
    int64_t mAssistantStart{-1};
    int64_t mObserved{0};
    int64_t mTextTokens{0};
    bool mFinal{false};
    bool mTextEnded{false};
    bool mDiverged{false};
};

} // namespace qwen3_omni
} // namespace rt
} // namespace trt_edgellm
