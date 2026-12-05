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

#include "multimodal/qwen3_omni/talkerRunner.h"

#include <gtest/gtest.h>

#include <string>
#include <vector>

using trt_edgellm::rt::qwen3_omni::TalkerRunner;

namespace
{

using Layout = TalkerRunner::PrefillBuilder;

//! Every style field a request may carry, and one no layout knows.
std::vector<std::string> const kFields{"system_instruct", "system_instruct_ids", "instruct", "instruct_ids", "ref_text",
    "ref_text_ids", "assistant_instruct", "language", "talker_language", "speaker"};

std::vector<std::string> fieldsRead(Layout layout)
{
    std::vector<std::string> read;
    for (auto const& field : kFields)
    {
        if (TalkerRunner::readsStyleField(layout, field))
        {
            read.push_back(field);
        }
    }
    return read;
}

} // namespace

// Given each prefill layout,
// When it is asked about every style field,
// Then the chunked layout reads the system instruction in both forms, the assistant instruction name and the talker
// language; the tts layout the instruction and the reference transcript in both forms and the language; and the
// segments layout none of them.
TEST(TalkerStyleFields, EachLayoutReadsOnlyItsOwnFields)
{
    EXPECT_EQ(fieldsRead(Layout::kChunked),
        (std::vector<std::string>{"system_instruct", "system_instruct_ids", "assistant_instruct", "talker_language"}));
    EXPECT_EQ(fieldsRead(Layout::kTts),
        (std::vector<std::string>{"instruct", "instruct_ids", "ref_text", "ref_text_ids", "language"}));
    EXPECT_TRUE(fieldsRead(Layout::kSegments).empty());
}
