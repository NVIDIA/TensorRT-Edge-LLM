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

#include "common/logger.h"

#include <algorithm>
#include <cctype>
#include <string_view>

namespace trt_edgellm::safety::builder
{

inline bool validateRemoteAutoTuningConfig(std::string_view config) noexcept
{
    if (config.empty())
    {
        LOG_ERROR("Remote auto-tuning configuration is empty.");
        return false;
    }

    size_t const protocolEnd = config.find("://");
    if (protocolEnd == std::string_view::npos || protocolEnd == 0)
    {
        LOG_ERROR(
            "Invalid remote auto-tuning URI: expected protocol://username[:password]@hostname[:port]?[parameters].");
        return false;
    }
    if (!std::all_of(config.begin(), config.begin() + static_cast<std::ptrdiff_t>(protocolEnd), [](char ch) {
            auto const value = static_cast<unsigned char>(ch);
            return std::isalnum(value) != 0 || ch == '+' || ch == '-' || ch == '.';
        }))
    {
        LOG_ERROR("Remote auto-tuning protocol contains unsupported characters.");
        return false;
    }

    size_t const authorityBegin = protocolEnd + 3;
    size_t const authorityEnd = config.find_first_of("/?#", authorityBegin);
    std::string_view const authority = config.substr(authorityBegin, authorityEnd - authorityBegin);
    size_t const at = authority.rfind('@');
    if (at == std::string_view::npos || at == 0 || at + 1 == authority.size())
    {
        LOG_ERROR("Remote auto-tuning authority must contain a username and hostname.");
        return false;
    }
    return true;
}

//! An omitted URI selects local tuning for Safety proxy builds; the production Safety flow uses remote tuning.
inline bool validateSafetyAutoTuningConfig(std::string_view config) noexcept
{
    if (config.empty())
    {
        return true;
    }
    return validateRemoteAutoTuningConfig(config);
}

} // namespace trt_edgellm::safety::builder
