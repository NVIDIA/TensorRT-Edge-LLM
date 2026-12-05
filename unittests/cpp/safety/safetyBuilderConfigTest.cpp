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

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "builder/safety/safetyBuilderConfig.h"
#include "builder/safety/remoteAutoTuningUtils.h"

#include <gtest/gtest.h>

#include <string>

using namespace trt_edgellm;

TEST(RemoteAutoTuningConfigTest, AcceptsTensorRTSshForm)
{
    // Given a complete TensorRT SSH URI, when validated, then it is accepted without an error.
    EXPECT_TRUE(safety::builder::validateRemoteAutoTuningConfig(
        "ssh://user@10.0.0.1:22?remote_exec_path=/opt/trt/bin&remote_lib_path=/opt/trt/lib"));
}

TEST(RemoteAutoTuningConfigTest, OmittedUriSelectsLocalTuningForSafetyProxy)
{
    // Given omitted, invalid and valid URIs, when validated, then only the invalid nonempty URI fails.
    EXPECT_TRUE(safety::builder::validateSafetyAutoTuningConfig(""));
    EXPECT_FALSE(safety::builder::validateSafetyAutoTuningConfig("not-a-remote-uri"));
    EXPECT_TRUE(safety::builder::validateSafetyAutoTuningConfig("ssh://user@host"));
}

TEST(SafetyBuilderConfigTest, MetadataRecordsTuningMethodWithoutClassifyingTarget)
{
    // Given local and remote builds, when serialized, then metadata records tuning mode without a proxy label.
    safety::builder::SafetyVisualBuilderConfig visualConfig;
    safety::builder::SafetyLLMBuilderConfig llmConfig;
    for (std::string const uri : {"", "ssh://user@host"})
    {
        visualConfig.remoteAutoTuningConfig = uri;
        llmConfig.remoteAutoTuningConfig = uri;
        for (auto const& json : {visualConfig.toJson(), llmConfig.toJson()})
        {
            EXPECT_EQ(json.at("remote_auto_tuning"), !uri.empty());
            EXPECT_EQ(json.at("engine_capability"), "safety");
            EXPECT_FALSE(json.contains("safety_proxy"));
        }
    }
}

TEST(RemoteAutoTuningConfigTest, RejectsMissingProtocolOrAuthorityParts)
{
    // Given empty or incomplete SSH URIs, when validated for remote tuning, then they are rejected.
    EXPECT_FALSE(safety::builder::validateRemoteAutoTuningConfig(""));
    EXPECT_FALSE(safety::builder::validateRemoteAutoTuningConfig("user@host"));
    EXPECT_FALSE(safety::builder::validateRemoteAutoTuningConfig("ssh://host"));
}

TEST(SafetyBuilderConfigTest, SerializedMetadataDoesNotContainRemoteCredentialsOrPluginPath)
{
    // Given sensitive builder inputs, when serialized, then neither credentials nor the plugin path are exposed.
    safety::builder::SafetyLLMBuilderConfig config;
    config.remoteAutoTuningConfig = "ssh://user:password@host/path";
    config.safetyPluginLibrary = "/secret/location/libplugin.so";
    config.profiles.push_back({1, 128, 4096, 256});

    safety::builder::Json const json = config.toJson();
    EXPECT_EQ(json.at("engine_capability"), "safety");
    EXPECT_TRUE(json.at("remote_auto_tuning"));
    EXPECT_FALSE(json.contains("remote_auto_tuning_config"));
    EXPECT_FALSE(json.contains("safety_plugin_library"));
    EXPECT_EQ(json.dump().find("password"), std::string::npos);
    EXPECT_EQ(json.dump().find("secret/location"), std::string::npos);
}
