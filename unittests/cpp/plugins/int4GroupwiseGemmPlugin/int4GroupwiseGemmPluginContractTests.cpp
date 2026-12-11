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
 * The group-size contract of Int4GroupwiseGemmPluginV2, asserted at the plugin
 * boundary: multiples of 64, plus group 32 only when the CuTe DSL artifact
 * carries the _g32 variants.
 * The scales tensor (position 2) is the only input whose shape depends on the
 * group size, so each case pins every other position as accepted and varies
 * the expected verdict on that position alone.
 */

#include "testPluginLoader.h"

#include <NvInfer.h>
#include <gtest/gtest.h>

#include <array>
#include <memory>
#include <string>
#include <utility>

namespace trt_edgellm::plugins
{
namespace
{
using namespace nvinfer1;

constexpr char const* kV2Name{"Int4GroupwiseGemmPluginV2"};
constexpr char const* kPluginVersion{"1"};
constexpr char const* kPluginNamespace{""};
constexpr int32_t kGemmN{128};
constexpr int32_t kGemmK{256};
constexpr int32_t kNbInputs{3};
constexpr int32_t kNbOutputs{1};
constexpr int32_t kScalesPos{2};
constexpr int32_t kM{8};

int32_t divUp(int32_t a, int32_t b)
{
    return (a + b - 1) / b;
}

std::unique_ptr<IPluginV3> createGemmPlugin(IPluginRegistry& registry, char const* name, int32_t groupSize,
    TensorRTPhase phase = TensorRTPhase::kBUILD, int32_t gemmK = kGemmK)
{
    auto* creator = static_cast<IPluginCreatorV3One*>(registry.getCreator(name, kPluginVersion, kPluginNamespace));
    if (creator == nullptr)
    {
        return nullptr;
    }
    int32_t n = kGemmN;
    int32_t k = gemmK;
    int32_t gs = groupSize;
    std::array<PluginField, 3> const fields{PluginField("gemm_n", &n, PluginFieldType::kINT32, 1),
        PluginField("gemm_k", &k, PluginFieldType::kINT32, 1),
        PluginField("group_size", &gs, PluginFieldType::kINT32, 1)};
    PluginFieldCollection const fc{static_cast<int32_t>(fields.size()), fields.data()};
    return std::unique_ptr<IPluginV3>(creator->createPlugin("group_size_contract", &fc, phase));
}

void expectPositionsAcceptGroupSize(IPluginV3OneBuild* build, int32_t groupSize, bool groupSizeAccepted)
{
    std::array<DynamicPluginTensorDesc, kNbInputs + kNbOutputs> desc{};
    for (auto& tensor : desc)
    {
        tensor.desc.format = TensorFormat::kLINEAR;
    }
    desc[0].desc.type = desc[3].desc.type = nvinfer1::DataType::kHALF;
    desc[0].desc.dims = Dims{2, {kM, kGemmK}};
    desc[3].desc.dims = Dims{2, {kM, kGemmN}};
    desc[1].desc.type = nvinfer1::DataType::kINT8;
    desc[1].desc.dims = Dims{2, {divUp(kGemmN, 128) * divUp(kGemmK, 64) * 8, 512}};
    desc[kScalesPos].desc.type = nvinfer1::DataType::kHALF;
    desc[kScalesPos].desc.dims = Dims{2, {kGemmK / groupSize, kGemmN}};
    for (int32_t pos = 0; pos < kNbInputs + kNbOutputs; ++pos)
    {
        bool const expected = (pos == kScalesPos) ? groupSizeAccepted : true;
        EXPECT_EQ(build->supportsFormatCombination(pos, desc.data(), kNbInputs, kNbOutputs), expected)
            << "groupSize=" << groupSize << " position=" << pos;
    }
}

// Given an Int4GroupwiseGemmPluginV2 created for the build phase with a group size of 128, 64, 16 or 32,
// When TensorRT asks each input and output position whether it supports a scales tensor of [K / groupSize, N],
// Then every position other than the scales accepts, and the scales accept 128 and 64, reject 16, and accept 32
// only when the CuTe DSL artifact the plugin was built with carries the _g32 variants.
TEST(Int4GroupwiseGemmPluginV2Contract, GroupSizeGate)
{
    ASSERT_NE(test::loadPluginLibrary(), nullptr);
    auto& registry = *getPluginRegistry();
    {
        auto plugin = createGemmPlugin(registry, kV2Name, 128);
        ASSERT_NE(plugin, nullptr);
        auto* build = static_cast<IPluginV3OneBuild*>(plugin->getCapabilityInterface(PluginCapabilityType::kBUILD));
        ASSERT_NE(build, nullptr);
        expectPositionsAcceptGroupSize(build, 128, /*groupSizeAccepted=*/true);
    }
#ifdef CUTE_DSL_INT4_FP16_GEMM_ENABLED
    {
        auto plugin = createGemmPlugin(registry, kV2Name, 32);
        ASSERT_NE(plugin, nullptr);
        auto* build = static_cast<IPluginV3OneBuild*>(plugin->getCapabilityInterface(PluginCapabilityType::kBUILD));
        ASSERT_NE(build, nullptr);
#ifdef CUTE_DSL_INT4_FP16_GEMM_G32_ENABLED
        expectPositionsAcceptGroupSize(build, 32, /*groupSizeAccepted=*/true);
#else
        expectPositionsAcceptGroupSize(build, 32, /*groupSizeAccepted=*/false);
#endif
    }
    {
        auto plugin = createGemmPlugin(registry, kV2Name, 64);
        ASSERT_NE(plugin, nullptr);
        auto* build = static_cast<IPluginV3OneBuild*>(plugin->getCapabilityInterface(PluginCapabilityType::kBUILD));
        ASSERT_NE(build, nullptr);
        expectPositionsAcceptGroupSize(build, 64, /*groupSizeAccepted=*/true);
    }
    {
        auto plugin = createGemmPlugin(registry, kV2Name, 16);
        ASSERT_NE(plugin, nullptr);
        auto* build = static_cast<IPluginV3OneBuild*>(plugin->getCapabilityInterface(PluginCapabilityType::kBUILD));
        ASSERT_NE(build, nullptr);
        expectPositionsAcceptGroupSize(build, 16, /*groupSizeAccepted=*/false);
    }
#endif
}

#ifdef CUTE_DSL_INT4_FP16_GEMM_ENABLED
// Given Int4GroupwiseGemmPluginV2 fields from an engine with a group size of 128, 64, 32, or an unserved group size
// this process has not created before,
// When the creator rebuilds the plugin for the runtime phase, as engine deserialization does,
// Then it returns a plugin for every group size, logs an error naming the unserved group size, and logs it only once
// per process; group 32 is logged on the first run only when the CuTe DSL artifact of the loaded plugin library
// lacks the _g32 variants, and never again on a repeated run.
TEST(Int4GroupwiseGemmPluginV2Contract, RuntimeCreationReportsGroupSizesTheArtifactCannotServe)
{
    ASSERT_NE(test::loadPluginLibrary(), nullptr);
    auto& registry = *getPluginRegistry();
#ifdef CUTE_DSL_INT4_FP16_GEMM_G32_ENABLED
    bool constexpr kG32Served{true};
#else
    bool constexpr kG32Served{false};
#endif
    // The plugin keeps the logged group sizes for the life of the process, so under --gtest_repeat every run picks
    // an unserved group size (16 mod 64, never a multiple of 32) that earlier runs did not use.
    static int32_t sRun{0};
    int32_t const run = sRun++;
    int32_t const unserved = 16 + 64 * run;
    std::array<std::pair<int32_t, bool>, 4> const cases{
        {{128, false}, {64, false}, {unserved, true}, {32, !kG32Served && run == 0}}};
    auto createAndCapture = [&registry](int32_t groupSize) {
        testing::internal::CaptureStderr();
        auto plugin = createGemmPlugin(registry, kV2Name, groupSize, TensorRTPhase::kRUNTIME, 4 * groupSize);
        return std::make_pair(std::move(plugin), testing::internal::GetCapturedStderr());
    };
    for (auto const& [groupSize, logged] : cases)
    {
        auto const [plugin, log] = createAndCapture(groupSize);
        EXPECT_NE(plugin, nullptr) << "groupSize=" << groupSize;
        std::string const reason = "the engine uses group size " + std::to_string(groupSize) + ",";
        EXPECT_EQ(log.find(reason) != std::string::npos, logged)
            << "run=" << run << " groupSize=" << groupSize << " log: " << log;
    }
    auto const [again, repeatLog] = createAndCapture(unserved);
    EXPECT_NE(again, nullptr);
    EXPECT_EQ(repeatLog.find("the engine uses group size " + std::to_string(unserved) + ","), std::string::npos)
        << repeatLog;
}
#endif
} // namespace
} // namespace trt_edgellm::plugins
