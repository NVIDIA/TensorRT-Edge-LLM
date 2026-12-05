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

//! W2A16MoePlugin: a TensorRT build/serialize/deserialize/run round trip.

#if defined(CUTE_DSL_W2A16_MOE_ENABLED)

#include "common/cudaUtils.h"
#include "common/logger.h"
#include "common/trtInterop.h"
#include "kernels/moe/w2a16_cutedsl/cuteDslW2A16MoeRunner.h"
#include "testPluginLoader.h"

#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <cuda_bf16.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace trt_edgellm::plugins
{
namespace
{

using namespace nvinfer1;
// Plugin I/O descriptors use TensorRT types, not trt_edgellm::DataType.
using nvinfer1::DataType;

constexpr char const* kName{"W2A16MoePlugin"};
constexpr char const* kVersion{"1"};
constexpr uint32_t kFixtureMagic = 0x57324131;

IPluginCreatorV3One* getCreator()
{
    if (test::loadPluginLibrary() == nullptr)
    {
        return nullptr;
    }
    auto* creator = getPluginRegistry()->getCreator(kName, kVersion, "");
    return creator == nullptr ? nullptr : static_cast<IPluginCreatorV3One*>(creator);
}

struct Fields
{
    int32_t experts{240};
    int32_t inter{1536};
    std::vector<PluginField> list;
    PluginFieldCollection collection{};

    Fields()
    {
        list.emplace_back("num_experts", &experts, PluginFieldType::kINT32, 1);
        list.emplace_back("moe_inter_size", &inter, PluginFieldType::kINT32, 1);
        collection = {static_cast<int32_t>(list.size()), list.data()};
    }
};

class W2A16MoePluginTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        if (getCreator() == nullptr
            || !CuteDslW2A16MoeRunner::canImplement(1, 240, 1536, getSMVersion(), getDeviceMultiProcessorCount()))
        {
            GTEST_SKIP() << "W2A16MoePlugin creator or W2A16 kernel unavailable";
        }
    }
};

} // namespace

namespace
{
template <typename T>
std::vector<T> readVector(std::ifstream& file, size_t count)
{
    std::vector<T> values(count);
    file.read(reinterpret_cast<char*>(values.data()), count * sizeof(T));
    if (!file)
    {
        throw std::runtime_error("Truncated W2A16 fixture");
    }
    return values;
}

std::ifstream openFixture(std::filesystem::path const& path, uint32_t experts, uint32_t inter, uint32_t tokens)
{
    std::ifstream file(path, std::ios::binary);
    std::array<uint32_t, 4> header{};
    file.read(reinterpret_cast<char*>(header.data()), sizeof(header));
    if (!file || header != std::array<uint32_t, 4>{kFixtureMagic, experts, inter, tokens})
    {
        throw std::runtime_error("Missing or incompatible W2A16 fixture: " + path.string());
    }
    return file;
}

struct DeviceBuffer
{
    void* ptr{};
    explicit DeviceBuffer(size_t bytes)
    {
        CUDA_CHECK(cudaMalloc(&ptr, bytes));
    }
    template <typename T>
    explicit DeviceBuffer(std::vector<T> const& host)
        : DeviceBuffer(host.size() * sizeof(T))
    {
        CUDA_CHECK(cudaMemcpy(ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~DeviceBuffer()
    {
        cudaFree(ptr);
    }
    DeviceBuffer(DeviceBuffer const&) = delete;
    DeviceBuffer& operator=(DeviceBuffer const&) = delete;
};

int32_t constexpr kE = 240;
int32_t constexpr kHidden = CuteDslW2A16MoeRunner::kHiddenSize;
int32_t constexpr kTopK = CuteDslW2A16MoeRunner::kTopK;
//! Bytes of the IQ2_XXS pair-selector table input.
int32_t constexpr kSelectorTableBytes = 2048;
int32_t constexpr kI = 1536;
int64_t constexpr kQWords = int64_t{kE} * kI * kHidden / 16;
int64_t constexpr kSWords = int64_t{kE} * kI * kHidden / 512;

struct Engine
{
    std::unique_ptr<IRuntime> runtime;
    std::unique_ptr<ICudaEngine> engine;
};

//! Builds, serializes and deserializes a single W2A16MoePlugin node (E=240, I=1536) with token profile
//! [1, optTokens, maxTokens]; engine is null on failure.
Engine buildEngine(int32_t optTokens, int32_t maxTokens)
{
    Engine result;
    auto builder = std::unique_ptr<IBuilder>(createInferBuilder(TrtLogger::instance()));
    auto network = std::unique_ptr<INetworkDefinition>(
        builder->createNetworkV2(1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kSTRONGLY_TYPED)));
    auto config = std::unique_ptr<IBuilderConfig>(builder->createBuilderConfig());
    if (!builder || !network || !config)
    {
        return result;
    }
    std::array<ITensor*, 9> inputs{network->addInput("x", DataType::kBF16, Dims2{-1, kHidden}),
        network->addInput("q1", DataType::kINT32, Dims{1, {kQWords}}),
        network->addInput("q2", DataType::kINT32, Dims{1, {kQWords}}),
        network->addInput("s1", DataType::kINT32, Dims{1, {kSWords}}),
        network->addInput("s2", DataType::kINT32, Dims{1, {kSWords}}),
        network->addInput("unit", DataType::kFLOAT, Dims{1, {kE}}),
        network->addInput("lut", DataType::kINT8, Dims{1, {kSelectorTableBytes}}),
        network->addInput("ids", DataType::kINT32, Dims2{-1, kTopK}),
        network->addInput("weights", DataType::kFLOAT, Dims2{-1, kTopK})};
    Fields onnx;
    std::unique_ptr<IPluginV3> plugin(getCreator()->createPlugin("moe", &onnx.collection, TensorRTPhase::kBUILD));
    if (plugin == nullptr)
    {
        return result;
    }
    auto* layer = network->addPluginV3(inputs.data(), static_cast<int32_t>(inputs.size()), nullptr, 0, *plugin);
    if (layer == nullptr)
    {
        return result;
    }
    layer->getOutput(0)->setName("y");
    network->markOutput(*layer->getOutput(0));
    auto* profile = builder->createOptimizationProfile();
    for (char const* name : {"x", "ids", "weights"})
    {
        int64_t const width = std::strcmp(name, "x") == 0 ? kHidden : kTopK;
        profile->setDimensions(name, OptProfileSelector::kMIN, Dims2{1, width});
        profile->setDimensions(name, OptProfileSelector::kOPT, Dims2{optTokens, width});
        profile->setDimensions(name, OptProfileSelector::kMAX, Dims2{maxTokens, width});
    }
    config->addOptimizationProfile(profile);
    auto plan = std::unique_ptr<IHostMemory>(builder->buildSerializedNetwork(*network, *config));
    if (plan == nullptr)
    {
        return result;
    }
    result.runtime.reset(createInferRuntime(TrtLogger::instance()));
    result.engine.reset(result.runtime->deserializeCudaEngine(plan->data(), plan->size()));
    return result;
}
} // namespace

// Given an engine built from a W2A16MoePlugin node (Bolt layer 3, E=240, I=1536, 1-16 tokens) and serialized,
// When it is deserialized and run for 1, 8 and 12 tokens with checkpoint fixtures through the workspace TensorRT
// reserved,
// Then each output matches the independent checkpoint oracle.
TEST_F(W2A16MoePluginTest, EngineRoundTripMatchesOracle)
{
    char const* root = std::getenv("EDGE_LLM_W2A16_PER_LAYER_TEST_DATA");
    if (root == nullptr)
    {
        GTEST_SKIP() << "Set EDGE_LLM_W2A16_PER_LAYER_TEST_DATA to per-layer checkpoint fixtures";
    }
    auto const dir = std::filesystem::path(root) / "layer3";
    auto const built = buildEngine(8, 16);
    ASSERT_NE(built.engine, nullptr);
    auto const& engine = built.engine;
    auto context = std::unique_ptr<IExecutionContext>(engine->createExecutionContext());
    ASSERT_NE(context, nullptr);

    auto weightsFile = openFixture(dir / "weights.bin", kE, kI, 0);
    DeviceBuffer q1(readVector<int32_t>(weightsFile, kQWords));
    DeviceBuffer s1(readVector<int32_t>(weightsFile, kSWords));
    DeviceBuffer q2(readVector<int32_t>(weightsFile, kQWords));
    DeviceBuffer s2(readVector<int32_t>(weightsFile, kSWords));
    DeviceBuffer lut(readVector<int8_t>(weightsFile, 2048));
    DeviceBuffer unit(readVector<float>(weightsFile, kE));
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (int32_t const tokens : {1, 8, 12})
    {
        auto file = openFixture(dir / ("m" + std::to_string(tokens) + "_hot.bin"), kE, kI, tokens);
        DeviceBuffer x(readVector<__nv_bfloat16>(file, int64_t{tokens} * 1024));
        DeviceBuffer ids(readVector<int32_t>(file, int64_t{tokens} * 9));
        DeviceBuffer routing(readVector<float>(file, int64_t{tokens} * 9));
        auto const expected = readVector<__nv_bfloat16>(file, int64_t{tokens} * 1024);
        DeviceBuffer y(int64_t{tokens} * 1024 * sizeof(__nv_bfloat16));
        CUDA_CHECK(cudaMemset(y.ptr, 0xff, int64_t{tokens} * 1024 * sizeof(__nv_bfloat16)));
        ASSERT_TRUE(context->setInputShape("x", Dims2{tokens, 1024}));
        ASSERT_TRUE(context->setInputShape("ids", Dims2{tokens, 9}));
        ASSERT_TRUE(context->setInputShape("weights", Dims2{tokens, 9}));
        for (auto const& [name, buffer] : std::vector<std::pair<char const*, void*>>{{"x", x.ptr}, {"q1", q1.ptr},
                 {"q2", q2.ptr}, {"s1", s1.ptr}, {"s2", s2.ptr}, {"unit", unit.ptr}, {"lut", lut.ptr}, {"ids", ids.ptr},
                 {"weights", routing.ptr}, {"y", y.ptr}})
        {
            ASSERT_TRUE(context->setTensorAddress(name, buffer));
        }
        ASSERT_TRUE(context->enqueueV3(stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> actual(int64_t{tokens} * 1024);
        CUDA_CHECK(cudaMemcpy(actual.data(), y.ptr, actual.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        double diff = 0, norm = 0;
        for (size_t i = 0; i < actual.size(); ++i)
        {
            double const a = __bfloat162float(actual[i]);
            double const b = __bfloat162float(expected[i]);
            diff += (a - b) * (a - b);
            norm += b * b;
        }
        EXPECT_LE(std::sqrt(diff / norm), 0.01) << "tokens=" << tokens;
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}

// Given an engine whose token profile exceeds the runner's 8192-token limit (E=240, I=1536, synthetic weights),
// When 8200 tokens run in one enqueue and the same rows run as 8192 and 8 tokens in two enqueues,
// Then the outputs match, because the plugin runs long prompts as independent runner chunks. The fused prefill
// kernel's split-K reduction is not bitwise reproducible between identical launches, so the check is relative L2.
TEST_F(W2A16MoePluginTest, LongPromptRunsAsChunks)
{
    int32_t constexpr kHead = CuteDslW2A16MoeRunner::kMaxNumTokens;
    int32_t constexpr kTokens = kHead + 8;
    auto const built = buildEngine(kTokens, kTokens);
    ASSERT_NE(built.engine, nullptr);
    auto context = std::unique_ptr<IExecutionContext>(built.engine->createExecutionContext());
    ASSERT_NE(context, nullptr);

    std::mt19937 rng(7);
    std::vector<int32_t> payload(kQWords);
    for (auto& word : payload)
    {
        word = static_cast<int32_t>(rng());
    }
    DeviceBuffer q1(payload);
    DeviceBuffer q2(payload);
    // Two FP16 2^-10 bases per word keep ReLU^2 outputs well inside BF16 range.
    DeviceBuffer s1(std::vector<int32_t>(kSWords, 0x14001400));
    DeviceBuffer s2(std::vector<int32_t>(kSWords, 0x14001400));
    // Every pair-selector entry decodes to magnitude code 0 (lo=0, hi=0); the random payload still drives the signs
    // and sub-block scales.
    DeviceBuffer lut(std::vector<int16_t>(kSelectorTableBytes / sizeof(int16_t), 0x1010));
    DeviceBuffer unit(std::vector<float>(kE, 1.0F));
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    std::vector<__nv_bfloat16> hostX(int64_t{kTokens} * kHidden);
    for (auto& value : hostX)
    {
        value = __float2bfloat16(uniform(rng));
    }
    std::vector<int32_t> hostIds(int64_t{kTokens} * kTopK);
    std::vector<float> hostRouting(hostIds.size());
    std::vector<int32_t> experts(kE);
    std::iota(experts.begin(), experts.end(), 0);
    for (int32_t token = 0; token < kTokens; ++token)
    {
        std::shuffle(experts.begin(), experts.end(), rng);
        for (int32_t k = 0; k < kTopK; ++k)
        {
            hostIds.at(int64_t{token} * kTopK + k) = experts.at(k);
            hostRouting.at(int64_t{token} * kTopK + k) = 0.05F + 0.1F * (uniform(rng) + 1.0F);
        }
    }
    DeviceBuffer x(hostX);
    DeviceBuffer ids(hostIds);
    DeviceBuffer routing(hostRouting);
    size_t const outputBytes = int64_t{kTokens} * kHidden * sizeof(__nv_bfloat16);
    DeviceBuffer whole(outputBytes);
    DeviceBuffer split(outputBytes);
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    auto run = [&](int32_t first, int32_t tokens, void* output) {
        auto const* xRows = static_cast<__nv_bfloat16 const*>(x.ptr) + int64_t{first} * kHidden;
        auto const* idRows = static_cast<int32_t const*>(ids.ptr) + int64_t{first} * kTopK;
        auto const* weightRows = static_cast<float const*>(routing.ptr) + int64_t{first} * kTopK;
        auto* yRows = static_cast<__nv_bfloat16*>(output) + int64_t{first} * kHidden;
        ASSERT_TRUE(context->setInputShape("x", Dims2{tokens, kHidden}));
        ASSERT_TRUE(context->setInputShape("ids", Dims2{tokens, kTopK}));
        ASSERT_TRUE(context->setInputShape("weights", Dims2{tokens, kTopK}));
        for (auto const& [name, buffer] : std::vector<std::pair<char const*, void const*>>{{"x", xRows}, {"q1", q1.ptr},
                 {"q2", q2.ptr}, {"s1", s1.ptr}, {"s2", s2.ptr}, {"unit", unit.ptr}, {"lut", lut.ptr}, {"ids", idRows},
                 {"weights", weightRows}})
        {
            ASSERT_TRUE(context->setInputTensorAddress(name, buffer));
        }
        ASSERT_TRUE(context->setTensorAddress("y", yRows));
        ASSERT_TRUE(context->enqueueV3(stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    };
    run(0, kTokens, whole.ptr);
    run(0, kHead, split.ptr);
    run(kHead, kTokens - kHead, split.ptr);

    std::vector<uint16_t> wholeHost(outputBytes / sizeof(uint16_t));
    std::vector<uint16_t> splitHost(wholeHost.size());
    CUDA_CHECK(cudaMemcpy(wholeHost.data(), whole.ptr, outputBytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(splitHost.data(), split.ptr, outputBytes, cudaMemcpyDeviceToHost));
    auto const toFloat = [](uint16_t bits) {
        __nv_bfloat16_raw raw{};
        raw.x = bits;
        return static_cast<double>(__bfloat162float(__nv_bfloat16(raw)));
    };
    double diff = 0, norm = 0;
    for (size_t i = 0; i < wholeHost.size(); ++i)
    {
        double const a = toFloat(wholeHost.at(i));
        double const b = toFloat(splitHost.at(i));
        diff += (a - b) * (a - b);
        norm += b * b;
    }
    ASSERT_TRUE(std::isfinite(diff) && norm > 0) << "diff=" << diff << " norm=" << norm;
    EXPECT_LE(std::sqrt(diff / norm), 1e-3);
    CUDA_CHECK(cudaStreamDestroy(stream));
}

} // namespace trt_edgellm::plugins

#endif // CUTE_DSL_W2A16_MOE_ENABLED
