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

#include "runtime/state/externalWeightManager.h"
#include "runtime/weight/refitWeights.h"
#include "scratchDir.h"
#include "substituteEngine.h"
#include "testUtils.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <fstream>
#include <type_traits>

using namespace trt_edgellm;
using namespace trt_edgellm::rt;
using Json = nlohmann::json;
using ::testing::HasSubstr;

namespace
{

//! Construct the minimal refit contract, without requiring a checkpoint.
Json weightlessConfig()
{
    return {{"weightless_engine", true},
        {"checkpoint_weight_bindings",
            Json::array({{{"engine_name", "linear.weights"}, {"destination", "refit"}, {"dtype", "F16"}}})}};
}

//! Capture a contract error; other exception types propagate and fail the test.
template <typename Fn>
std::string errorFrom(Fn&& fn)
{
    try
    {
        fn();
    }
    catch (std::runtime_error const& error)
    {
        return error.what();
    }
    return {};
}

TEST(WeightlessConfigTest, LegacyBindingsRemainInputs)
{
    // Given legacy input bindings, when validating, then no refit is requested.
    EXPECT_FALSE(validateWeightlessConfig(Json::object()));
    Json const config{{"checkpoint_weight_bindings", Json::array({{{"engine_name", "linear.weight"}}})}};
    EXPECT_FALSE(validateWeightlessConfig(config));
    EXPECT_FALSE(validateWeightlessConfig(Json{{"weightless_engine", false}}));
}

TEST(WeightlessConfigTest, MarkerAndRefitBindingsMustAppearTogether)
{
    // Given an incomplete contract, when validating, then the missing half is diagnosed.
    Json config = weightlessConfig();
    config.erase("weightless_engine");
    EXPECT_THAT(errorFrom([&] { validateWeightlessConfig(config); }), HasSubstr("present together"));
    config["weightless_engine"] = false;
    EXPECT_THAT(errorFrom([&] { validateWeightlessConfig(config); }), HasSubstr("present together"));
    config = weightlessConfig();
    config["checkpoint_weight_bindings"] = Json::array();
    EXPECT_THAT(errorFrom([&] { validateWeightlessConfig(config); }), HasSubstr("present together"));
}

TEST(WeightlessConfigTest, RejectsMalformedMetadata)
{
    // Given incompatible mode metadata, when validating, then it is rejected before loading.
    for (Json const& mode : std::vector<Json>{nullptr, 0, 1, "true", {{"version", 1}}})
    {
        SCOPED_TRACE(mode.dump());
        Json config = weightlessConfig();
        config["weightless_engine"] = mode;
        EXPECT_THAT(errorFrom([&] { validateWeightlessConfig(config); }), HasSubstr("must be a boolean"));
    }
}

TEST(WeightlessConfigTest, RejectsUnknownDestinations)
{
    // Given an unknown binding destination, when validating, then it cannot silently become an input.
    Json config = weightlessConfig();
    config["checkpoint_weight_bindings"][0]["destination"] = "refitt";
    EXPECT_THAT(
        errorFrom([&] { validateWeightlessConfig(config); }), HasSubstr("Unknown checkpoint weight destination"));
}

TEST(WeightlessConfigTest, RejectsUnsupportedRefitRoles)
{
    // Embeddings and plugin resources have lifetimes outside TensorRT refit.
    for (Json const& patch : std::vector<Json>{{{"role", "embedding"}}, {{"engine_name", "__embedding__"}},
             {{"plugin_resource_id", 0}}, {{"plugin_resource_kind", "weight"}}})
    {
        SCOPED_TRACE(patch.dump());
        Json config = weightlessConfig();
        config["checkpoint_weight_bindings"][0].update(patch);
        EXPECT_THAT(errorFrom([&] { validateWeightlessConfig(config); }), HasSubstr("cannot be refit weights"));
    }
}

TEST(WeightlessConfigTest, EnforcesBuildOptIn)
{
    // Given a valid weightless contract, when validating, then only an opted-in runtime accepts it.
#if defined(ENABLE_EXPERIMENTAL_WEIGHTLESS)
    EXPECT_TRUE(validateWeightlessConfig(weightlessConfig()));
#else
    EXPECT_THAT(errorFrom([] { validateWeightlessConfig(weightlessConfig()); }),
        HasSubstr("ENABLE_EXPERIMENTAL_WEIGHTLESS=ON"));
#endif
}

TEST(RefitWeightOwnershipTest, RequiresLoadBeforeTransfer)
{
    // Given a fresh manager, when transferring refit ownership, then an uninitialized load cannot escape.
    ExternalWeightManager manager;
    EXPECT_THAT(errorFrom([&] { manager.takeRefitWeights(); }), HasSubstr("before load"));
    static_assert(!std::is_copy_constructible_v<RefitWeightSet>);
    static_assert(std::is_move_constructible_v<RefitWeightSet>);
}

#if defined(ENABLE_EXPERIMENTAL_WEIGHTLESS)

struct GptqBindingCase
{
    std::string weightDestination;
    std::string permutationDestination;
    std::string source;
    bool sharedTarget;
};

class RefitCheckpointTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        CUDA_CHECK(cudaStreamCreateWithFlags(&mStream, cudaStreamNonBlocking));
        mDir = makeScratchDir("refitWeightsTests");
    }

    void TearDown() override
    {
        CUDA_CHECK(cudaStreamDestroy(mStream));
        std::filesystem::remove_all(mDir);
    }

    //! Write one aligned BF16 tensor reused by a refit matrix and a persistent embedding.
    Json writeCheckpoint()
    {
        std::vector<__nv_bfloat16> payload;
        for (float value : mValues)
        {
            payload.push_back(__float2bfloat16(value));
        }
        size_t const bytes = payload.size() * sizeof(payload[0]);
        Json const shape = Json::array({2, 2});
        Json const header{{"weight", {{"dtype", "BF16"}, {"shape", shape}, {"data_offsets", {0, bytes}}}}};
        std::string text = header.dump();
        text.resize((text.size() + 7) / 8 * 8, ' ');
        uint64_t const length = text.size();
        std::ofstream shard(mDir / "model.safetensors", std::ios::binary);
        shard.write(reinterpret_cast<char const*>(&length), sizeof(length));
        shard.write(text.data(), text.size());
        shard.write(reinterpret_cast<char const*>(payload.data()), bytes);
        shard.close();

        Json config = weightlessConfig();
        Json& refit = config["checkpoint_weight_bindings"][0];
        refit.update({{"shape", shape}, {"checkpoint_keys", {"weight"}}, {"source_layout", "checkpoint"}});
        Json embedding = refit;
        embedding.update({{"engine_name", "__embedding__"}, {"role", "embedding"}, {"destination", "input"}});
        config["checkpoint_weight_bindings"].push_back(embedding);
        Json const identity{{"dtype", "BF16"}, {"shape", shape}, {"bytes", bytes}, {"samples", Json::array()}};
        config["checkpoint_identity"]
            = {{"version", 1}, {"sources", {{"component", {{"tensors", {{"weight", identity}}}}}}}};
        return config;
    }

    //! Load through the production checkpoint reader, transforms and arena allocator.
    void load(ExternalWeightManager& manager, Json const& config, std::filesystem::path const& target = {})
    {
        std::filesystem::path const path = mDir / "config.json";
        std::ofstream(path) << config.dump();
        manager.load(mDir, path, mStream, mDir, target);
    }

    //! Read final FP16 values after startup has completed.
    std::vector<float> readValues(Tensor const& tensor)
    {
        std::vector<float> result;
        for (__half value : copyDeviceToHost<__half>(tensor))
        {
            result.push_back(__half2float(value));
        }
        return result;
    }

    static Json gptqHeader()
    {
        Json const header{{"qweight", {{"dtype", "I32"}, {"shape", {8, 4}}, {"data_offsets", {0, 128}}}},
            {"g_idx", {{"dtype", "I32"}, {"shape", {64}}, {"data_offsets", {128, 384}}}}};
        return header;
    }

    static void writeGptqShard(std::filesystem::path const& directory, int32_t packedValue)
    {
        std::vector<int32_t> payload(32, packedValue);
        for (int32_t k = 0; k < 64; ++k)
        {
            payload.push_back(k % 2);
        }
        std::string text = gptqHeader().dump();
        text.resize((text.size() + 7) / 8 * 8, ' ');
        uint64_t const length = text.size();
        std::filesystem::create_directories(directory);
        std::ofstream shard(directory / "model.safetensors", std::ios::binary);
        shard.write(reinterpret_cast<char const*>(&length), sizeof(length));
        shard.write(text.data(), text.size());
        shard.write(reinterpret_cast<char const*>(payload.data()), payload.size() * sizeof(int32_t));
    }

    static Json gptqConfig(GptqBindingCase const& bindingCase)
    {
        Json const header = gptqHeader();
        Json qweight{{"engine_name", "linear.weights"}, {"destination", "refit"}, {"dtype", "I8"}, {"shape", {2, 64}},
            {"checkpoint_keys", {"qweight", "unused_zero", "g_idx"}}, {"assemble", "gptq_ffn_qweight"},
            {"int4_gemm_plugin_version", 1}, {"activation_permutation_engine_name", "permutation"}};
        Json permutation{{"engine_name", "permutation"}, {"dtype", "I32"}, {"shape", {64}},
            {"checkpoint_keys", {"g_idx"}}, {"assemble", "gptq_activation_permutation"}, {"group_size", 32}};
        Json identities = Json::object();
        for (auto const& [name, tensor] : header.items())
        {
            identities[name] = {{"dtype", tensor.at("dtype")}, {"shape", tensor.at("shape")},
                {"bytes", tensor.at("data_offsets")[1].get<int>() - tensor.at("data_offsets")[0].get<int>()},
                {"samples", Json::array()}};
        }
        qweight["destination"] = bindingCase.weightDestination;
        permutation["destination"] = bindingCase.permutationDestination;
        qweight["checkpoint_source"] = bindingCase.source;
        permutation["checkpoint_source"] = bindingCase.source;
        Json const config{{"weightless_engine", true},
            {"checkpoint_weight_bindings", Json::array({qweight, permutation})},
            {"checkpoint_identity",
                {{"version", 1},
                    {"sources", {{"component", {{"tensors", identities}}}, {"target", {{"tensors", identities}}}}}}}};
        return config;
    }

    static std::vector<int8_t> expectedGptqWeights(GptqBindingCase const& bindingCase)
    {
        std::vector<int8_t> expected(128);
        for (size_t i = 0; i < expected.size(); ++i)
        {
            // Stable grouping separates even and odd source nibbles in the packed 64-column tile.
            expected[i]
                = (i % 32 < 16 ? 0 : 0x11) + (bindingCase.source == "target" && !bindingCase.sharedTarget ? 0x22 : 0);
        }
        return expected;
    }

    static std::vector<int32_t> expectedGptqPermutation()
    {
        std::vector<int32_t> expectedPermutation;
        for (int32_t group = 0; group < 2; ++group)
        {
            for (int32_t k = group; k < 64; k += 2)
            {
                expectedPermutation.push_back(k);
            }
        }
        return expectedPermutation;
    }

    static void readPersistentGptqWeights(ExternalWeightManager& manager, std::vector<int8_t>& values)
    {
        ::testing::NiceMock<substitute_engine::MockEngineExecutor> executor;
        ON_CALL(executor, hasIOTensor(::testing::StrEq("linear.weights"))).WillByDefault(::testing::Return(true));
        ON_CALL(executor, getBindingDataType(::testing::StrEq("linear.weights")))
            .WillByDefault(::testing::Return(trt_edgellm::DataType::kINT8));
        ON_CALL(executor, declaredShape(::testing::StrEq("linear.weights")))
            .WillByDefault(::testing::Return(std::optional<Coords>{Coords{2, 64}}));
        manager.validateAgainstEngine(executor, "GPTQ fixture");
        TensorMap map;
        manager.registerTensorMapEntries(map);
        ASSERT_NE(map.get("linear.weights"), nullptr);
        values = copyDeviceToHost<int8_t>(*map.get("linear.weights"));
    }

    std::unique_ptr<RefitWeightSet> detachGptqSource(
        GptqBindingCase const& bindingCase, std::vector<int8_t>& persistentValues)
    {
        ExternalWeightManager manager;
        load(manager, gptqConfig(bindingCase), bindingCase.sharedTarget ? mDir : mDir / "target");
        auto refit = manager.takeRefitWeights();
        if (bindingCase.weightDestination == "input")
        {
            readPersistentGptqWeights(manager, persistentValues);
        }
        return refit;
    }

    static std::vector<Tensor> makeGptqBatchViews(RefitWeightSet const& refit, Tensor& staging)
    {
        std::vector<Tensor> batch;
        for (size_t i = 0; i < refit.weights.size(); ++i)
        {
            auto const& weight = refit.weights[i];
            batch.emplace_back(static_cast<uint8_t*>(staging.rawPointer()) + i * 256, weight.shape, DeviceType::kGPU,
                weight.dtype, weight.name);
        }
        return batch;
    }

    cudaStream_t mStream{};
    std::filesystem::path mDir;
    std::vector<float> const mValues{1.0F, -2.0F, 0.5F, 4.0F};
};

TEST_F(RefitCheckpointTest, MovesDeferredSourceAndKeepsEmbeddingAlive)
{
    // Given tied checkpoint data, when moving and releasing refit ownership, then the embedding remains valid.
    ExternalWeightManager original;
    load(original, writeCheckpoint());
    ExternalWeightManager moved(std::move(original));
    ExternalWeightManager manager;
    manager = std::move(moved);
    EXPECT_EQ(manager.size(), 0U);
    auto embedding = manager.takeEmbedding();
    ASSERT_TRUE(embedding.has_value());
    auto refit = manager.takeRefitWeights();
    ASSERT_NE(refit, nullptr);
    ASSERT_EQ(refit->weights.size(), 1U);
    EXPECT_EQ(refit->weights[0].name, "linear.weights");
    Tensor staging(Coords{2, 2}, DeviceType::kGPU, trt_edgellm::DataType::kHALF);
    std::vector<Tensor> batch;
    batch.emplace_back(
        staging.rawPointer(), Coords{2, 2}, DeviceType::kGPU, trt_edgellm::DataType::kHALF, "linear.weights");
    refit->materialize(batch, mStream);
    EXPECT_NE(batch[0].rawPointer(), embedding->rawPointer());
    EXPECT_EQ(readValues(batch[0]), mValues);
    EXPECT_THAT(errorFrom([&] { manager.takeRefitWeights(); }), HasSubstr("more than once"));
    EXPECT_THAT(errorFrom([&] { original.takeRefitWeights(); }), HasSubstr("before load"));
    EXPECT_THAT(errorFrom([&] { moved.takeRefitWeights(); }), HasSubstr("before load"));
    refit.reset();
    EXPECT_EQ(readValues(*embedding), mValues);
}

TEST_F(RefitCheckpointTest, RejectsCrossLifetimeAlias)
{
    // Given an embedding alias into the temporary arena, when loading, then no dangling persistent view is published.
    Json config = writeCheckpoint();
    config["checkpoint_weight_bindings"][1]["storage_alias_of"] = "linear.weights";
    ExternalWeightManager manager;
    EXPECT_THAT(errorFrom([&] { load(manager, config); }), HasSubstr("alias"));
    EXPECT_THAT(errorFrom([&] { manager.takeRefitWeights(); }), HasSubstr("before load"));
}

TEST_F(RefitCheckpointTest, MaterializesDependentWeightsAfterOwnershipTransfer)
{
    // Given checkpoint weights with refit dependencies and persistent storage, when materializing a batch after
    // ownership transfer, then the transformed weights use valid prerequisite values.
    writeGptqShard(mDir, 0x10101010);
    writeGptqShard(mDir / "target", 0x32323232);
    for (auto const& bindingCase :
        {GptqBindingCase{"refit", "input", "component", false}, GptqBindingCase{"refit", "refit", "component", false},
            GptqBindingCase{"refit", "refit", "target", false}, GptqBindingCase{"input", "refit", "target", true}})
    {
        SCOPED_TRACE(bindingCase.weightDestination + "/" + bindingCase.permutationDestination + "/" + bindingCase.source
            + (bindingCase.sharedTarget ? "/shared" : ""));
        std::vector<int8_t> persistentValues;
        auto refit = detachGptqSource(bindingCase, persistentValues);
        Tensor staging(Coords{512}, DeviceType::kGPU, trt_edgellm::DataType::kUINT8);
        CUDA_CHECK(cudaMemsetAsync(staging.rawPointer(), 0, 512, mStream));
        auto batch = makeGptqBatchViews(*refit, staging);
        refit->materialize(batch, mStream);

        auto const expected = expectedGptqWeights(bindingCase);
        if (bindingCase.weightDestination == "refit")
        {
            EXPECT_EQ(copyDeviceToHost<int8_t>(batch[0]), expected);
        }
        else
        {
            EXPECT_EQ(persistentValues, expected);
            EXPECT_EQ(copyDeviceToHost<int32_t>(batch[0]), expectedGptqPermutation());
        }
    }
}

#endif

} // namespace
