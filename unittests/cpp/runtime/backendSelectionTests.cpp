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
// A non-TensorRT backend selected by name: backend.json in the engine directory names "test_fake", and the production
// executor factory returns the executor that backend's factory creates. The runtime around it is the production one.

#include "fakeEngineExecutor.h"

#include "backends/builtinBackends.h"
#include "runtime/llmInferenceRuntime.h"

#include <fstream>
#include <gmock/gmock.h>
#include <nlohmann/json.hpp>

using namespace trt_edgellm;
using namespace substitute_engine;

namespace
{

constexpr char kTestFakeBackend[] = "test_fake";
//! test_fake asking for no execution context memory.
constexpr char kTestFakeBackendWithoutScratch[] = "test_fake_without_scratch";

class FakeEngineWithoutScratch final : public FakeEngineExecutor
{
public:
    using FakeEngineExecutor::FakeEngineExecutor;

    int64_t getRequiredContextMemorySize() const override
    {
        return 0;
    }
};

//! Reads the layer topology from the engine directory's config.json, the same file the runtime parses.
template <typename Engine>
std::unique_ptr<rt::EngineExecutor> createFake(
    std::filesystem::path const& engineDir, rt::TensorRegistry, backends::BackendOptions)
{
    std::ifstream file(engineDir / "config.json");
    return std::make_unique<Engine>(FakeLayerComposition::fromConfigJson(nlohmann::json::parse(file)));
}

//! Registers test_fake and its variant once per process.
void registerTestFakeBackends()
{
    static bool const registered = [] {
        backends::registerBackend(kTestFakeBackend, {&createFake<FakeEngineExecutor>});
        backends::registerBackend(kTestFakeBackendWithoutScratch, {&createFake<FakeEngineWithoutScratch>});
        return true;
    }();
    (void) registered;
}

class BackendSelectionTest : public ModelDirTest
{
protected:
    std::filesystem::path stageModelDir() override
    {
        registerTestFakeBackends();
        auto const dir = writeModelDir("backendSelectionTests", makeTinyVanillaConfig());
        selectBackend(dir, kTestFakeBackend);
        return dir;
    }

    static void selectBackend(std::filesystem::path const& dir, std::string const& name)
    {
        std::ofstream(dir / "backend.json") << "{\"backend\": \"" << name << "\"}";
    }

    //! What the production factory returns for this engine directory: no engine file exists, so only a backend
    //! selected through backend.json can come back.
    std::unique_ptr<rt::EngineExecutor> selectedExecutor(rt::EngineRefitOptions refit = {})
    {
        rt::DeploymentConfig const deployment
            = rt::createDeploymentConfig(mModelDir / "config.json", std::nullopt, std::nullopt);
        return rt::EngineExecutor::createForLLM(
            mModelDir / "llm.engine", deployment.base, std::nullopt, nullptr, std::move(refit));
    }

    std::vector<int32_t> decode(std::unique_ptr<rt::EngineExecutor> executor, std::string const& prompt)
    {
        auto artifacts = makeVanillaArtifacts(mModelDir, std::move(executor), mStream);
        auto runtime = makeRuntime(std::move(artifacts));
        rt::LLMGenerationResponse response;
        EXPECT_TRUE(runtime.handleRequest(makeGreedyRequest(prompt, /*maxGenerateLength=*/4), response, mStream));
        return response.outputIds.empty() ? std::vector<int32_t>{} : response.outputIds[0];
    }
};

// Selection must deliver the backend the manifest names, unchanged: the tokens a request decodes through the selected
// backend have to be exactly those the same fake produces when handed to the runtime directly, and they have to
// depend on the prompt, or a selection that silently ran something else would pass.
//
// Given an engine directory whose backend.json selects test_fake, registered in the backend registry, and no engine
// file
// When two different prompts are decoded through the executor the production factory returns, and through the fake
// handed to the runtime directly
// Then each prompt decodes to the same four tokens both ways, and the two prompts decode differently
TEST_F(BackendSelectionTest, SelectedBackendDecodesExactlyWhatTheBackendComputes)
{
    for (std::string const& prompt : {makePrompt(1), makePrompt(4)})
    {
        std::vector<int32_t> const selected = decode(selectedExecutor(), prompt);
        std::vector<int32_t> const direct = decode(makeFakeEngine(), prompt);
        ASSERT_EQ(selected.size(), 4U);
        EXPECT_EQ(selected, direct) << prompt;
    }
    EXPECT_NE(decode(selectedExecutor(), makePrompt(1)), decode(selectedExecutor(), makePrompt(4)));
}

// A manifest naming a backend nobody registered must stop startup by name, before anything is loaded; falling back
// to TensorRT would run a different model than the one asked for.
//
// Given an engine directory whose backend.json names "no_such_backend"
// When the production factory is asked for its executor
// Then it throws, naming no_such_backend
TEST_F(BackendSelectionTest, UnknownBackendIsRejectedByName)
{
    selectBackend(mModelDir, "no_such_backend");
    EXPECT_THAT([&] { selectedExecutor(); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("no_such_backend")));
}

// Refit binds checkpoint weights into a TensorRT engine. A non-TensorRT backend loads its own weights, so refit
// weights reaching it mean the deployment would run without them.
//
// Given an engine directory selecting test_fake, and a refit weight set
// When the production factory is asked for its executor with those weights
// Then it throws, naming test_fake and refit
TEST_F(BackendSelectionTest, RefitWeightsForANonTensorrtBackendAreRejected)
{
    rt::EngineRefitOptions refit;
    refit.weights = std::make_unique<rt::RefitWeightSet>();
    refit.stream = mStream;
    EXPECT_THAT([&] { selectedExecutor(std::move(refit)); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::AllOf(::testing::HasSubstr("test_fake"), ::testing::HasSubstr("refit"))));
}

// A backend that needs no execution context memory must be able to say so; the runtime used to abort startup
// allocating an empty shared buffer for it.
//
// Given an engine directory selecting a test_fake variant that asks for zero bytes of context memory
// When a prompt is decoded through the executor the production factory returns
// Then it decodes the same four tokens as test_fake
TEST_F(BackendSelectionTest, BackendNeedingNoContextMemoryStartsAndDecodes)
{
    std::vector<int32_t> const withMemory = decode(selectedExecutor(), makePrompt(1));
    selectBackend(mModelDir, kTestFakeBackendWithoutScratch);
    std::vector<int32_t> const withoutMemory = decode(selectedExecutor(), makePrompt(1));
    ASSERT_EQ(withoutMemory.size(), 4U);
    EXPECT_EQ(withoutMemory, withMemory);
}

// The template is where every new backend starts, so a build that turns it on must reach it by name through
// backend.json, and its unimplemented loading must stop startup instead of returning an executor.
//
// Given a build with EDGELLM_BACKEND_TEMPLATE on, and an engine directory whose backend.json selects "template"
// When the production factory is asked for its executor
// Then it throws the template's own not-implemented error, naming that engine directory
TEST_F(BackendSelectionTest, TemplateIsFoundByNameAndDeclinesToLoad)
{
#if EDGELLM_BACKEND_TEMPLATE
    selectBackend(mModelDir, "template");
    EXPECT_THAT([&] { selectedExecutor(); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::AllOf(::testing::HasSubstr("not implemented"), ::testing::HasSubstr(mModelDir.string()))));
#else
    GTEST_SKIP() << "built without EDGELLM_BACKEND_TEMPLATE";
#endif
}

} // namespace
