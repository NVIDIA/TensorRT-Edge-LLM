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

#include "multimodal/qwen3_omni/codePredictor.h"

#include "common/bindingNames.h"
#include "common/checkMacros.h"
#include "common/logger.h"
#include "common/safetensorsUtils.h"
#include "kernels/contextAttentionKernels/utilKernels.h"
#include "kernels/speculative/cpSpecKernels.h"
#include "kernels/speculative/dsparkKernels.h"
#include "kernels/talkerMLPKernels/talkerMLPKernels.h"
#include "profiling/metrics.h"
#include "profiling/nvtx_wrapper.h"
#include "profiling/timer.h"

#include <algorithm>
#include <filesystem>
#include <unordered_map>
#include <utility>

namespace trt_edgellm
{
namespace rt
{
namespace qwen3_omni
{

namespace
{

//! Code predictor prefill is exactly two rows: the talker's hidden state and the code_0
//! embedding.
constexpr int32_t kCpPrefillSeqLen = 2;

//! Non-zero KV length the code predictor decode graphs are captured at, so capture takes the
//! non-empty-cache path a real decode step takes.
constexpr int32_t kCpGraphCaptureCacheLength = 128;

//! Seed of the draws outside speculative decoding. It differs from the talker's, so a talker draw and a
//! code predictor draw never share a random number.
constexpr uint64_t kCpSamplingSeed = 0xC0DE5EEDULL;

//! Random offset of the draw for code @p codeIdx (1..numRvqLayers) of frame @p frameIdx; one per
//! (frame, code) pair.
constexpr uint64_t cpSamplingOffset(int32_t frameIdx, int32_t codeIdx, int32_t numRvqLayers) noexcept
{
    return static_cast<uint64_t>(frameIdx) * static_cast<uint64_t>(numRvqLayers) + static_cast<uint64_t>(codeIdx - 1);
}

} // namespace

void prepareRaggedStep(rt::RaggedExecutionBatch& batch, rt::PipelineIO& io, rt::SharedResources& resources,
    rt::LLMEngineConfig const& config, std::vector<int32_t> const& queryLengths,
    std::vector<int32_t> const& pastLengths, int32_t batchSize, int32_t queryWidth, rt::ExecutionPhase phase,
    cudaStream_t stream)
{
    ELLM_CHECK(batchSize > 0 && batchSize <= config.maxSupportedBatchSize, "invalid ragged batch size");
    ELLM_CHECK(queryWidth > 0 && batchSize <= config.maxPhysicalTokens / queryWidth,
        "ragged step exceeds the engine token capacity");
    ELLM_CHECK(
        queryLengths.size() >= static_cast<size_t>(batchSize) && pastLengths.size() >= static_cast<size_t>(batchSize),
        "ragged step is missing host sequence lengths");

    bool const contextPhase
        = phase == rt::ExecutionPhase::kContextPrefill || phase == rt::ExecutionPhase::kContextChunk;
    int32_t const physicalTokens = batchSize * queryWidth;
    int32_t validTokens{0};
    batch.layout = rt::TokenLayoutBackend::kEntryPaddedCompatibility;
    batch.positions.assign(physicalTokens, -1);
    batch.queryStartOffsets.resize(batchSize + 1);
    batch.queryLengths.resize(batchSize);
    batch.pastLengths.resize(batchSize);
    batch.attentionSequenceLengths.resize(batchSize);
    batch.stateIndices.resize(batchSize);
    batch.logitsIndices.resize(batchSize);

    for (int32_t batchIdx = 0; batchIdx < batchSize; ++batchIdx)
    {
        int32_t const queryLength = queryLengths[static_cast<size_t>(batchIdx)];
        int32_t const pastLength = pastLengths[static_cast<size_t>(batchIdx)];
        ELLM_CHECK(queryLength > 0 && queryLength <= queryWidth, "invalid ragged query length");
        ELLM_CHECK(pastLength >= 0 && pastLength + queryLength <= config.maxKVCacheCapacity,
            "ragged sequence exceeds the KV-cache capacity");

        int32_t const physicalStart = batchIdx * queryWidth;
        batch.queryStartOffsets[static_cast<size_t>(batchIdx)] = physicalStart;
        batch.queryLengths[static_cast<size_t>(batchIdx)] = queryLength;
        batch.pastLengths[static_cast<size_t>(batchIdx)] = pastLength;
        batch.attentionSequenceLengths[static_cast<size_t>(batchIdx)] = pastLength + queryLength;
        batch.stateIndices[static_cast<size_t>(batchIdx)] = batchIdx;
        batch.logitsIndices[static_cast<size_t>(batchIdx)] = physicalStart + queryLength - 1;
        validTokens += queryLength;
        for (int32_t tokenIdx = 0; tokenIdx < queryLength; ++tokenIdx)
        {
            batch.positions[static_cast<size_t>(physicalStart + tokenIdx)] = pastLength + tokenIdx;
        }
    }
    batch.queryStartOffsets[static_cast<size_t>(batchSize)] = physicalTokens;
    batch.shape = rt::RaggedStepShape{batchSize, validTokens, physicalTokens, queryWidth, contextPhase ? batchSize : 0,
        contextPhase ? validTokens : 0, batchSize};
    ++batch.stepId;

    rt::prepareRaggedExecutionBindings(io, resources, config, batch, /*kvCacheIndex=*/0, stream);
}

int32_t cpSpecDecidedDrafts(int32_t exactMaxRemaining, int32_t inFlightWindow, int32_t window)
{
    return exactMaxRemaining - inFlightWindow >= window ? window - 1 : -1;
}

CodePredictor::~CodePredictor()
{
    for (cudaEvent_t event : mSpec.roundReady)
    {
        cudaEventDestroy(event);
    }
    if (mSpec.sideStream != nullptr)
    {
        cudaEventDestroy(mSpec.forkEvent);
        cudaEventDestroy(mSpec.joinEvent);
        cudaStreamDestroy(mSpec.sideStream);
    }
}

void CodePredictor::preallocate(std::string const& artifactDir, std::string const& checkpointDir, int32_t maxBatch,
    int32_t specVerifySize, cudaStream_t stream)
{
    ELLM_CHECK(!artifactDir.empty(), "code predictor needs an artifact directory");
    ELLM_CHECK(std::filesystem::is_directory(artifactDir),
        "code predictor artifact directory '" + artifactDir + "' does not exist");
    ELLM_CHECK(maxBatch >= 1, "code predictor max batch must be positive");

    mArtifactDir = artifactDir;
    mCheckpointDir = checkpointDir;
    mMaxBatch = maxBatch;
    mStream = stream;

    loadEngine();
    loadWeights();
    allocateWorkspaces();
    writeStepMetadata();
    resolveSpeculation(specVerifySize);

    ELLM_CHECK(kCpPrefillSeqLen + mNumRvqLayers - 1 <= mEngineConfig.maxKVCacheCapacity,
        "a code predictor frame needs " + std::to_string(kCpPrefillSeqLen + mNumRvqLayers - 1)
            + " KV slots but the engine was built for " + std::to_string(mEngineConfig.maxKVCacheCapacity));
}

void CodePredictor::loadEngine()
{
    std::filesystem::path const enginePath = std::filesystem::path(mArtifactDir) / "llm.engine";
    std::filesystem::path const configPath = std::filesystem::path(mArtifactDir) / "config.json";
    ELLM_CHECK(std::filesystem::exists(enginePath), "no code predictor engine at '" + enginePath.string() + "'");
    ELLM_CHECK(std::filesystem::exists(configPath), "no code predictor config at '" + configPath.string() + "'");

    mEngineConfig = rt::parseEngineConfig(configPath);
    auto weights = std::make_unique<rt::ExternalWeightManager>();
    weights->load(mArtifactDir, configPath, mStream, mCheckpointDir);
    mExec = rt::EngineExecutor::createForLLM(
        enginePath, mEngineConfig, std::nullopt, nullptr, rt::EngineRefitOptions{weights->takeRefitWeights(), mStream});
    mExec->certify(mEngineConfig, "omni_code_predictor");

    // The stacked lm_heads input is what lets one captured decode graph serve every codebook.
    ELLM_CHECK(mExec->hasIOTensor(binding_names::kLmHeads),
        std::string("the code predictor engine exposes no '") + binding_names::kLmHeads
            + "' input; re-export this artifact with the current frontend");

    std::unordered_map<std::string, std::string> const emptyLoraMap;
    mResources = rt::SharedResources::createForLLM(mEngineConfig, emptyLoraMap, mStream);
    mPipelineIO = std::make_unique<rt::PipelineIO>(rt::PipelineIO::createForLLM(mEngineConfig, mStream));
    // Every step's lengths reach the engine through the ragged metadata, and nothing here writes the length
    // inputs of an older export.
    ELLM_CHECK(
        !mExec->hasIOTensor(binding_names::kContextLengths) && !mExec->hasIOTensor(binding_names::kSelectTokenIndices),
        "the code predictor engine reads context_lengths or select_token_indices; re-export this artifact with the "
        "current frontend");
    // Prefill and verify bind metadata of their own, gathered from one RoPE table and the dense page table.
    ELLM_CHECK(!mEngineConfig.useDualRope && !mEngineConfig.usesBoundedSwaKVCache() && mEngineConfig.rotaryDim > 0,
        "the code predictor binds its own step metadata, which covers one RoPE table and a dense KV cache");
    rt::buildTensorMap(mTensorMap, *mPipelineIO, *mResources, mEngineConfig, /*kvCacheIndex=*/0);
    mResources->externalWeightManager = std::move(weights);
    mResources->externalWeightManager->validateAgainstEngine(*mExec, "code_predictor");
    mResources->externalWeightManager->registerTensorMapEntries(mTensorMap);

    mHiddenSize = mEngineConfig.hiddenSize;
    ELLM_CHECK(mMaxBatch <= mEngineConfig.maxSupportedBatchSize,
        "code predictor batch " + std::to_string(mMaxBatch) + " exceeds what the engine was built for ("
            + std::to_string(mEngineConfig.maxSupportedBatchSize) + ")");

    // The engine allocates its context memory kUSER_MANAGED, so one arena is claimed here; the
    // talker may replace it with its own.
    mContextMemoryBytes = mExec->getRequiredContextMemorySize();
    if (mContextMemoryBytes > 0)
    {
        mExecContextMemory = rt::Tensor(
            {mContextMemoryBytes}, rt::DeviceType::kGPU, trt_edgellm::DataType::kUINT8, "codePredictorContextMemory");
        ELLM_CHECK(mExec->setContextMemory(mExecContextMemory), "failed to set code predictor context memory");
    }

    LOG_INFO("Code predictor engine loaded: hiddenSize=%d, numLayers=%d, maxKVCacheCapacity=%d",
        mEngineConfig.hiddenSize, mEngineConfig.numDecoderLayers, mEngineConfig.maxKVCacheCapacity);
}

void CodePredictor::loadWeights()
{
    // The residual codebook count is what the artifacts say it is: one lm_head and one codec
    // embedding table per codebook. bind() checks it against the talker's own config.
    {
        std::filesystem::path const lmHeadPath = std::filesystem::path(mArtifactDir) / "lm_heads.safetensors";
        std::vector<rt::Tensor> heads;
        ELLM_CHECK(safetensors::loadSafetensors(lmHeadPath, heads, mStream),
            "failed to load lm_heads.safetensors from " + lmHeadPath.string());
        mNumRvqLayers = static_cast<int32_t>(heads.size());
        ELLM_CHECK(mNumRvqLayers >= 2,
            "lm_heads.safetensors carries " + std::to_string(mNumRvqLayers)
                + " heads; a frame needs a prefill head plus at least one decode head");

        for (int32_t i = 0; i < mNumRvqLayers; ++i)
        {
            std::string const weightKey = "lm_head_" + std::to_string(i) + ".weight";
            auto const head = std::find_if(heads.begin(), heads.end(),
                [&weightKey](rt::Tensor const& candidate) { return candidate.getName() == weightKey; });
            ELLM_CHECK(head != heads.end(), "missing key '" + weightKey + "' in lm_heads.safetensors");
            ELLM_CHECK(head->getShape().getNumDims() == 2, weightKey + " should be 2D [codebookSize, hiddenSize]");
            if (i == 0)
            {
                mCodebookSize = static_cast<int32_t>(head->getShape()[0]);
                mWeights.lmHeads = rt::Tensor({mNumRvqLayers, head->getShape()[0], head->getShape()[1]},
                    rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF, "codePredictorLmHeads");
            }
            ELLM_CHECK(head->getShape()[0] == mWeights.lmHeads.getShape()[1]
                    && head->getShape()[1] == mWeights.lmHeads.getShape()[2],
                "lm_head shape mismatch across heads");
            int64_t const headBytes = head->getMemoryCapacity();
            CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(mWeights.lmHeads.rawPointer()) + i * headBytes,
                head->rawPointer(), headBytes, cudaMemcpyDeviceToDevice, mStream));
        }
        CUDA_CHECK(cudaStreamSynchronize(mStream));
        ELLM_CHECK(mWeights.lmHeads.getShape()[2] == mHiddenSize,
            "lm_heads are " + std::to_string(mWeights.lmHeads.getShape()[2]) + " wide but the engine hidden size is "
                + std::to_string(mHiddenSize));
    }
    mNumCodesPerFrame = mNumRvqLayers + 1;

    {
        std::filesystem::path const embedPath = std::filesystem::path(mArtifactDir) / "codec_embeddings.safetensors";
        std::vector<rt::Tensor> tables;
        ELLM_CHECK(safetensors::loadSafetensors(embedPath, tables, mStream),
            "failed to load codec_embeddings.safetensors from " + embedPath.string());
        ELLM_CHECK(static_cast<int32_t>(tables.size()) == mNumRvqLayers,
            "codec_embeddings.safetensors has " + std::to_string(tables.size())
                + " tables but lm_heads.safetensors has " + std::to_string(mNumRvqLayers) + " heads");
        mWeights.codecEmbeddingTables.resize(static_cast<size_t>(mNumRvqLayers));
        for (int32_t i = 0; i < mNumRvqLayers; ++i)
        {
            std::string const key = "embedding_" + std::to_string(i);
            auto const table = std::find_if(tables.begin(), tables.end(),
                [&key](rt::Tensor const& candidate) { return candidate.getName() == key; });
            ELLM_CHECK(table != tables.end(), "missing key '" + key + "' in codec_embeddings.safetensors");
            ELLM_CHECK(table->getShape().getNumDims() == 2, key + " should be 2D [codebookSize, talkerHiddenSize]");
            mWeights.codecEmbeddingTables[static_cast<size_t>(i)] = std::move(*table);
        }
        // Codec embeddings live in the talker's hidden space, which is where the talker's
        // residual reads them from; the projection below is what bridges the two widths.
        mTalkerHiddenSize = static_cast<int32_t>(mWeights.codecEmbeddingTables[0].getShape()[1]);
    }

    {
        std::filesystem::path const projPath
            = std::filesystem::path(mArtifactDir) / "small_to_mtp_projection.safetensors";
        if (std::filesystem::exists(projPath))
        {
            std::vector<rt::Tensor> projection;
            ELLM_CHECK(safetensors::loadSafetensors(projPath, projection, mStream),
                "failed to load small_to_mtp_projection.safetensors from " + projPath.string());
            for (auto& tensor : projection)
            {
                if (tensor.getName() == "weight")
                {
                    mWeights.smallToMtpWeight = std::move(tensor);
                }
                else if (tensor.getName() == "bias")
                {
                    mWeights.smallToMtpBias = std::move(tensor);
                }
            }
            ELLM_CHECK(
                mWeights.smallToMtpWeight.rawPointer() != nullptr && mWeights.smallToMtpBias.rawPointer() != nullptr,
                "small_to_mtp_projection.safetensors must contain both 'weight' and 'bias'");
            ELLM_CHECK(mWeights.smallToMtpWeight.getShape().getNumDims() == 2
                    && mWeights.smallToMtpWeight.getShape()[0] == mHiddenSize
                    && mWeights.smallToMtpWeight.getShape()[1] == mTalkerHiddenSize,
                "small_to_mtp_projection weight must be [" + std::to_string(mHiddenSize) + ", "
                    + std::to_string(mTalkerHiddenSize) + "]");
            mWeights.useSmallToMtpProjection = true;
        }
        else
        {
            ELLM_CHECK(mTalkerHiddenSize == mHiddenSize,
                "small_to_mtp_projection.safetensors is required when the talker hidden size ("
                    + std::to_string(mTalkerHiddenSize) + ") differs from the code predictor hidden size ("
                    + std::to_string(mHiddenSize) + ")");
            mWeights.useSmallToMtpProjection = false;
        }
    }

    LOG_INFO("Code predictor weights loaded: rvqLayers=%d, codebookSize=%d, talkerHidden=%d, projection=%s",
        mNumRvqLayers, mCodebookSize, mTalkerHiddenSize, mWeights.useSmallToMtpProjection ? "yes" : "no");
}

//! Widest window the kernels and this class are written for.
constexpr int32_t kCpSpecMaxK = 8;
//! Fixed seed for the speculative draws; the offset advances so no two rounds repeat.
constexpr uint64_t kCpSpecSamplingSeed = 0x51ED270BULL;
//! Planes of the round block.
constexpr int32_t kDraftHiddenPlane = 0;
constexpr int32_t kDraftHeadPlane = 1;
constexpr int32_t kVerifyHiddenPlane = 2;
constexpr int32_t kVerifyHeadPlane = 3;
constexpr int32_t kVerifyTablePlane = 4;
constexpr int32_t kProposalPlane = 5;
constexpr int32_t kPositionPlane = 6;
constexpr int32_t kQueryStartPlane = 7;
constexpr int32_t kQueryLengthPlane = 8;
constexpr int32_t kPastLengthPlane = 9;
constexpr int32_t kAttentionLengthPlane = 10;
constexpr int32_t kRoundPlanes = 11;

void CodePredictor::resolveSpeculation(int32_t requested)
{
    mSpec.verifySize = 0;
    if (requested <= 0)
    {
        return;
    }
    ELLM_CHECK(requested >= 2,
        "code predictor 'cp_spec_verify_size' of " + std::to_string(requested)
            + " leaves no draft slot; use 0 to disable speculation or at least 2");

    // Token-major: the verify window is the row count of the rank-2 generation profile, not a
    // sequence axis.
    std::optional<Coords> const genMax = mExec->maxInputShape(binding_names::kInputsEmbeds, /*generationProfile=*/1);
    mSpec.genProfileMaxTokens
        = genMax.has_value() && genMax->getNumDims() == 2 ? static_cast<int32_t>((*genMax)[0]) : 1;

    int32_t const k = std::min(kCpSpecMaxK, requested);
    if (!kernel::cpSpecSupportsVocab(mCodebookSize))
    {
        LOG_WARNING("Code predictor speculation off: codebook %d exceeds what the accept kernels cover", mCodebookSize);
        return;
    }
    // A verify pass binds maxBatch * k rows at once, so the window has to fit the profile's
    // token budget for the whole batch, not for one sequence.
    if (mSpec.genProfileMaxTokens < mMaxBatch * k)
    {
        LOG_WARNING(
            "Code predictor speculation off: the generation profile admits %d token(s), a verify window of "
            "%d over %d sequence(s) needs %d. Rebuild the code predictor engine with a current builder.",
            mSpec.genProfileMaxTokens, k, mMaxBatch, mMaxBatch * k);
        return;
    }
    if (mNumRvqLayers < 2)
    {
        LOG_WARNING("Code predictor speculation off: %d RVQ layer(s) leave nothing to draft", mNumRvqLayers);
        return;
    }
    // A row that has every code still verifies alongside the others: up to k positions after its numRvqLayers
    // committed codes and its prefill row.
    if (mNumRvqLayers + 1 + k > mEngineConfig.maxKVCacheCapacity)
    {
        LOG_WARNING(
            "Code predictor speculation off: a verify window of %d after %d codes needs %d KV rows, the engine "
            "holds %d",
            k, mNumRvqLayers, mNumRvqLayers + 1 + k, mEngineConfig.maxKVCacheCapacity);
        return;
    }

    mSpec.verifySize = k;
    int64_t const maxBS = mMaxBatch;
    int64_t const cpH = mHiddenSize;
    int64_t const talkerH = mTalkerHiddenSize;
    int64_t const vocab = mCodebookSize;
    int64_t const rows = maxBS * k;

    mSpec.draftHidden = rt::Tensor({maxBS, cpH}, rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF, "cpDraftHidden");
    mSpec.verifyCodeIds
        = rt::Tensor({maxBS, k}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32, "cpVerifyCodeIds");
    mSpec.verifyInput = rt::Tensor({rows, cpH}, rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF, "cpVerifyInput");
    mSpec.verifyHidden = rt::Tensor({rows, cpH}, rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF, "cpVerifyHidden");
    mSpec.logitsFp16 = rt::Tensor({rows, vocab}, rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF, "cpSpecLogits");
    mSpec.draftProbs
        = rt::Tensor({maxBS * (k - 1), vocab}, rt::DeviceType::kGPU, trt_edgellm::DataType::kFLOAT, "cpDraftProbs");
    mSpec.targetProbs = rt::Tensor({rows, vocab}, rt::DeviceType::kGPU, trt_edgellm::DataType::kFLOAT, "cpTargetProbs");
    mSpec.rawCodecEmbedRows
        = rt::Tensor({rows, talkerH}, rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF, "cpRawCodecRows");

    mSpec.roundBlock = rt::Tensor(
        {2 * maxBS + kRoundPlanes * rows}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32, "cpRoundBlock");
    mSpec.roundPlanes = kernel::CpSpecRoundPlanes{roundPlane(kDraftHiddenPlane), roundPlane(kDraftHeadPlane),
        roundPlane(kVerifyHiddenPlane), roundPlane(kVerifyHeadPlane), roundPlane(kVerifyTablePlane),
        roundPlane(kProposalPlane), roundPlane(kPositionPlane), roundPlane(kQueryStartPlane),
        roundPlane(kQueryLengthPlane), roundPlane(kPastLengthPlane), roundPlane(kAttentionLengthPlane),
        static_cast<int64_t*>(mSpec.roundBlock.rawPointer())};
    mSpec.roundResult
        = rt::Tensor({maxBS + rows}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32, "cpRoundResult");

    int64_t const stateInts = 1 + 2 * maxBS + maxBS * mNumRvqLayers;
    int32_t const maxRounds = mNumRvqLayers - 1;
    mSpec.stateBlock = rt::Tensor({stateInts}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32, "cpSpecState");
    mSpec.hostRoundStates
        = rt::Tensor({maxRounds, stateInts}, rt::DeviceType::kCPU, trt_edgellm::DataType::kINT32, "cpHostRoundStates");
    mSpec.roundReady.resize(static_cast<size_t>(maxRounds));
    for (cudaEvent_t& event : mSpec.roundReady)
    {
        CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    }
    mSpec.roundWidths.assign(static_cast<size_t>(maxRounds), 0);
    mSpec.roundDrafts.assign(static_cast<size_t>(maxRounds), 0);
    mSpec.frameStartBaseLengths.assign(static_cast<size_t>(maxBS), kCpPrefillSeqLen);
    CUDA_CHECK(cudaStreamCreateWithFlags(&mSpec.sideStream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&mSpec.forkEvent, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&mSpec.joinEvent, cudaEventDisableTiming));
    auto* const state = mSpec.stateBlock.dataPointer<int32_t>();
    mSpec.state.status = state;
    mSpec.state.committed = state + 1;
    mSpec.state.baseLengths = state + 1 + maxBS;
    mSpec.state.frameCodes = state + 1 + 2 * maxBS;
    mSpec.state.verifyCodeIds = mSpec.verifyCodeIds.dataPointer<int32_t>();
    mSpec.state.ctx = static_cast<__half*>(mSpec.draftHidden.rawPointer());
    mSpec.state.verifyStride = k;
    mSpec.state.cpHidden = mHiddenSize;
    mSpec.state.talkerHidden = mTalkerHiddenSize;
    mSpec.state.numRvqLayers = mNumRvqLayers;

    auto planeView = [this](int32_t plane, int64_t count) {
        return rt::Tensor(roundPlane(plane), rt::Coords{count}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);
    };
    mSpec.verifyMetadata.positions = planeView(kPositionPlane, rows);
    mSpec.verifyMetadata.queryStartOffsets = planeView(kQueryStartPlane, maxBS + 1);
    mSpec.verifyMetadata.queryLengths = planeView(kQueryLengthPlane, maxBS);
    mSpec.verifyMetadata.pastLengths = planeView(kPastLengthPlane, maxBS);
    mSpec.verifyMetadata.attentionSequenceLengths = planeView(kAttentionLengthPlane, maxBS);
    mSpec.verifyMetadata.logitsIndices = rt::Tensor(
        mSpec.roundBlock.rawPointer(), rt::Coords{maxBS}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT64);
    mSpec.verifyMetadata.ropeCosSin = rt::Tensor(
        {rows, mEngineConfig.rotaryDim}, rt::DeviceType::kGPU, trt_edgellm::DataType::kFLOAT, "cpVerifyRope");
    mSpec.verifyTensorMap = mTensorMap;
    bindStepMetadata(mSpec.verifyTensorMap, mSpec.verifyMetadata);
    mSpec.verifyTensorMap.set(binding_names::kInputsEmbeds, mSpec.verifyInput);
    mSpec.verifyTensorMap.set(binding_names::kLogits, mFrame.logits);
    mSpec.verifyTensorMap.set(binding_names::kOutputHiddenStates, mSpec.verifyHidden);
    mSpec.verifyTensorMap.set(binding_names::kLmHeads, mWeights.lmHeads);
    mSpec.verifyTensorMap.set(binding_names::kLmHeadIdx, mFrame.lmHeadIdx);

    // One codec table per RVQ depth. The talker's own table is not in this array: a verify
    // position embeds code_j through table j-1, never through the talker's.
    int64_t const tablePtrBytes = static_cast<int64_t>(mNumRvqLayers) * sizeof(void*);
    mSpec.tablePtrs.host
        = rt::Tensor({tablePtrBytes}, rt::DeviceType::kCPU, trt_edgellm::DataType::kINT8, "cpTablePtrsHost");
    auto** tablePtrs = static_cast<void const**>(mSpec.tablePtrs.host.rawPointer());
    for (int32_t g = 0; g < mNumRvqLayers; ++g)
    {
        tablePtrs[g] = mWeights.codecEmbeddingTables[static_cast<size_t>(g)].rawPointer();
    }
    mSpec.tablePtrs.device
        = rt::Tensor({tablePtrBytes}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT8, "cpTablePtrsGpu");
    CUDA_CHECK(cudaMemcpyAsync(mSpec.tablePtrs.device.rawPointer(), tablePtrs, static_cast<size_t>(tablePtrBytes),
        cudaMemcpyHostToDevice, mStream));
    mSpec.state.codecTables = static_cast<__half const* const*>(mSpec.tablePtrs.device.rawPointer());

    // A round draws at most B*(K-1) draft plus B*(2K-1) accept values and commits at least one
    // code, so one frame cannot outrun a pool this size.
    mSpec.uniformPoolSize = static_cast<int64_t>(mNumRvqLayers) * maxBS * 3 * k;
    mSpec.uniformPool
        = rt::Tensor({mSpec.uniformPoolSize}, rt::DeviceType::kGPU, trt_edgellm::DataType::kFLOAT, "cpUniformPool");

    LOG_INFO("Code predictor speculative decoding enabled: verify window %d", mSpec.verifySize);
}

void CodePredictor::applyRowLmHeads(
    __half const* hiddens, int32_t hiddenPlane, int32_t headPlane, int32_t rows, cudaStream_t stream)
{
    ELLM_CHECK(mSpec.logitsFp16.reshape({rows, mCodebookSize}), "Tensor reshape failed");
    kernel::invokeGroupedHeadLinear(hiddens, mWeights.lmHeads, roundPlane(hiddenPlane), roundPlane(headPlane), rows,
        static_cast<int32_t>(mHiddenSize), mCodebookSize, mSpec.logitsFp16, stream);
}

int32_t* CodePredictor::roundPlane(int32_t plane)
{
    // Each INT64 logits row takes two INT32 slots.
    return mSpec.roundBlock.dataPointer<int32_t>() + 2 * static_cast<int64_t>(mMaxBatch)
        + static_cast<int64_t>(plane) * mMaxBatch * mSpec.verifySize;
}

void CodePredictor::buildVerifyInput(int32_t activeBatchSize, int32_t n, cudaStream_t stream)
{
    int64_t const talkerH = mTalkerHiddenSize;
    int64_t const cpH = mHiddenSize;
    int32_t const seqLen = n + 1;
    int64_t const rows = static_cast<int64_t>(activeBatchSize) * seqLen;

    int32_t const* const rowTableIdx = roundPlane(kVerifyTablePlane);
    auto const* const tablePtrs = static_cast<__half const* const*>(mSpec.tablePtrs.device.rawPointer());

    if (mWeights.useSmallToMtpProjection)
    {
        ELLM_CHECK(mSpec.rawCodecEmbedRows.reshape({rows, talkerH}), "Tensor reshape failed");
        kernel::invokeGatherCodecEmbedRows(mSpec.verifyCodeIds, tablePtrs, rowTableIdx, activeBatchSize, seqLen,
            mSpec.verifySize, static_cast<int32_t>(talkerH), mSpec.rawCodecEmbedRows, stream);
        ELLM_CHECK(mSpec.verifyInput.reshape({rows, cpH}), "Tensor reshape failed");
        kernel::invokeLinearLayer(
            mSpec.rawCodecEmbedRows, mWeights.smallToMtpWeight, mWeights.smallToMtpBias, mSpec.verifyInput, stream);
        return;
    }
    ELLM_CHECK(mSpec.verifyInput.reshape({rows, cpH}), "Tensor reshape failed");
    kernel::invokeGatherCodecEmbedRows(mSpec.verifyCodeIds, tablePtrs, rowTableIdx, activeBatchSize, seqLen,
        mSpec.verifySize, static_cast<int32_t>(cpH), mSpec.verifyInput, stream);
}

bool CodePredictor::executeVerifyStep(
    int32_t activeBatchSize, int32_t seqLen, int32_t const* pastLengths, cudaStream_t stream)
{
    NVTX_SCOPED_RANGE(nvtx_range, "TalkerRunner::CodePredictor::verify", nvtx_colors::ORANGE);

    // The round block carries this pass's metadata; only its RoPE rows are gathered here.
    kernel::launchGatherTokenAlignedRope(mRopeTable, mSpec.verifyMetadata.ropeCosSin.dataPointer<float>(),
        roundPlane(kPositionPlane), roundPlane(kQueryStartPlane), roundPlane(kQueryLengthPlane),
        /*stateIndices=*/nullptr, activeBatchSize * seqLen, activeBatchSize, /*sourceRows=*/1,
        mEngineConfig.maxKVCacheCapacity, mEngineConfig.rotaryDim, stream);
    mProfilePastLengths.assign(pastLengths, pastLengths + activeBatchSize);
    gTimer.setPastLengths(mProfilePastLengths);

    // Context-chunk semantics over a multi-token query, but on the generation profile: the
    // prefill profile would drop the pass off the XQA path and cost more than the
    // autoregressive steps it stands in for.
    if (mSpec.verifyBoundBatch != activeBatchSize || mSpec.verifyBoundSeqLen != seqLen)
    {
        auto const dims = mEngineConfig.prefillDims(activeBatchSize, seqLen, rt::ExecutionPhase::kContextChunk);
        if (!mExec->prepare(/*decodeProfile=*/1, dims, mSpec.verifyTensorMap, stream))
        {
            LOG_ERROR("Code predictor verify prepare failed (bs=%d, seqLen=%d)", activeBatchSize, seqLen);
            return false;
        }
        mSpec.verifyBoundBatch = activeBatchSize;
        mSpec.verifyBoundSeqLen = seqLen;
    }
    if (!mExec->execute(stream))
    {
        LOG_ERROR("Code predictor verify execute failed (bs=%d, seqLen=%d)", activeBatchSize, seqLen);
        return false;
    }
    return true;
}

void CodePredictor::logAndResetSpecStats()
{
    if (mSpec.verifySize == 0 || mSpec.rounds == 0)
    {
        return;
    }
    LOG_INFO("CP SPD: K=%d rounds=%llu proposed=%llu codes=%llu | %.3f codes/round, accept=%.3f", mSpec.verifySize,
        static_cast<unsigned long long>(mSpec.rounds), static_cast<unsigned long long>(mSpec.proposed),
        static_cast<unsigned long long>(mSpec.codes),
        static_cast<double>(mSpec.codes) / static_cast<double>(mSpec.rounds),
        mSpec.proposed ? static_cast<double>(mSpec.codes - mSpec.rounds) / static_cast<double>(mSpec.proposed) : 0.0);
    mSpec.rounds = 0;
    mSpec.proposed = 0;
    mSpec.codes = 0;
}

bool CodePredictor::runSpecDecodeFrame(FramePlan const& plan, int32_t activeBatchSize,
    std::vector<std::vector<int32_t>>& outputCodesPerBatch, cudaStream_t stream)
{
    int64_t const cpH = mHiddenSize;
    int64_t const vocab = mCodebookSize;
    int32_t const maxDraft = mSpec.verifySize - 1;
    auto const& sampling = *plan.sampling;

    // The rounds keep their state on the device, and each reads all of it back into a pinned slot of its own.
    int64_t const stateInts = mSpec.stateBlock.getShape()[0];
    auto roundState = [this, stateInts](int32_t round) {
        return mSpec.hostRoundStates.dataPointer<int32_t>() + static_cast<int64_t>(round) * stateInts;
    };
    int32_t* const acceptLengths = mSpec.roundResult.dataPointer<int32_t>();
    int32_t* const deviceAccepted = acceptLengths + mMaxBatch;
    auto const* const draftHidden = static_cast<__half const*>(mSpec.draftHidden.rawPointer());
    auto const* const verifyHidden = static_cast<__half const*>(mSpec.verifyHidden.rawPointer());
    // Drafts land in columns 1..n of each verify row, after the committed code.
    rt::Tensor drafts(mSpec.verifyCodeIds.dataPointer<int32_t>() + 1,
        rt::Coords{activeBatchSize * mSpec.verifySize - 1}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);

    // The prefill left h_0 at row 1 of each batch slot, and its logits score code_1; every row starts from there.
    kernel::cpSpecBeginFrame(
        mSpec.state, static_cast<__half const*>(mFrame.hiddenStates.rawPointer()), activeBatchSize, stream);

    kernel::dsparkFillUniforms(mSpec.uniformPool, static_cast<int32_t>(mSpec.uniformPoolSize), kCpSpecSamplingSeed,
        mSpec.randomOffset, stream);
    mSpec.randomOffset += static_cast<uint64_t>(mSpec.uniformPoolSize);

    // The first round drafts from h_0 alone, so code_1 is sampled beside it and joined before the verify input embeds
    // it. Neither branch touches what the other reads or writes.
    CUDA_CHECK(cudaEventRecord(mSpec.forkEvent, stream));
    CUDA_CHECK(cudaStreamWaitEvent(mSpec.sideStream, mSpec.forkEvent, 0));
    sampleCodeOne(activeBatchSize, plan.frameIdx,
        SamplingParams(activeBatchSize, mCodebookSize, sampling.temperature, sampling.topK, sampling.topP),
        mSpec.sideStream);
    CUDA_CHECK(cudaEventRecord(mSpec.joinEvent, mSpec.sideStream));
    bool codeOnePending = true;
    auto* const uniformPool = static_cast<float*>(mSpec.uniformPool.rawPointer());
    int64_t uniformCursor = 0;
    auto takeUniforms = [&](int64_t count) {
        ELLM_CHECK(uniformCursor + count <= mSpec.uniformPoolSize, "a code predictor frame outran its uniform pool");
        float* const slice = uniformPool + uniformCursor;
        uniformCursor += count;
        return slice;
    };

    // One engine call covers the batch, so a round's window is uniform: it drafts for the row that lacks the most
    // codes, and a row that needs fewer caps its own proposal and drops the surplus. The exact state is known only up
    // to the last readback; the rounds issued since add their widths to what can still change.
    int32_t exactMaxRemaining = mNumRvqLayers - 1;
    int32_t const* exactBaseLengths = mSpec.frameStartBaseLengths.data();
    int32_t const* lastState = nullptr;
    int32_t issued = 0;
    int32_t read = 0;
    int32_t inFlightWidth = 0;
    auto readOldest = [&]() {
        int32_t const round = read++;
        CUDA_CHECK(cudaEventSynchronize(mSpec.roundReady[static_cast<size_t>(round)]));
        int32_t const* const state = roundState(round);
        ELLM_CHECK(state[0] == 0, "code predictor spec decode accept length out of range");
        int32_t const* const committed = state + 1;
        exactMaxRemaining = 0;
        for (int32_t b = 0; b < activeBatchSize; ++b)
        {
            exactMaxRemaining = std::max(exactMaxRemaining, mNumRvqLayers - committed[b]);
        }
        exactBaseLengths = committed + mMaxBatch;
        inFlightWidth -= mSpec.roundWidths[static_cast<size_t>(round)];
        lastState = state;
        ELLM_CHECK(read == issued
                || mSpec.roundDrafts[static_cast<size_t>(read)]
                    == std::max(0, std::min(maxDraft, exactMaxRemaining - 1)),
            "a code predictor round went out ahead of its readback at the wrong width");
    };

    while (true)
    {
        int32_t n = cpSpecDecidedDrafts(exactMaxRemaining, inFlightWidth, mSpec.verifySize);
        if (n < 0 && read < issued)
        {
            readOldest();
            n = cpSpecDecidedDrafts(exactMaxRemaining, inFlightWidth, mSpec.verifySize);
        }
        if (n < 0)
        {
            while (read < issued)
            {
                readOldest();
            }
            if (exactMaxRemaining == 0)
            {
                break;
            }
            n = std::max(0, std::min(maxDraft, exactMaxRemaining - 1));
        }
        ELLM_CHECK(
            issued < static_cast<int32_t>(mSpec.roundReady.size()), "a code predictor frame ran past its rounds");
        int32_t const seqLen = n + 1;
        ++mSpec.rounds;
        mSpec.proposed += static_cast<uint64_t>(n);
        kernel::cpSpecBeginRound(mSpec.state, mSpec.roundPlanes, n, activeBatchSize, stream);

        if (n > 0)
        {
            float const* const draftUniforms = takeUniforms(static_cast<int64_t>(activeBatchSize) * n);
            applyRowLmHeads(draftHidden, kDraftHiddenPlane, kDraftHeadPlane, activeBatchSize * n, stream);
            ELLM_CHECK(mSpec.draftProbs.reshape({activeBatchSize * n, vocab}), "Tensor reshape failed");
            kernel::cpSpecTopKTopPProbs(mSpec.logitsFp16, mSpec.draftProbs, activeBatchSize * n,
                static_cast<int32_t>(vocab), sampling.temperature, sampling.topK, sampling.topP, stream);

            // Draft slot (b, t) is row b * n + t of both the probability and the uniform buffer,
            // so the whole block samples in one launch.
            kernel::cpSpecSampleRows(mSpec.draftProbs, draftUniforms, drafts, activeBatchSize * n,
                static_cast<int32_t>(vocab), stream, /*rowsPerGroup=*/n, /*groupStride=*/mSpec.verifySize);
        }
        if (codeOnePending)
        {
            CUDA_CHECK(cudaStreamWaitEvent(stream, mSpec.joinEvent, 0));
            kernel::cpSpecCommitCodeOne(mSpec.state, mFrame.codes.dataPointer<int32_t>(), activeBatchSize, stream);
            codeOnePending = false;
        }

        buildVerifyInput(activeBatchSize, n, stream);

        ELLM_CHECK(mSpec.verifyInput.reshape({activeBatchSize * seqLen, cpH}), "Tensor reshape failed");
        ELLM_CHECK(mSpec.verifyHidden.reshape({activeBatchSize * seqLen, cpH}), "Tensor reshape failed");
        if (!executeVerifyStep(activeBatchSize, seqLen, exactBaseLengths, stream))
        {
            return false;
        }

        applyRowLmHeads(verifyHidden, kVerifyHiddenPlane, kVerifyHeadPlane, activeBatchSize * seqLen, stream);
        ELLM_CHECK(mSpec.targetProbs.reshape({activeBatchSize * seqLen, vocab}), "Tensor reshape failed");
        kernel::cpSpecTopKTopPProbs(mSpec.logitsFp16, mSpec.targetProbs, activeBatchSize * seqLen,
            static_cast<int32_t>(vocab), sampling.temperature, sampling.topK, sampling.topP, stream);

        rt::Tensor acceptedIds(
            deviceAccepted, rt::Coords{activeBatchSize, seqLen}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);
        if (n == 0)
        {
            float const* const bonusUniforms = takeUniforms(activeBatchSize);
            ELLM_CHECK(mSpec.targetProbs.reshape({activeBatchSize, vocab}), "Tensor reshape failed");
            kernel::cpSpecSampleRows(
                mSpec.targetProbs, bonusUniforms, acceptedIds, activeBatchSize, static_cast<int32_t>(vocab), stream);
        }
        else
        {
            int32_t const uniformStride = 2 * n + 1;
            float const* const acceptUniforms = takeUniforms(static_cast<int64_t>(activeBatchSize) * uniformStride);
            rt::Tensor const proposals(roundPlane(kProposalPlane), rt::Coords{activeBatchSize}, rt::DeviceType::kGPU,
                trt_edgellm::DataType::kINT32);
            rt::Tensor acceptLength(
                acceptLengths, rt::Coords{activeBatchSize}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);

            ELLM_CHECK(mSpec.targetProbs.reshape({activeBatchSize, seqLen, vocab}), "Tensor reshape failed");
            ELLM_CHECK(mSpec.draftProbs.reshape({activeBatchSize, n, vocab}), "Tensor reshape failed");
            kernel::cpSpecProbabilisticAccept(mSpec.targetProbs, mSpec.draftProbs, drafts, proposals, acceptUniforms,
                acceptedIds, acceptLength, activeBatchSize, n, /*draftTokenStride=*/mSpec.verifySize, n,
                static_cast<int32_t>(vocab), stream);
        }

        kernel::cpSpecCommitRound(mSpec.state, acceptLengths, deviceAccepted, verifyHidden, n, activeBatchSize, stream);
        CUDA_CHECK(cudaMemcpyAsync(roundState(issued), mSpec.stateBlock.rawPointer(),
            static_cast<size_t>(mSpec.stateBlock.getMemoryCapacity()), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaEventRecord(mSpec.roundReady[static_cast<size_t>(issued)], stream));
        mSpec.roundWidths[static_cast<size_t>(issued)] = seqLen;
        mSpec.roundDrafts[static_cast<size_t>(issued)] = n;
        inFlightWidth += seqLen;
        ++issued;
    }

    // Row 0 commits all but code_1 over the frame, as every row does.
    mSpec.codes += static_cast<uint64_t>(mNumRvqLayers - 1);
    int32_t const* const frameCodes = lastState + 1 + 2 * mMaxBatch;
    for (int32_t b = 0; b < activeBatchSize; ++b)
    {
        auto& row = outputCodesPerBatch[static_cast<size_t>(b)];
        auto const* const codes = frameCodes + static_cast<int64_t>(b) * mNumRvqLayers;
        row.insert(row.end(), codes, codes + mNumRvqLayers);
    }
    return true;
}

void CodePredictor::allocateWorkspaces()
{
    int64_t const maxBS = mMaxBatch;
    int64_t const cpH = mHiddenSize;
    int64_t const talkerH = mTalkerHiddenSize;

    // Everything is claimed at maxBatch; a frame reshapes down to its active batch size, which
    // is what lets the framework primitives stay batch-size agnostic without reallocating.
    mFrame.logits = rt::Tensor({maxBS, mCodebookSize}, rt::DeviceType::kGPU, trt_edgellm::DataType::kFLOAT, "cpLogits");
    mFrame.codes = rt::Tensor({mNumRvqLayers, maxBS}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32, "cpCodes");
    CUDA_CHECK(cudaMemsetAsync(mFrame.codes.rawPointer(), 0, mFrame.codes.getMemoryCapacity(), mStream));
    mFrame.hostCodes
        = rt::Tensor({mNumRvqLayers, maxBS}, rt::DeviceType::kCPU, trt_edgellm::DataType::kINT32, "cpHostCodes");
    mFrame.lmHeadIdx = rt::Tensor({1}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32, "cpLmHeadIdx");
    mFrame.prefillInput = rt::Tensor(
        {maxBS, kCpPrefillSeqLen, cpH}, rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF, "cpPrefillInput");
    int64_t const descBytes = maxBS * kCpPrefillSeqLen * static_cast<int64_t>(sizeof(kernel::PrefillRowDesc));
    mFrame.prefillRowDescs
        = rt::Tensor({descBytes}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT8, "cpPrefillRowDescs");
    mFrame.hostPrefillRowDescs
        = rt::Tensor({descBytes}, rt::DeviceType::kCPU, trt_edgellm::DataType::kINT8, "cpHostPrefillRowDescs");
    mFrame.zeroTalkerRow = rt::Tensor({talkerH}, rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF, "cpZeroTalkerRow");
    CUDA_CHECK(
        cudaMemsetAsync(mFrame.zeroTalkerRow.rawPointer(), 0, mFrame.zeroTalkerRow.getMemoryCapacity(), mStream));
    if (mWeights.useSmallToMtpProjection)
    {
        mFrame.prefillTalkerRows = rt::Tensor({maxBS * kCpPrefillSeqLen, talkerH}, rt::DeviceType::kGPU,
            trt_edgellm::DataType::kHALF, "cpPrefillTalkerRows");
    }
    mFrame.codecEmbed = rt::Tensor({maxBS, 1, cpH}, rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF, "cpCodecEmbed");
    mFrame.rawCodecEmbed
        = rt::Tensor({maxBS, 1, talkerH}, rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF, "cpRawCodecEmbed");
    mFrame.projectedHidden
        = rt::Tensor({maxBS, cpH}, rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF, "cpProjectedHidden");
    mFrame.hiddenStates = rt::Tensor(
        {maxBS, mNumCodesPerFrame, cpH}, rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF, "cpHiddenStates");

    // Sized for the widest sampler shape a request can ask for: the top-k path grows with topK
    // and the top-p path with the vocabulary, and neither is known until the frame runs.
    SamplingParams const topPParams(mMaxBatch, mCodebookSize, /*temperature=*/1.0F, /*topK=*/0, /*topP=*/0.9F);
    SamplingParams const topKParams(mMaxBatch, mCodebookSize, /*temperature=*/1.0F, /*topK=*/mCodebookSize,
        /*topP=*/1.0F);
    int64_t const workspaceBytes = static_cast<int64_t>(
        std::max(trt_edgellm::getTopKtopPSamplingWorkspaceSize(mMaxBatch, mCodebookSize, topPParams),
            trt_edgellm::getTopKtopPSamplingWorkspaceSize(mMaxBatch, mCodebookSize, topKParams)));
    mFrame.samplingWorkspace
        = rt::Tensor({workspaceBytes}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT8, "cpSamplingWorkspace");
}

void CodePredictor::writeStepMetadata()
{
    int32_t const maxBS = mMaxBatch;
    int32_t const tokens = maxBS * kCpPrefillSeqLen;
    std::vector<int32_t> positions(static_cast<size_t>(tokens));
    std::vector<int32_t> queryStarts(static_cast<size_t>(maxBS) + 1);
    std::vector<int32_t> stateIndices(static_cast<size_t>(maxBS));
    std::vector<int64_t> logitsRows(static_cast<size_t>(maxBS));
    std::vector<int64_t> decodeLogitsRows(static_cast<size_t>(maxBS));
    for (int32_t b = 0; b < maxBS; ++b)
    {
        for (int32_t t = 0; t < kCpPrefillSeqLen; ++t)
        {
            positions[static_cast<size_t>(b * kCpPrefillSeqLen + t)] = t;
        }
        queryStarts[static_cast<size_t>(b)] = b * kCpPrefillSeqLen;
        stateIndices[static_cast<size_t>(b)] = b;
        logitsRows[static_cast<size_t>(b)] = b * kCpPrefillSeqLen + kCpPrefillSeqLen - 1;
        decodeLogitsRows[static_cast<size_t>(b)] = b;
    }
    queryStarts[static_cast<size_t>(maxBS)] = tokens;
    std::vector<int32_t> const queryLengths(static_cast<size_t>(maxBS), kCpPrefillSeqLen);
    std::vector<int32_t> const pastLengths(static_cast<size_t>(maxBS), 0);
    std::vector<int32_t> const attentionLengths(static_cast<size_t>(maxBS), kCpPrefillSeqLen);
    // A decode step is one token per row, so its query offsets are the state indices with one more row's end.
    std::vector<int32_t> decodeQueryStarts(stateIndices);
    decodeQueryStarts.push_back(maxBS);
    std::vector<int32_t> const decodeQueryLengths(static_cast<size_t>(maxBS), 1);

    auto upload = [this](rt::Tensor& tensor, auto const& values, trt_edgellm::DataType type, char const* name) {
        tensor = rt::Tensor({static_cast<int64_t>(values.size())}, rt::DeviceType::kGPU, type, name);
        CUDA_CHECK(cudaMemcpyAsync(
            tensor.rawPointer(), values.data(), values.size() * sizeof(values[0]), cudaMemcpyHostToDevice, mStream));
    };
    upload(mPrefillMetadata.positions, positions, trt_edgellm::DataType::kINT32, "cpPrefillPositions");
    upload(mPrefillMetadata.queryStartOffsets, queryStarts, trt_edgellm::DataType::kINT32, "cpPrefillQueryStarts");
    upload(mPrefillMetadata.queryLengths, queryLengths, trt_edgellm::DataType::kINT32, "cpPrefillQueryLengths");
    upload(mPrefillMetadata.pastLengths, pastLengths, trt_edgellm::DataType::kINT32, "cpPrefillPastLengths");
    upload(mPrefillMetadata.attentionSequenceLengths, attentionLengths, trt_edgellm::DataType::kINT32,
        "cpPrefillAttentionLengths");
    upload(mPrefillMetadata.logitsIndices, logitsRows, trt_edgellm::DataType::kINT64, "cpPrefillLogitsIndices");
    upload(mStateIndices, stateIndices, trt_edgellm::DataType::kINT32, "cpStateIndices");
    upload(mDecodeMetadata.queryStartOffsets, decodeQueryStarts, trt_edgellm::DataType::kINT32, "cpDecodeQueryStarts");
    upload(mDecodeMetadata.queryLengths, decodeQueryLengths, trt_edgellm::DataType::kINT32, "cpDecodeQueryLengths");
    upload(mDecodeMetadata.logitsIndices, decodeLogitsRows, trt_edgellm::DataType::kINT64, "cpDecodeLogitsIndices");
    mDecodeMetadata.positions
        = rt::Tensor({maxBS}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32, "cpDecodePositions");
    mDecodeMetadata.pastLengths
        = rt::Tensor({maxBS}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32, "cpDecodePastLengths");
    mDecodeMetadata.attentionSequenceLengths
        = rt::Tensor({maxBS}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32, "cpDecodeAttentionLengths");
    mDecodeMetadata.ropeCosSin = rt::Tensor(
        {maxBS, mEngineConfig.rotaryDim}, rt::DeviceType::kGPU, trt_edgellm::DataType::kFLOAT, "cpDecodeRope");

    // Code predictor positions are text positions: an MRoPE engine reads the text-only table PipelineIO fills at
    // creation, whose resident rows are all the same.
    mRopeTable = mEngineConfig.ropeConfig.type == rt::RopeType::kMRope
        ? mPipelineIO->mropeCosSin.dataPointer<float>()
        : mResources->ropePool
              .getOrCreate(mEngineConfig.ropeConfig, mEngineConfig.rotaryDim, mEngineConfig.maxKVCacheCapacity, mStream)
              .dataPointer<float>();
    mPrefillMetadata.ropeCosSin = rt::Tensor(
        {tokens, mEngineConfig.rotaryDim}, rt::DeviceType::kGPU, trt_edgellm::DataType::kFLOAT, "cpPrefillRope");
    kernel::launchGatherTokenAlignedRope(mRopeTable, mPrefillMetadata.ropeCosSin.dataPointer<float>(),
        mPrefillMetadata.positions.dataPointer<int32_t>(), mPrefillMetadata.queryStartOffsets.dataPointer<int32_t>(),
        mPrefillMetadata.queryLengths.dataPointer<int32_t>(), /*stateIndices=*/nullptr, tokens, maxBS,
        /*sourceRows=*/1, mEngineConfig.maxKVCacheCapacity, mEngineConfig.rotaryDim, mStream);
    mKVPageTable = rt::Tensor({maxBS, 2, mPipelineIO->raggedKVPageTable.getShape()[2]}, rt::DeviceType::kGPU,
        trt_edgellm::DataType::kINT32, "cpKVPageTable");
    mResources->kvPageTables[0]->gatherRows(mKVPageTable, mStateIndices, maxBS, mStream);
    CUDA_CHECK(cudaStreamSynchronize(mStream));
    mProfilePastLengths.reserve(static_cast<size_t>(maxBS));

    mPrefillTensorMap = mTensorMap;
    bindStepMetadata(mPrefillTensorMap, mPrefillMetadata);
    mPrefillTensorMap.set(binding_names::kInputsEmbeds, mFrame.prefillInput);
    mPrefillTensorMap.set(binding_names::kLogits, mFrame.logits);
    mPrefillTensorMap.set(binding_names::kOutputHiddenStates, mFrame.hiddenStates);
    mPrefillTensorMap.set(binding_names::kLmHeads, mWeights.lmHeads);
    mPrefillTensorMap.set(binding_names::kLmHeadIdx, mFrame.lmHeadIdx);

    mDecodeTensorMap = mTensorMap;
    bindStepMetadata(mDecodeTensorMap, mDecodeMetadata);
    mDecodeTensorMap.set(binding_names::kInputsEmbeds, mFrame.codecEmbed);
    mDecodeTensorMap.set(binding_names::kLogits, mFrame.logits);
    mDecodeTensorMap.set(binding_names::kOutputHiddenStates, mFrame.hiddenStates);
    mDecodeTensorMap.set(binding_names::kLmHeads, mWeights.lmHeads);
    mDecodeTensorMap.set(binding_names::kLmHeadIdx, mFrame.lmHeadIdx);
}

void CodePredictor::bindStepMetadata(TensorMap& map, StepMetadata& metadata)
{
    map.set(binding_names::kPositions, metadata.positions);
    map.set(binding_names::kQueryStartOffsets, metadata.queryStartOffsets);
    map.set(binding_names::kQueryLengths, metadata.queryLengths);
    map.set(binding_names::kValidTreeCounts, metadata.queryLengths);
    map.set(binding_names::kPastLengths, metadata.pastLengths);
    map.set(binding_names::kAttentionSequenceLengths, metadata.attentionSequenceLengths);
    map.set(binding_names::kStateIndices, mStateIndices);
    map.set(binding_names::kLogitsIndices, metadata.logitsIndices);
    map.set(binding_names::kRopeCosSin, metadata.ropeCosSin);
    map.set(binding_names::kKVPageTable, mKVPageTable);
    // A full-cache SWA binding aliases the dense table, as PipelineIO binds it.
    if (map.contains(binding_names::kSwaKVPageTable))
    {
        map.set(binding_names::kSwaKVPageTable, mKVPageTable);
    }
}

void CodePredictor::bind(Binding binding)
{
    ELLM_CHECK(mExec != nullptr, "code predictor bind() before preallocate()");
    ELLM_CHECK(binding.talkerHiddenSize == mTalkerHiddenSize,
        "the talker binds " + std::to_string(binding.talkerHiddenSize)
            + "-wide hidden states but the code predictor artifacts were exported for "
            + std::to_string(mTalkerHiddenSize));
    ELLM_CHECK(binding.numCodesPerFrame == mNumCodesPerFrame,
        "the talker expects " + std::to_string(binding.numCodesPerFrame)
            + " codes per frame; the code predictor produces " + std::to_string(mNumCodesPerFrame));
    ELLM_CHECK(binding.maxBatchSize >= 1 && binding.maxBatchSize <= mMaxBatch,
        "the talker asks the code predictor for batch " + std::to_string(binding.maxBatchSize) + ", outside 1.."
            + std::to_string(mMaxBatch));
    // The prefill reads its code_0 row in place, eight halves at a time.
    ELLM_CHECK(binding.codeZeroEmbedTable != nullptr && binding.codeZeroEmbedTable->getShape().getNumDims() == 2
            && binding.codeZeroEmbedTable->getShape()[1] == mTalkerHiddenSize
            && binding.codeZeroEmbedTable->getDataType() == trt_edgellm::DataType::kHALF,
        "the talker bound no FP16 [codecVocabSize, " + std::to_string(mTalkerHiddenSize) + "] code_0 embedding table");
    ELLM_CHECK(mTalkerHiddenSize % 8 == 0 && mHiddenSize % 8 == 0,
        "the code predictor assembles prefill rows eight halves at a time, so both hidden sizes must be multiples of "
        "8");
    int64_t const codecHiddenBytes = static_cast<int64_t>(binding.maxBatchSize) * mNumCodesPerFrame * mTalkerHiddenSize
        * static_cast<int64_t>(sizeof(__half));
    ELLM_CHECK(binding.codecHiddens != nullptr && binding.codecHiddens->getMemoryCapacity() >= codecHiddenBytes,
        "the talker bound a codec-hidden buffer smaller than the [" + std::to_string(binding.maxBatchSize) + ", "
            + std::to_string(mNumCodesPerFrame) + ", " + std::to_string(mTalkerHiddenSize)
            + "] FP16 window the code predictor writes into");

    mBinding = binding;
    mSpec.state.codecHiddens = static_cast<__half*>(binding.codecHiddens->rawPointer());
    mBound = true;
}

bool CodePredictor::setContextMemory(rt::Tensor& memory)
{
    if (memory.getMemoryCapacity() < mContextMemoryBytes)
    {
        LOG_ERROR("Code predictor: %lld bytes of context memory offered, %lld needed",
            static_cast<long long>(memory.getMemoryCapacity()), static_cast<long long>(mContextMemoryBytes));
        return false;
    }
    if (!mExec->setContextMemory(memory))
    {
        return false;
    }
    mExecContextMemory = rt::Tensor{};
    return true;
}

rt::Tensor const& CodePredictor::codecEmbedTable(int32_t layer) const
{
    ELLM_CHECK(layer >= 0 && layer < mNumRvqLayers,
        "codec embedding table " + std::to_string(layer) + " is outside 0.." + std::to_string(mNumRvqLayers - 1));
    return mWeights.codecEmbeddingTables[static_cast<size_t>(layer)];
}

void CodePredictor::projectToCp(rt::Tensor const& source, rt::Tensor& output, int32_t batchSize, cudaStream_t stream)
{
    ELLM_CHECK(mWeights.useSmallToMtpProjection, "the code predictor artifacts carry no small_to_mtp projection");
    ELLM_CHECK(output.reshape({batchSize, mHiddenSize}), "Tensor reshape failed");
    kernel::invokeLinearLayer(source, mWeights.smallToMtpWeight, mWeights.smallToMtpBias, output, stream);
}

bool CodePredictor::bindPrefillStep(int32_t batchSize, cudaStream_t stream)
{
    ELLM_CHECK(batchSize >= 1 && batchSize <= mMaxBatch, "code predictor prefill batch outside 1..max batch");
    ELLM_CHECK(mFrame.prefillInput.reshape({batchSize, kCpPrefillSeqLen, mHiddenSize}), "Tensor reshape failed");
    ELLM_CHECK(mFrame.hiddenStates.reshape({batchSize, kCpPrefillSeqLen, mHiddenSize}), "Tensor reshape failed");

    CUDA_CHECK(cudaMemsetAsync(mFrame.lmHeadIdx.rawPointer(), 0, sizeof(int32_t), stream));

    // One code-predictor sequence per frame, so this is always a cold context, bound from metadata written once.
    mProfilePastLengths.assign(static_cast<size_t>(batchSize), 0);
    gTimer.setPastLengths(mProfilePastLengths);
    mSpec.verifyBoundSeqLen = -1;
    auto const dims = mEngineConfig.prefillDims(batchSize, kCpPrefillSeqLen, rt::ExecutionPhase::kContextPrefill);
    if (!mExec->prepare(/*prefillProfile=*/0, dims, mPrefillTensorMap, stream))
    {
        LOG_ERROR("Code predictor prefill prepare failed");
        return false;
    }
    return true;
}

bool CodePredictor::executePrefillStep(int32_t batchSize, cudaStream_t stream)
{
    NVTX_SCOPED_RANGE(nvtx_range, "TalkerRunner::CodePredictor::prefill", nvtx_colors::ORANGE);
    if (!bindPrefillStep(batchSize, stream))
    {
        return false;
    }
    if (!mExec->execute(stream))
    {
        LOG_ERROR("Code predictor prefill execute failed");
        return false;
    }
    return true;
}

void CodePredictor::sampleCodeOne(
    int32_t batchSize, int32_t frameIdx, SamplingParams const& sampling, cudaStream_t stream)
{
    rt::Tensor codeOne(
        mFrame.codes.rawPointer(), rt::Coords{batchSize, 1}, rt::DeviceType::kGPU, trt_edgellm::DataType::kINT32);
    trt_edgellm::topKtopPSamplingFromLogits(mFrame.logits, codeOne, sampling, mFrame.samplingWorkspace, stream,
        kCpSamplingSeed, cpSamplingOffset(frameIdx, /*codeIdx=*/1, mNumRvqLayers));
}

bool CodePredictor::prepareDecodeBindings(int32_t activeBatchSize, cudaStream_t stream)
{
    int64_t const cpH = mHiddenSize;
    ELLM_CHECK(mFrame.codecEmbed.reshape({activeBatchSize, 1, cpH}), "Tensor reshape failed");
    ELLM_CHECK(mFrame.hiddenStates.reshape({activeBatchSize, 1, cpH}), "Tensor reshape failed");

    auto const decodeDims = mEngineConfig.decodeDims(activeBatchSize);
    mSpec.verifyBoundSeqLen = -1;
    if (!mExec->prepare(/*decodeProfile=*/1, decodeDims, mDecodeTensorMap, stream))
    {
        LOG_ERROR("Code predictor decode prepare failed (bs=%d)", activeBatchSize);
        return false;
    }
    return true;
}

bool CodePredictor::runFrame(
    FramePlan const& plan, std::vector<std::vector<int32_t>>& outputCodesPerBatch, cudaStream_t stream)
{
    NVTX_SCOPED_RANGE(nvtx_range, "TalkerRunner::CodePredictor::runFrame", nvtx_colors::ORANGE);

    ELLM_CHECK(mBound, "code predictor runFrame() before bind()");
    ELLM_CHECK(
        plan.codeZero != nullptr && plan.talkerLastRows != nullptr && plan.sampling != nullptr && plan.frameIdx >= 0,
        "code predictor frame plan is incomplete");

    int32_t const activeBatchSize = plan.activeBatchSize;
    int64_t const talkerH = mTalkerHiddenSize;
    int64_t const cpH = mHiddenSize;
    ELLM_CHECK(activeBatchSize >= 1 && activeBatchSize <= mBinding.maxBatchSize,
        "code predictor frame batch size out of range");
    ELLM_CHECK(plan.codeZero->getDeviceType() == rt::DeviceType::kCPU
            && plan.codeZero->getDataType() == trt_edgellm::DataType::kINT32
            && plan.codeZero->getShape().volume() >= activeBatchSize,
        "code predictor frame needs a host INT32 code_0 for each of its " + std::to_string(activeBatchSize)
            + " batches");
    int32_t const* const codeZero = plan.codeZero->dataPointer<int32_t>();
    SamplingParams const sampling(
        activeBatchSize, mCodebookSize, plan.sampling->temperature, plan.sampling->topK, plan.sampling->topP);

    // code_0 comes from the talker; codes 1..numRvqLayers are produced below. Rows keep their
    // capacity across frames, so the frame loop stays free of allocation.
    ELLM_CHECK(outputCodesPerBatch.size() >= static_cast<size_t>(activeBatchSize),
        "code predictor frame has fewer output rows than batches");
    for (int32_t b = 0; b < activeBatchSize; ++b)
    {
        auto& row = outputCodesPerBatch[static_cast<size_t>(b)];
        row.clear();
        row.reserve(static_cast<size_t>(mNumCodesPerFrame));
        row.push_back(codeZero[b]);
    }

    // Prefill row 0 is the talker's last hidden row and row 1 the code_0 embedding, both read in place by one launch;
    // an out-of-range code_0 reads the zero row, as the embedding lookup gives. A projection reads the rows at the
    // talker width, talker rows first, and moves them into CP space afterwards.
    auto* const descs = static_cast<kernel::PrefillRowDesc*>(mFrame.hostPrefillRowDescs.rawPointer());
    auto const* const codeZeroTable = static_cast<__half const*>(mBinding.codeZeroEmbedTable->rawPointer());
    int64_t const codecVocab = mBinding.codeZeroEmbedTable->getShape()[0];
    for (int32_t b = 0; b < activeBatchSize; ++b)
    {
        int32_t const code = codeZero[b];
        __half const* const codeRow = code >= 0 && code < codecVocab
            ? codeZeroTable + code * talkerH
            : static_cast<__half const*>(mFrame.zeroTalkerRow.rawPointer());
        int32_t const talkerSlot = mWeights.useSmallToMtpProjection ? b : kCpPrefillSeqLen * b;
        int32_t const codeSlot = mWeights.useSmallToMtpProjection ? activeBatchSize + b : kCpPrefillSeqLen * b + 1;
        descs[talkerSlot] = kernel::PrefillRowDesc{plan.talkerLastRows[b], nullptr};
        descs[codeSlot] = kernel::PrefillRowDesc{codeRow, nullptr};
    }
    int32_t const prefillRows = kCpPrefillSeqLen * activeBatchSize;
    CUDA_CHECK(cudaMemcpyAsync(mFrame.prefillRowDescs.rawPointer(), descs, prefillRows * sizeof(kernel::PrefillRowDesc),
        cudaMemcpyHostToDevice, stream));
    auto const* const deviceDescs = static_cast<kernel::PrefillRowDesc const*>(mFrame.prefillRowDescs.rawPointer());

    {
        TIME_STAGE(metrics::StageNames::kCODEPREDICTOR_PREFILL, stream);

        if (mWeights.useSmallToMtpProjection)
        {
            kernel::invokePrefillRowAssemble(
                deviceDescs, prefillRows, static_cast<int32_t>(talkerH), mFrame.prefillTalkerRows, stream);
            auto* const talkerRows = static_cast<__half*>(mFrame.prefillTalkerRows.rawPointer());
            rt::Tensor talkerHidden2D(
                talkerRows, rt::Coords{activeBatchSize, talkerH}, rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF);
            rt::Tensor rawCodec2D(talkerRows + activeBatchSize * talkerH, rt::Coords{activeBatchSize, talkerH},
                rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF);
            projectToCp(talkerHidden2D, mFrame.projectedHidden, activeBatchSize, stream);
            projectToCp(rawCodec2D, mFrame.codecEmbed, activeBatchSize, stream);

            // Both are packed [B, cpH]; each lands in every row's own prefill position.
            size_t const rowBytes = static_cast<size_t>(cpH) * sizeof(__half);
            size_t const prefillPitch = static_cast<size_t>(kCpPrefillSeqLen) * rowBytes;
            auto* const prefillBase = static_cast<__half*>(mFrame.prefillInput.rawPointer());
            CUDA_CHECK(cudaMemcpy2DAsync(prefillBase, prefillPitch, mFrame.projectedHidden.rawPointer(), rowBytes,
                rowBytes, static_cast<size_t>(activeBatchSize), cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpy2DAsync(prefillBase + cpH, prefillPitch, mFrame.codecEmbed.rawPointer(), rowBytes,
                rowBytes, static_cast<size_t>(activeBatchSize), cudaMemcpyDeviceToDevice, stream));
        }
        else
        {
            kernel::invokePrefillRowAssemble(
                deviceDescs, prefillRows, static_cast<int32_t>(cpH), mFrame.prefillInput, stream);
        }

        if (!executePrefillStep(activeBatchSize, stream))
        {
            return false;
        }

        ELLM_CHECK(mFrame.logits.reshape({activeBatchSize, mCodebookSize}), "Tensor reshape failed");
        // Speculative rounds sample code_1 themselves, alongside their first drafts.
        if (mSpec.verifySize == 0)
        {
            sampleCodeOne(activeBatchSize, plan.frameIdx, sampling, stream);
        }
    }

    // The talker's residual reads codecHiddens[b]: positions 0 and numRvqLayers are its own
    // embedding lookups, positions 1..numRvqLayers-1 are the raw embeddings saved below.
    ELLM_CHECK(mBinding.codecHiddens->reshape({activeBatchSize, mNumCodesPerFrame, talkerH}), "Tensor reshape failed");

    if (mSpec.verifySize > 0)
    {
        TIME_STAGE(metrics::StageNames::kCODEPREDICTOR_GENERATION, stream);
        return runSpecDecodeFrame(plan, activeBatchSize, outputCodesPerBatch, stream);
    }

    // Every step embeds the code the step before it sampled, straight from mFrame.codes. The predictor has no EOS, so
    // one readback after the last step drains the frame.
    auto* const codes = mFrame.codes.dataPointer<int32_t>();
    {
        TIME_STAGE(metrics::StageNames::kCODEPREDICTOR_GENERATION, stream);
        if (!prepareDecodeBindings(activeBatchSize, stream))
        {
            return false;
        }
        auto* const codecHiddens = static_cast<__half*>(mBinding.codecHiddens->rawPointer());
        for (int32_t step = 2; step <= mNumRvqLayers; ++step)
        {
            // Step s embeds code_{s-1} through codec table s - 2 and saves it as codec-hidden row s - 1. It sits at
            // position s, after the two prefill rows and the steps before it, and is scored through lm_head s - 1.
            writeDecodeStep(codes + (step - 2) * mMaxBatch, activeBatchSize, /*table=*/step - 2, /*position=*/step,
                /*lmHeadIndex=*/step - 1, codecHiddens + static_cast<int64_t>(step - 1) * talkerH, stream);
            mProfilePastLengths.assign(static_cast<size_t>(activeBatchSize), step);
            gTimer.setPastLengths(mProfilePastLengths);
            if (!mExec->execute(stream))
            {
                LOG_ERROR("Code predictor decode execute failed (step=%d)", step);
                return false;
            }

            rt::Tensor sampled(codes + (step - 1) * mMaxBatch, rt::Coords{activeBatchSize, 1}, rt::DeviceType::kGPU,
                trt_edgellm::DataType::kINT32);
            trt_edgellm::topKtopPSamplingFromLogits(mFrame.logits, sampled, sampling, mFrame.samplingWorkspace, stream,
                kCpSamplingSeed, cpSamplingOffset(plan.frameIdx, /*codeIdx=*/step, mNumRvqLayers));
        }

        CUDA_CHECK(cudaMemcpyAsync(mFrame.hostCodes.rawPointer(), codes,
            static_cast<size_t>(mFrame.codes.getMemoryCapacity()), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        int32_t const* const hostCodes = mFrame.hostCodes.dataPointer<int32_t>();
        for (int32_t row = 0; row < mNumRvqLayers; ++row)
        {
            for (int32_t b = 0; b < activeBatchSize; ++b)
            {
                outputCodesPerBatch[static_cast<size_t>(b)].push_back(hostCodes[row * mMaxBatch + b]);
            }
        }
    }

    return true;
}

void CodePredictor::writeDecodeStep(int32_t const* codes, int32_t batchSize, int32_t table, int32_t position,
    int32_t lmHeadIndex, __half* codecHiddens, cudaStream_t stream)
{
    // Without a projection the embedding lands in the engine input itself; with one, in the talker-wide row the
    // projection reads.
    rt::Tensor& embeds = mWeights.useSmallToMtpProjection ? mFrame.rawCodecEmbed : mFrame.codecEmbed;
    rt::Tensor const& codecTable = mWeights.codecEmbeddingTables[static_cast<size_t>(table)];
    kernel::CodePredictorStepOutputs const outputs{static_cast<__half*>(embeds.rawPointer()), codecHiddens,
        static_cast<int64_t>(mNumCodesPerFrame) * mTalkerHiddenSize, mDecodeMetadata.positions.dataPointer<int32_t>(),
        mDecodeMetadata.pastLengths.dataPointer<int32_t>(),
        mDecodeMetadata.attentionSequenceLengths.dataPointer<int32_t>(),
        mDecodeMetadata.ropeCosSin.dataPointer<float>(), mFrame.lmHeadIdx.dataPointer<int32_t>()};
    kernel::invokeCodePredictorStepPrologue(codes, batchSize, static_cast<__half const*>(codecTable.rawPointer()),
        static_cast<int32_t>(codecTable.getShape()[0]), mTalkerHiddenSize, position, lmHeadIndex, mRopeTable,
        mEngineConfig.rotaryDim, outputs, stream);
    if (mWeights.useSmallToMtpProjection)
    {
        rt::Tensor rawCodec2D(mFrame.rawCodecEmbed.rawPointer(), rt::Coords{batchSize, mTalkerHiddenSize},
            rt::DeviceType::kGPU, trt_edgellm::DataType::kHALF);
        projectToCp(rawCodec2D, mFrame.codecEmbed, batchSize, stream);
    }
}

bool CodePredictor::captureGraphs(cudaStream_t stream)
{
    ELLM_CHECK(mExec != nullptr, "code predictor graph capture before preallocate()");

    // A frame's prefill binds the same buffers and a cold two-row context at its cohort width, so one graph
    // per width replaces the enqueue that otherwise follows every switch to the prefill profile.
    bool captured = true;
    for (int32_t bs = 1; bs <= mMaxBatch; ++bs)
    {
        captured &= bindPrefillStep(bs, stream) && mExec->captureGraph(stream);
    }

    // The active head is gathered in-engine from the device head index, so the decode bindings
    // are step-invariant and one graph per batch size covers every codebook.
    for (int32_t bs = 1; bs <= mMaxBatch; ++bs)
    {
        int32_t const simulatedLength = std::min(kCpGraphCaptureCacheLength, mEngineConfig.maxKVCacheCapacity - 1);
        // Every batch size is attempted even after one fails: a missing graph slot only costs
        // the enqueueV3 fallback, so losing bs=1 must not cost the rest their capture.
        captured &= prepareDecodeBindings(bs, stream);
        writeDecodeStep(mFrame.codes.dataPointer<int32_t>(), bs, /*table=*/0, simulatedLength, /*lmHeadIndex=*/0,
            /*codecHiddens=*/nullptr, stream);
        captured &= mExec->captureGraph(stream);
    }

    // A verify pass binds seqLen positions, a shape no decode graph above covers, and the
    // proposal shrinks as a frame runs out of codes, so every width in [1, K] occurs.
    for (int32_t bs = 1; mSpec.verifySize > 0 && bs <= mMaxBatch; ++bs)
    {
        for (int32_t seqLen = 1; seqLen <= mSpec.verifySize; ++seqLen)
        {
            int32_t const simulatedLength
                = std::min(kCpGraphCaptureCacheLength, mEngineConfig.maxKVCacheCapacity - 1 - mSpec.verifySize);

            ELLM_CHECK(mSpec.verifyInput.reshape({bs * seqLen, mHiddenSize}), "Tensor reshape failed");
            ELLM_CHECK(mSpec.verifyHidden.reshape({bs * seqLen, mHiddenSize}), "Tensor reshape failed");
            // A round over rows that committed code_1 and hold simulatedLength KV rows writes this shape's metadata.
            int32_t* const hostCommitted = mSpec.hostRoundStates.dataPointer<int32_t>() + 1;
            int32_t* const hostBaseLengths = hostCommitted + mMaxBatch;
            std::fill_n(hostCommitted, bs, 1);
            std::fill_n(hostBaseLengths, bs, simulatedLength);
            CUDA_CHECK(cudaMemcpyAsync(mSpec.stateBlock.rawPointer(), mSpec.hostRoundStates.rawPointer(),
                static_cast<size_t>(mSpec.stateBlock.getMemoryCapacity()), cudaMemcpyHostToDevice, stream));
            kernel::cpSpecBeginRound(mSpec.state, mSpec.roundPlanes, seqLen - 1, bs, stream);
            captured &= executeVerifyStep(bs, seqLen, hostBaseLengths, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            captured &= mExec->captureGraph(stream);
        }
    }

    return captured;
}

} // namespace qwen3_omni
} // namespace rt
} // namespace trt_edgellm
