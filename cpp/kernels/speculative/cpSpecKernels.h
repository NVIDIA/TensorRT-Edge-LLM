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

#include "common/tensor.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

//! Small-vocabulary specialisations of the DSpark sampling and verification kernels.
//!
//! They differ in how the top-k set is found. DSpark selects it in `topK` passes over the row,
//! each a block-wide max-scan, and drops to a single-threaded walk when top-p is used without
//! top-k or `topK` exceeds its parallel bound; that cost scales with `topK`. A residual-VQ
//! codebook row is small enough to stage in shared memory, so these kernels instead run one
//! MSB-radix select plus a bitonic sort over the surviving candidates — a single pass whose
//! cost is independent of `topK`.
//!
//! Semantics, tensor layouts, and accept/residual/bonus behaviour are identical to the DSpark
//! entry points named in each declaration, which remain the fallback above kCpSpecMaxVocab.
namespace trt_edgellm
{
namespace kernel
{

//! Largest vocabulary these kernels accept: the bound at which a row still fits in shared memory.
constexpr int32_t kCpSpecMaxVocab = 4096;

/*!
 * @brief Whether the CodePredictor speculative path can use these kernels.
 */
bool cpSpecSupportsVocab(int32_t vocabSize);

/*!
 * @brief Temperature + top-k + top-p filtering into dense probability rows.
 *
 * Semantics match dsparkLogitsToProbabilities: the top-k logits are softmaxed,
 * then truncated at the top-p mass and renormalized by that mass. One CTA sorts
 * one row, so cost is independent of top-k.
 */
void cpSpecTopKTopPProbs(rt::Tensor const& logits, rt::Tensor& probabilities, int32_t rows, int32_t vocabSize,
    float temperature, int32_t topK, float topP, cudaStream_t stream);

/*!
 * @brief Sample one token per row from probabilities[r], driven by uniforms[r].
 *
 * Row r writes tokenIds[(r / rowsPerGroup) * groupStride + r % rowsPerGroup], so each group of rows can land
 * in its own row of a wider buffer; the defaults pack the tokens.
 */
void cpSpecSampleRows(rt::Tensor const& probabilities, float const* uniforms, rt::Tensor& tokenIds, int32_t rows,
    int32_t vocabSize, cudaStream_t stream, int32_t rowsPerGroup = 1, int32_t groupStride = 1);

/*!
 * @brief Speculative-sampling verifier over dense target/draft rows.
 *
 * Accept/residual/bonus semantics and the probability and uniform layouts match dsparkProbabilisticAccept.
 * Draft tokens sit at their own row stride, @p draftTokenStride, so they can be read in place from a wider
 * buffer.
 */
void cpSpecProbabilisticAccept(rt::Tensor const& targetProbabilities, rt::Tensor const& draftProbabilities,
    rt::Tensor const& draftTokenIds, rt::Tensor const& proposalLengths, float const* acceptUniforms,
    rt::Tensor& acceptedTokenIds, rt::Tensor& acceptLength, int32_t batchSize, int32_t draftStride,
    int32_t draftTokenStride, int32_t verifyProposalLen, int32_t vocabSize, cudaStream_t stream);

//! Status a round raises for the host to report after its readback.
constexpr int32_t kCpSpecAcceptLengthOutOfRange = 1;

//! One frame's speculative rounds, kept on the device so that a round only reads its committed counts back. Every
//! array is indexed by cohort row.
struct CpSpecFrameState
{
    int32_t* status;        //!< [1] 0, or kCpSpecAcceptLengthOutOfRange
    int32_t* committed;     //!< [batch] codes committed so far, code_1 included
    int32_t* baseLengths;   //!< [batch] KV rows the next verify pass appends onto
    int32_t* frameCodes;    //!< [batch, numRvqLayers] code_1, code_2, ... in commit order
    int32_t* verifyCodeIds; //!< [batch, verifyStride] the last committed code, then the drafts
    half* ctx;              //!< [batch, cpHidden] hidden state that produced the last committed code
    //! [batch, numRvqLayers + 1, talkerHidden] codec-hidden window; row p holds code_p embedded through codec table
    //! p - 1, and its first and last rows are not written here.
    half* codecHiddens;
    half const* const* codecTables; //!< [numRvqLayers] device pointers to the [codebook, talkerHidden] tables
    int32_t verifyStride;
    int32_t cpHidden;
    int32_t talkerHidden;
    int32_t numRvqLayers;
};

//! Where a round's host-free indices go, each a device array.
struct CpSpecRoundPlanes
{
    int32_t* draftHidden;      //!< [batch * n] hidden row each draft reads
    int32_t* draftHead;        //!< [batch * n] lm_head that scores it
    int32_t* verifyHidden;     //!< [batch * seqLen] verify hidden row each position reads
    int32_t* verifyHead;       //!< [batch * seqLen] lm_head that scores it
    int32_t* verifyTable;      //!< [batch * seqLen] codec table its input code is embedded through
    int32_t* proposals;        //!< [batch] drafts the verifier may accept
    int32_t* positions;        //!< [batch * seqLen] then the verify pass's token-major metadata
    int32_t* queryStarts;      //!< [batch + 1]
    int32_t* queryLengths;     //!< [batch]
    int32_t* pastLengths;      //!< [batch]
    int32_t* attentionLengths; //!< [batch]
    int64_t* logitsRows;       //!< [batch]
};

/*!
 * @brief Start a frame's rounds from its prefill.
 *
 * Every row's context is the prefill's hidden row 2b + 1 of @p prefillHidden ([batch * 2, cpHidden]), its KV holds the
 * two prefill rows, and it counts code_1 as committed; cpSpecCommitCodeOne records which code that is.
 */
void cpSpecBeginFrame(CpSpecFrameState const& state, half const* prefillHidden, int32_t batchSize, cudaStream_t stream);

/*!
 * @brief Record every row's code_1, which @p codeOne holds: as its first frame code, as the code its first verify
 * pass starts from, and embedded into codec-hidden row 1.
 */
void cpSpecCommitCodeOne(CpSpecFrameState const& state, int32_t const* codeOne, int32_t batchSize, cudaStream_t stream);

/*!
 * @brief Write a round's selectors, proposals and verify metadata for @p n drafts per row.
 *
 * Producing code_k scores hidden k-1 through lm_head k-1 and embeds its input through codec table k-2, each index
 * clamped to the tables there are. Row b's verify positions follow its committed context.
 */
void cpSpecBeginRound(
    CpSpecFrameState const& state, CpSpecRoundPlanes const& planes, int32_t n, int32_t batchSize, cudaStream_t stream);

/*!
 * @brief Commit a round of @p n drafts.
 *
 * Each row keeps the accepted codes it still needs, moves its context and committed code to the last one kept, and
 * embeds the kept codes into its codec-hidden window. A round without drafts commits exactly its bonus code; an
 * accept length outside [0, n + 1] raises kCpSpecAcceptLengthOutOfRange and leaves the row as it was.
 *
 * @param acceptedIds  [batch, n + 1] codes the round committed, packed
 * @param verifyHidden [batch * (n + 1), cpHidden] hidden state of each verify position
 */
void cpSpecCommitRound(CpSpecFrameState const& state, int32_t const* acceptLength, int32_t const* acceptedIds,
    half const* verifyHidden, int32_t n, int32_t batchSize, cudaStream_t stream);

} // namespace kernel
} // namespace trt_edgellm
