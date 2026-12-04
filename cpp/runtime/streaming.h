/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "profiling/requestProfiler.h"
#include "runtime/llmRuntimeUtils.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace trt_edgellm
{
namespace tokenizer
{
class Tokenizer;
} // namespace tokenizer
namespace rt
{

// Forward declarations. DecodingInferenceContext lives in
// runtime/state/decodingInferenceContext.h; the request struct lives in
// llmRuntimeUtils.h and holds the streamChannels vector.
struct DecodingInferenceContext;
struct LogprobsSlot;
struct LLMGenerationRequest;

/*!
 * @brief Reason a streaming slot terminated. Only meaningful on
 *        `StreamChunk { finished = true }` or via `StreamChannel::getReason()`.
 */
enum class FinishReason : uint8_t
{
    //! The slot is still generating — carried by every non-terminal chunk.
    kNotFinished = 0,
    //! Normal completion: an end-of-sequence token was sampled, or the output ended without one at a point
    //! where only one could follow (a completed JSON guide) or at an action slot's trajectory start.
    kEndId = 1,
    //! Hit `request.maxGenerateLength` (or the KV-clamped cap). Output may be mid-sentence.
    kLength = 2,
    //! Consumer called `channel->cancel()` and the runtime observed it at an iteration
    //! boundary. KV cache released on the next eviction.
    kCancelled = 3,
    //! Runtime aborted — OOM in the finalizer, engine error, exception during
    //! `handleRequest`. Rare; the terminal chunk may omit text under memory pressure.
    kError = 4,
    //! Per-request stop string was produced and matched.
    kStopWords = 5,
};

/*!
 * @brief Human-readable name for a FinishReason. Returns a static, NUL-terminated
 *        C-string. Useful for logs, footer lines, and JSON output.
 */
char const* finishReasonName(FinishReason r) noexcept;

using StreamMetrics = metrics::LLMRequestMetrics;

/*!
 * @brief Single delta chunk on a streaming channel.
 *
 * `text` is always well-formed UTF-8 when pushed by the runtime — invalid byte
 * sequences are replaced with U+FFFD before emission. Empty `text` chunks are
 * legal (e.g., terminal chunks after all bytes were emitted).
 */
struct StreamChunk
{
    std::vector<int32_t> tokenIds; //!< Delta tokens since last chunk (may be >1 under spec-decode).
    std::string text;              //!< Delta text; always well-formed UTF-8.
    int32_t promptTokenCount{-1};  //!< Exact input-token count, or -1 when unavailable.
    StreamMetrics metrics;         //!< Producer-side cumulative snapshot, independent of emission interval.
    bool finished{false};          //!< True for the final chunk on this channel.
    FinishReason reason{FinishReason::kNotFinished}; //!< Terminal reason (only meaningful when `finished==true`).
    //! Per-token top-K logprobs: logprobs[i] = [LogprobEntry, ...] for tokenIds[i].
    //! Empty when numLogprobs == 0.
    std::vector<std::vector<LogprobEntry>> logprobs;
    //! Prompt tokens served from reused state rather than prefilled, or -1 before the prefill has run.
    int32_t reusedPromptTokenCount{-1};
};

class StreamChannel; // For the friend-function signatures below.

namespace scheduler
{
class RequestEngine;
}

// Free-function streaming helpers. Declared as friends of StreamChannel below
// so they can reach the private producer API (push, finish, setOriginalBatchIdx)
// while consumers remain restricted to consume/tryPop/waitPop/cancel.
void attachStreamChannel(std::shared_ptr<StreamChannel> const& channel, int32_t originalIdx);
//! Undo attachStreamChannel for a channel nothing was pushed to, so a later admission can attach it again.
void detachStreamChannel(std::shared_ptr<StreamChannel> const& channel) noexcept;
bool validateStreamingSubmission(LLMGenerationRequest const& request);
void applyCancellationToFinishStates(DecodingInferenceContext& context);

//! Stage 1 of the per-iter pipeline: decode new tokens into per-slot UTF-8 bytes
//! and run stop-string matching. Sets `s.pendingEmitText` (bytes safe to emit
//! this iter) and `s.stopMatchedThisIter` (signal for applyStopMatches to apply
//! the kStopWords override). Does not push chunks and does not modify
//! finishedStates / terminalReason — termination decisions live in
//! updateFinishStates and applyStopMatches.
void decodePerSlot(DecodingInferenceContext& context, tokenizer::Tokenizer const& tokenizer);

//! Stage 2 of the per-iter pipeline (after applyStopMatches): push chunks
//! to channels using the pre-computed `pendingEmitText` and finalized
//! `terminalReason`. Non-streaming slots are skipped here — their output is
//! assembled at handleRequest finalization. `tokenizer` is used to resolve the
//! raw token piece for per-token logprobs (LogprobEntry::piece).
void emitChunks(DecodingInferenceContext& context, tokenizer::Tokenizer const& tokenizer);

//! The one-row forms of the three stages above (@p row is an execution row of the context, not a
//! resident slot); the batch forms are loops over them. A token
//! produced outside a batch-wide step -- the lookahead token of a sequence's seated prefill --
//! takes exactly the same path through these, so there is one pipeline for every produced
//! token rather than a per-step one and a per-admission one that drift apart.
void applyCancellationToFinishState(DecodingInferenceContext& context, int32_t row);
void decodeSlot(DecodingInferenceContext& context, int32_t row, tokenizer::Tokenizer const& tokenizer);
void emitChunk(DecodingInferenceContext& context, int32_t row, tokenizer::Tokenizer const& tokenizer);

//! The top-K entries of one generated token, with their pieces. A row written for a grammar-forced token holds
//! only that token (logprob 0) followed by filler entries with a negative id, which are left out.
std::vector<LogprobEntry> logprobEntriesForStep(
    LogprobsSlot const& slot, int32_t step, int32_t topK, tokenizer::Tokenizer const& tokenizer);

/*! @brief Result of applyStopStringMatch. */
struct StopMatchOutcome
{
    std::string emitted;     //!< Bytes safe to push right now.
    bool stopMatched{false}; //!< True iff a stop string was found and triggered truncation.
};

/*!
 * @brief Stop-string match against a per-slot rolling buffer.
 *
 *  Caller appends new decoded bytes into `buffer` before invoking and passes
 *  `maxStopLen = max(stops[*].size())` (cached at request entry; 0 ⇒ no stops
 *  or all-empty entries — degenerates to pass-through). On return:
 *
 *  - Match found (earliest position wins): `emitted` = bytes before the match,
 *    `stopMatched = true`, `buffer` cleared.
 *  - `isFinal`, no match: full flush — `emitted = buffer`, `buffer` cleared.
 *  - Otherwise: emit `buffer` minus its trailing `maxStopLen - 1` bytes; those
 *    bytes stay in `buffer` for cross-iteration matching.
 *
 *  Matching is byte-level; caller must guarantee UTF-8.
 */
StopMatchOutcome applyStopStringMatch(
    std::string& buffer, std::vector<std::string> const& stops, size_t maxStopLen, bool isFinal);

/*!
 * @brief Per-slot streaming channel.
 *
 * Encapsulated MPSC pipe between the runtime (producer) and a single consumer.
 * State is private; consumer interacts via consume()/waitPop()/tryPop()/cancel().
 * Runtime-side operations (push, finish, setOriginalBatchIdx) are accessed via
 * friendship so consumers cannot hold the lock or skip chunks.
 */
class StreamChannel
{
public:
    //! Factory — only way to construct. Enforces shared_ptr ownership.
    static std::shared_ptr<StreamChannel> create(bool collectMetrics = false);

    //! Collect per-request wall timings without enabling aggregate GPU profiling.
    bool getCollectMetrics() const noexcept
    {
        return mCollectMetrics;
    }

    StreamChannel(StreamChannel const&) = delete;
    StreamChannel& operator=(StreamChannel const&) = delete;
    StreamChannel(StreamChannel&&) = delete;
    StreamChannel& operator=(StreamChannel&&) = delete;

    ~StreamChannel() noexcept = default;

    // ── Consumer API ─────────────────────────────────────────────────────────

    /*!
     * @brief Block until `finished` or `cancelled`, delivering every chunk.
     *
     * Exits when `pending` is empty AND either `finished` or `cancelled` is set.
     * Lock is held only for pop; `handler` runs with the mutex released.
     *
     * @tparam Handler Callable with signature `void(StreamChunk&&)`.
     * @param handler  Invoked once per chunk delivered.
     * @param poll     Max interval between wakeups (defaults to 100ms).
     */
    template <typename Handler>
    void consume(Handler&& handler, std::chrono::milliseconds poll = std::chrono::milliseconds{100});

    //! Non-blocking single-chunk pop.
    std::optional<StreamChunk> tryPop();

    /*!
     * @brief Blocking single-chunk pop with timeout.
     *
     * Returns std::nullopt on timeout, or when woken by finish()/cancel() with
     * empty deque. Callers that need the terminal signal should combine
     * waitPop() with isFinished()/isCancelled().
     */
    std::optional<StreamChunk> waitPop(std::chrono::milliseconds timeout);

    bool isFinished() const noexcept;
    FinishReason getReason() const noexcept;
    int32_t getOriginalBatchIdx() const noexcept;
    bool isCancelled() const noexcept;

    //! Fire-and-forget cancellation. Safe from any thread. Wakes blocked consume/waitPop.
    void cancel() noexcept;

    //! Per-request emit throttle. Values < 1 are clamped to 1. Default 1.
    void setStreamInterval(int32_t n) noexcept;
    int32_t getStreamInterval() const noexcept;

    //! Filter special tokens (EOS, `<|im_end|>`, `<think>`, vision placeholders,
    //! etc.) out of `chunk.text`. Default `true`. `chunk.tokenIds` is unaffected
    //! either way. Set before the channel is attached.
    void setSkipSpecialTokens(bool skip) noexcept;
    bool getSkipSpecialTokens() const noexcept;

private:
    explicit StreamChannel(bool collectMetrics)
        : mCollectMetrics(collectMetrics)
    {
    }

    bool const mCollectMetrics;
    friend class StreamChannelFinalizer;
    //! The request engine finishes the channel of a request that never reached the runtime
    //! (rejected, cancelled while queued, failed before its first step) so its consumer is not
    //! left parked; nothing else outside the runtime may finish a channel.
    friend class scheduler::RequestEngine;
    friend void attachStreamChannel(std::shared_ptr<StreamChannel> const&, int32_t);
    friend void detachStreamChannel(std::shared_ptr<StreamChannel> const&) noexcept;
    friend bool validateStreamingSubmission(LLMGenerationRequest const&);
    friend void applyCancellationToFinishState(DecodingInferenceContext&, int32_t);
    friend void emitChunk(DecodingInferenceContext&, int32_t, tokenizer::Tokenizer const&);

    // ── Producer API (runtime-only) ──────────────────────────────────────────
    void push(StreamChunk chunk);
    void finish(FinishReason reason); //!< Idempotent: first call wins.
    void setOriginalBatchIdx(int32_t idx) noexcept;

    mutable std::mutex mMutex;
    std::condition_variable mCv;
    std::deque<StreamChunk> mPending;

    std::atomic<bool> mFinished{false};
    std::atomic<FinishReason> mReason{FinishReason::kNotFinished};
    std::atomic<bool> mCancelled{false};
    std::atomic<int32_t> mOriginalBatchIdx{-1};
    std::atomic<int32_t> mStreamInterval{1};
    std::atomic<bool> mSkipSpecialTokens{true};

    std::atomic<bool> mAttachedToRequest{false};
};

// Template consume() definition: must be visible in the header.
template <typename Handler>
void StreamChannel::consume(Handler&& handler, std::chrono::milliseconds poll)
{
    std::unique_lock<std::mutex> lk(mMutex);
    while (true)
    {
        mCv.wait_for(lk, poll, [&] {
            return !mPending.empty() || mFinished.load(std::memory_order_acquire)
                || mCancelled.load(std::memory_order_acquire);
        });
        while (!mPending.empty())
        {
            StreamChunk chunk = std::move(mPending.front());
            mPending.pop_front();
            lk.unlock();
            std::forward<Handler>(handler)(std::move(chunk));
            lk.lock();
        }
        bool const done = mFinished.load(std::memory_order_acquire) || mCancelled.load(std::memory_order_acquire);
        if (done && mPending.empty())
        {
            break;
        }
    }
}

//! One PCM chunk emitted by a streaming audio (TTS / Omni) pipeline.
struct AudioChunk
{
    std::string pcm16;      //!< Little-endian int16 PCM samples, interleaved across channels.
    bool isFinal{false};    //!< True on the last chunk of the request.
    int32_t numFrames{0};   //!< Codec frames vocoded into this chunk.
    int32_t sampleRate{0};  //!< Samples per second of each channel.
    int32_t numChannels{1}; //!< Interleaved channels in pcm16.
};

//! One group of decoded frames emitted by a video generation pipeline.
struct VideoChunk
{
    std::string rgb8;    //!< Packed [numFrames, height, width, 3] 8-bit RGB.
    bool isFinal{false}; //!< True on the last chunk of the request.
    int32_t numFrames{0};
    int32_t height{0};
    int32_t width{0};
    int32_t fps{0};
};

//! The buffer of a chunk that MediaStreamChannel hands out through takeBuffer() and takes back through recycle()
//! and rearm().
inline std::string& chunkPayload(AudioChunk& chunk) noexcept
{
    return chunk.pcm16;
}

inline std::string& chunkPayload(VideoChunk& chunk) noexcept
{
    return chunk.rgb8;
}

//! Thread-safe MPSC queue carrying media chunks from a pipeline stage to a
//! single consumer. push()/finish() are public (unlike StreamChannel's
//! friend-guarded producer API) because producers are pipeline callbacks
//! composed outside the runtime.
//!
//! A channel built with a depth queues that many chunks and keeps that many recycled payload buffers without
//! allocating, so a producer that fills takeBuffer() and a consumer that recycle()s every chunk it pops stream
//! off the heap once the buffers have grown to the largest chunk. The queue grows rather than hold up a producer
//! that runs ahead of its consumer.
template <typename Chunk>
class MediaStreamChannel
{
public:
    MediaStreamChannel() = default;

    explicit MediaStreamChannel(size_t depth)
        : mRing(depth)
    {
        mSpare.reserve(depth);
    }

    //! Blocking pop; nullopt on timeout or terminal wake — combine with
    //! isFinished()/isCancelled(). A zero timeout is a non-blocking pop.
    std::optional<Chunk> waitPop(std::chrono::milliseconds timeout)
    {
        std::unique_lock<std::mutex> lock(mMutex);
        mCv.wait_for(lock, timeout, [this] {
            return mCount > 0 || mFinished.load(std::memory_order_acquire)
                || mCancelled.load(std::memory_order_acquire);
        });
        if (mCount == 0)
        {
            return std::nullopt;
        }
        Chunk chunk = std::move(mRing[mHead]);
        mHead = (mHead + 1) % mRing.size();
        --mCount;
        return chunk;
    }

    bool isFinished() const noexcept
    {
        return mFinished.load(std::memory_order_acquire);
    }

    bool isCancelled() const noexcept
    {
        return mCancelled.load(std::memory_order_acquire);
    }

    //! Wakes a blocked waitPop and runs the onCancel hook; producers observe it via isCancelled().
    void cancel() noexcept
    {
        mCancelled.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lock(mMutex);
            if (mOnCancel)
            {
                mOnCancel();
            }
        }
        mCv.notify_all();
    }

    //! Runs on cancel() under the channel lock, or at once if the channel is already cancelled, and may run
    //! more than once. Clearing it waits out a call in progress. It must not throw or call into the channel.
    void onCancel(std::function<void()> hook)
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mOnCancel = std::move(hook);
        if (mOnCancel && mCancelled.load(std::memory_order_acquire))
        {
            mOnCancel();
        }
    }

    void push(Chunk chunk)
    {
        {
            std::lock_guard<std::mutex> lock(mMutex);
            if (mCount == mRing.size())
            {
                growRing();
            }
            mRing[(mHead + mCount) % mRing.size()] = std::move(chunk);
            ++mCount;
        }
        mCv.notify_all();
    }

    //! A buffer of @p bytes for a chunk's payload: one the consumer recycled when there is one, so its contents
    //! are stale.
    std::string takeBuffer(size_t bytes)
    {
        std::string buffer;
        size_t largest = bytes;
        {
            std::lock_guard<std::mutex> lock(mMutex);
            mLargestBuffer = std::max(mLargestBuffer, bytes);
            largest = mLargestBuffer;
            if (!mSpare.empty())
            {
                buffer = std::move(mSpare.back());
                mSpare.pop_back();
            }
        }
        if (buffer.capacity() < bytes)
        {
            // Replaced rather than grown, so nothing stale is copied and the size is exact; the largest chunk so
            // far sets it, so this buffer does not have to be replaced again for a later chunk.
            std::string replacement;
            replacement.reserve(largest);
            buffer.swap(replacement);
        }
        buffer.resize(bytes);
        return buffer;
    }

    //! Hands a popped chunk's buffer back for takeBuffer(). It is freed instead when the channel already keeps
    //! as many as its depth, or when it is smaller than the largest chunk so far, as an empty chunk's is:
    //! takeBuffer() would only replace it.
    void recycle(std::string buffer)
    {
        std::lock_guard<std::mutex> lock(mMutex);
        keep(buffer);
    }

    //! Readies a finished or cancelled channel for another stream: whatever is still queued is dropped, its
    //! buffers recycled, and the onCancel hook cleared. Only between streams, while nothing produces into the
    //! channel or consumes from it.
    void rearm()
    {
        std::lock_guard<std::mutex> lock(mMutex);
        while (mCount > 0)
        {
            keep(chunkPayload(mRing[mHead]));
            mHead = (mHead + 1) % mRing.size();
            --mCount;
        }
        mHead = 0;
        mOnCancel = nullptr;
        mReason.store(FinishReason::kNotFinished, std::memory_order_release);
        mFinished.store(false, std::memory_order_release);
        mCancelled.store(false, std::memory_order_release);
    }

    //! Idempotent end-of-stream marker: the first reason stands.
    void finish(FinishReason reason = FinishReason::kEndId) noexcept
    {
        {
            std::lock_guard<std::mutex> lock(mMutex);
            if (mFinished.load(std::memory_order_relaxed))
            {
                return;
            }
            mReason.store(reason, std::memory_order_release);
            mFinished.store(true, std::memory_order_release);
        }
        mCv.notify_all();
    }

    //! kNotFinished until finish().
    FinishReason finishReason() const noexcept
    {
        return mReason.load(std::memory_order_acquire);
    }

private:
    //! recycle() with the lock held. A string no larger than a default-constructed one has no heap storage.
    void keep(std::string& buffer)
    {
        if (mSpare.size() < mSpare.capacity() && buffer.capacity() >= mLargestBuffer
            && buffer.capacity() > std::string().capacity())
        {
            mSpare.push_back(std::move(buffer));
        }
    }

    //! Doubles the ring, keeping the queued chunks in order. Called with the lock held.
    void growRing()
    {
        std::vector<Chunk> grown(std::max<size_t>(2 * mRing.size(), 4));
        for (size_t index = 0; index < mCount; ++index)
        {
            grown[index] = std::move(mRing[(mHead + index) % mRing.size()]);
        }
        mRing = std::move(grown);
        mHead = 0;
    }

    mutable std::mutex mMutex;
    std::condition_variable mCv;
    //! Queued chunks, the oldest at mHead. A ring, so a steady stream reuses its slots.
    std::vector<Chunk> mRing;
    size_t mHead{0};
    size_t mCount{0};
    //! Buffers the consumer recycled; its capacity, fixed at construction, bounds how many are kept.
    std::vector<std::string> mSpare;
    size_t mLargestBuffer{0};
    std::atomic<bool> mFinished{false};
    std::atomic<FinishReason> mReason{FinishReason::kNotFinished};
    std::atomic<bool> mCancelled{false};
    std::function<void()> mOnCancel;
};

// Classes rather than aliases, so that headers can forward-declare them.
class AudioStreamChannel final : public MediaStreamChannel<AudioChunk>
{
public:
    using MediaStreamChannel<AudioChunk>::MediaStreamChannel;
};

class VideoStreamChannel final : public MediaStreamChannel<VideoChunk>
{
public:
    using MediaStreamChannel<VideoChunk>::MediaStreamChannel;
};

/*!
 * @brief Per-slot detokenization and streaming state.
 *
 * Lives in DecodingInferenceContext, compacted in lockstep with tokenIds.
 */
struct SlotStreamState
{
    //! Channel (null ⇒ streaming disabled for this slot).
    std::shared_ptr<StreamChannel> channel;

    //! The request's own cancellation bit, when its owner supplied one (the request engine does).
    //! Polled at the top of every step beside the channel's cancel flag; either stops the slot.
    std::shared_ptr<std::atomic<bool> const> cancelToken;

    //! Non-streaming detokenization policy. Streaming slots read this from their channel.
    bool skipSpecialTokens{true};

    metrics::LLMRequestProfiler<> profiler;

    //! Count of tokens whose piece bytes have been fed through emitDelta.
    size_t sentTokenCount{0};

    //! sentTokenCount at last push (for streamInterval gating).
    size_t lastEmittedTokenCount{0};

    //! Number of logprob steps already pushed (0-based, independent of prompt length).
    size_t logprobsEmittedCount{0};

    //! Trailing incomplete UTF-8 bytes carried across iterations.
    std::string pendingBytes;

    //! Terminal reason latched at the moment finishedStates[i] flips to 1.
    //! One writer (the code that flips the state), one reader (the emit hook).
    FinishReason terminalReason{FinishReason::kNotFinished};

    //! Hold-back buffer for cross-iteration stop-string matching; bounded by maxStopLen - 1 bytes.
    std::string stopMatchBuffer;

    //! Cached max(stopStrings[*].size()) for this slot; 0 if no stops. Pre-computed
    //! once at handleRequest entry so applyStopStringMatch can skip the per-call scan.
    size_t maxStopLen{0};

    //! Per-iteration emit text; populated by decodePerSlot, consumed (moved out) by emitChunks.
    //! Empty between iterations.
    std::string pendingEmitText;

    //! True iff stop-string match fired in decodePerSlot this iteration. Read by
    //! applyStopMatches to apply the kStopWords override; reset at top of each
    //! decodePerSlot pass.
    bool stopMatchedThisIter{false};
};

/*!
 * @brief RAII guard that guarantees every attached StreamChannel terminates.
 *
 * On destruction, for every slot whose channel has not yet been finalized the
 * guard:
 *   1. Tries to build a terminal chunk containing any un-emitted tokens + text
 *      (sanitized + flushed to U+FFFD) with reason=kError and push()es it.
 *   2. Calls finish(kError) — idempotent, no-throw — to guarantee the consumer
 *      unblocks even if (1) failed under OOM.
 */
class StreamChannelFinalizer
{
public:
    StreamChannelFinalizer(DecodingInferenceContext& ctx, tokenizer::Tokenizer const& tok) noexcept;
    ~StreamChannelFinalizer() noexcept;

    StreamChannelFinalizer(StreamChannelFinalizer const&) = delete;
    StreamChannelFinalizer& operator=(StreamChannelFinalizer const&) = delete;
    StreamChannelFinalizer(StreamChannelFinalizer&&) = delete;
    StreamChannelFinalizer& operator=(StreamChannelFinalizer&&) = delete;

private:
    DecodingInferenceContext& mCtx;
    tokenizer::Tokenizer const& mTok;
};

} // namespace rt
} // namespace trt_edgellm
