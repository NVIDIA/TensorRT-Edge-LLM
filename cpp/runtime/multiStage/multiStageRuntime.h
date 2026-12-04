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

#include "runtime/multiStage/chunkStream.h"
#include "runtime/multiStage/laneWorker.h"
#include "runtime/multiStage/stage.h"
#include "runtime/multiStage/stageConfig.h"
#include "runtime/streaming.h"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace trt_edgellm
{
namespace rt
{
namespace multiStage
{

/*!
 * @brief Where a caller collects a terminal's output.
 *
 * Attaching a channel is what makes a terminal reachable, so this is also how
 * "only text, no audio" is expressed: leave the audio pointer null and every stage
 * that exists only to produce audio drops out of the route.
 */
struct Sinks
{
    //! Shared, not borrowed: the backbone holds this channel from prepare() to finish() and
    //! its abandon wake captures it, so its lifetime cannot be tied to the caller's stack frame.
    std::shared_ptr<StreamChannel> text;
    AudioStreamChannel* audio{nullptr};
    VideoStreamChannel* video{nullptr};

    //! Terminal port ids ("<stage>:<port>") that have a channel attached. Empty when
    //! nothing is attached, which Route::resolve rejects.
    std::vector<std::string> attachedTerminals(MultiStageConfig const& config) const;
};

//! Per-terminal outcome. A terminal that was cancelled or failed says so here; a caller
//! cannot infer it from the channel alone.
struct Response
{
    uint64_t requestId{0};
    std::vector<std::pair<std::string, FinishReason>> terminalReasons;
    bool ok{false}; //!< No stage failed. A cancelled request is ok; terminalReasons says cancelled.
    std::string error;

    //! Per-stage report, keyed by stage id. Collected after finish(), before reset(), so a
    //! caller sees it whether or not the request succeeded. A stage whose diagnostics() throws
    //! has no entry, and the request fails.
    nlohmann::json stageDiagnostics = nlohmann::json::object();
};

class StageRegistry;

/*!
 * @brief L2. Drives one MultiStageConfig.
 *
 * The only C++ entry point for running a topology. It owns admission, each seat's frozen
 * Route, the lane streams and the step loop. It does not know that omni exists:
 * every model family is a set of values in the config it was handed.
 *
 * Drives one static cohort at a time: submit() up to the cohort limit, run(), then take().
 *
 * A topology of one stream_lane runs on the caller's thread. With several, each lane gets a
 * thread of its own, so stages on different lanes overlap; an edge between lanes is a
 * chunk_stream, and the executor carries it across.
 */
class MultiStageRuntime
{
public:
    MultiStageRuntime();
    ~MultiStageRuntime();

    MultiStageRuntime(MultiStageRuntime const&) = delete;
    MultiStageRuntime& operator=(MultiStageRuntime const&) = delete;

    /*!
     * @brief Parse, validate, build every stage and claim all device memory.
     *
     * Throws naming the stage on any failure; a partially constructed runtime is never
     * handed back. @p runners defaults to builtinRunners(); it is not read after load() returns.
     */
    void load(std::string const& configRoot, SharedResources& shared, StageRegistry const* runners = nullptr);

    //! How long every lane with work left may sit waiting on another, with nothing moving, before
    //! run() fails the cohort as stuck. A lane inside a step never counts as waiting.
    void setStallGrace(std::chrono::milliseconds grace) noexcept
    {
        mStallGrace = grace;
    }

    //! load() for a config the caller parsed and may have adjusted. Paths still resolve
    //! against @p configRoot.
    void load(MultiStageConfig config, std::string const& configRoot, SharedResources& shared,
        StageRegistry const* runners = nullptr);

    //! What load() checks of a validated config before it builds a stage: each entry against its
    //! runner's declaration in @p runners. validate() has already checked the lanes and every edge
    //! between them. Touches no device.
    static void checkLoadable(MultiStageConfig const& config, StageRegistry const& runners);

    MultiStageConfig const& config() const noexcept
    {
        return mConfig;
    }

    //! The stage built for @p stageId, for a caller that knows its runner and wants more than
    //! IStage offers, such as a backbone's aggregate metrics. Null for an id the config lacks.
    IStage const* stage(std::string const& stageId) const noexcept;

    /*!
     * @brief Seat one request in the cohort: resolve the route, admit each stage.
     *
     * Refused when the cohort is full or this request resolves a different route than the
     * seated ones.
     *
     * Pure CPU. Returns nullptr and fills @p error when the request cannot be served,
     * which is the cheap place to fail -- no GPU work has happened yet.
     *
     * @param payload Keyed by fully-qualified request field ("request:messages"). What the
     *                request supplies is derived from what it carries, so a topology cannot
     *                route around a modality the caller declared but did not bring. The
     *                storage behind each value is borrowed until take().
     */
    RequestSlot* submit(PortBindings const& payload, Sinks const& sinks, std::string& error);

    /*!
     * @brief Drive every admitted request to completion, one response per seat.
     *
     * Responses come back in admission order, once the whole cohort is done. Members share one step loop, so a
     * stage that batches sees them together; submit() caps the cohort at one on a route through a stage that does
     * not. Each member's abandon token is polled at every step. A member that is cancelled, whose prepare(),
     * finish() or diagnostics() throws, or whose stage returns kFailed does not stop the others; an exception from
     * stepCohort() fails every live member. A member whose every stage is done is no longer live, even before the
     * round that finished it ends, and every lane still running then finishes its stages for the member, so its
     * terminals end while its cohort-mates still run. A member that ends any other way is finished when the cohort
     * is done.
     */
    std::vector<Response> run();

    //! Request cancellation. Safe from another thread; the step loop observes it at the
    //! next abandon point. Reaches EVERY active stage, not just the first one.
    void cancel(RequestSlot& slot) noexcept;

    //! Reset every stage and release every seat, whether or not run() was called. A cohort
    //! that never ran gets no finish().
    void take();

private:
    //! One CUDA stream per stream_lane.
    struct Lane
    {
        cudaStream_t stream{nullptr};
        //! Null on a single-lane topology, whose stages run on the caller's thread.
        std::unique_ptr<LaneWorker> worker;
    };

    /*!
     * @brief One port read on another lane, for one cohort row.
     *
     * Each lane reads and writes only its own stages' port tables. The producer's lane publishes
     * how much of the port is written; the consumer's lane binds that much into the consumer's
     * table. A port that crosses lanes is append-only: its buffer may not move.
     */
    struct Feed
    {
        int32_t producer{-1};
        int32_t consumer{-1};
        std::string port;
        std::string inputName;
        ChunkStream stream;
        //! Device ports only: orders the consumer's stream after the producer's writes.
        std::unique_ptr<DeviceHandoff> handoff;
        //! On the current request's route.
        bool active{false};

        // Producer lane.
        bool started{false};
        bool closed{false};
        int64_t published{0};
        //! The demand last seen when the producer was held back, so a change wakes it.
        int64_t demandSeen{-1};
        //! Request the handoff was last published for; the next request's writes wait for its release.
        uint64_t epoch{0};
        //! The value as first published. Written before the release that makes the stream show a
        //! count or an end, and read on the consumer lane only after seeing one.
        PortValue prototype;

        //! What the consumer needs next (IStage::inputDemand), stored by the consumer's lane.
        std::atomic<int64_t> demand{-1};

        // Consumer lane.
        int64_t seenCount{-1};
        StreamEnd seenEnd{StreamEnd::kOpen};
        bool acquired{false};
        PortValue bound;
    };

    /*!
     * @brief What the lanes of one run() share.
     *
     * A (stage, member) status or prepared flag is written only by the lane of that stage. A
     * member's outcome is written once: by the lane that finishes its last stage, or by whichever
     * lane ends it first.
     */
    struct LaneRun
    {
        size_t cohort{0};
        std::vector<StageStatus> status;
        std::vector<char> prepared;
        //! Per stage and member, set by the stage's lane when the member ended with that stage unfinished.
        std::vector<char> unfinished;
        //! Per stage and member, set by the stage's lane once it has finished the member there. Read by the caller's
        //! thread only after every lane has returned.
        std::vector<char> finished;
        //! 0 while the member runs, else its FinishReason plus one.
        std::unique_ptr<std::atomic<uint8_t>[]> outcome;
        //! Stages on the member's route that have not finished it yet.
        std::unique_ptr<std::atomic<int32_t>[]> remaining;
        std::mutex errorMutex;
        std::vector<std::string> errors;
    };

    /*!
     * @brief Everything one admitted request owns.
     *
     * Port tables and exits are per seat, so one member cannot overwrite another's published
     * ports before a consumer has read them.
     */
    struct Seat
    {
        std::unique_ptr<RequestSlot> slot;
        //! Per stage, index-aligned with mConfig.stages.
        std::vector<PortBindings> bindings;
        //! This request's text, audio, and video channels.
        Sinks sinks;
    };

    //! How many requests may share a cohort on @p route. The narrowest stage the route
    //! actually activates decides; a stage the route pruned cannot constrain it.
    int32_t cohortLimit(Route const& route) const noexcept;

    //! Stop the lane threads; their streams stay.
    void joinLanes() noexcept;
    //! joinLanes(), then destroy the streams.
    void destroyLanes() noexcept;
    StageExecContext contextFor(Seat& seat, int32_t stageIndex);
    //! finish() every active stage for every seat it has not finished, then collect each seat's report. @p finished
    //! is per stage and member.
    void finishAll(
        std::vector<FinishReason> const& reasons, std::vector<char> const& finished, std::vector<Response>& responses);
    //! finish() one stage for every seat it has not finished, publishing what that hands downstream.
    void finishStage(int32_t stageIndex, std::vector<FinishReason> const& reasons, std::vector<char> const& finished,
        std::vector<Response>& responses);
    //! finish() one stage for one seat and publish what that hands downstream on its own lane: empty when it
    //! returned, else what it threw after the stage's name.
    std::string finishMember(int32_t stageIndex, size_t member, FinishReason reason);
    //! Each seat's stage diagnostics and terminal reasons, after every finish().
    void collectReports(std::vector<FinishReason> const& reasons, std::vector<Response>& responses);
    //! Append @p message to the error of seat @p member's response, which fails it.
    void failMember(std::vector<Response>& responses, size_t member, std::string const& message) const;
    //! prepare() stage @p index for one seat: empty when it returned, else what it threw after the stage's name.
    std::string prepareStage(size_t index, StageExecContext& ctx);
    //! stepCohort() stage @p index; whatever it throws comes back as a std::runtime_error after the stage's name.
    void stepStage(size_t index, std::vector<StageExecContext*> const& handles, std::vector<StageStatus>& results);
    //! The error of a step of stage @p index that returned kFailed for @p slot's request.
    std::string stepFailure(size_t index, RequestSlot const& slot) const;
    //! True once every input with an edge into this stage on the seat's route has a binding.
    bool inputsReady(int32_t stageIndex, Seat const& seat) const;

    // ---- several lanes ----
    //! A worker per lane and a feed per cross-lane edge for every cohort row.
    void buildLanes();
    //! run() for a topology of several lanes.
    std::vector<Response> runOnLanes();
    //! One lane's step loop: its own stages for every member, until every member has an outcome. It finishes its
    //! stages for a member as soon as it has let the member go and every stage of the member has returned kDone.
    void runLane(int32_t laneIndex, LaneRun& run);
    //! On @p laneIndex's thread: finish that lane's stages for @p member, in route order, and release what they read
    //! of it from other lanes. A failure is the member's alone.
    void finishOnLane(int32_t laneIndex, size_t member, LaneRun& run);
    //! The device windows @p consumer took for @p member from other lanes, released for the next request's writes.
    void releaseHandoffs(int32_t consumer, size_t member);
    //! Bind what other lanes published into this lane's tables. True when a binding changed.
    bool receiveFeeds(int32_t laneIndex, LaneRun& run);
    //! Publish what @p producer wrote for @p member to the lanes that read it.
    void publishFeeds(int32_t producer, size_t member, bool final);
    //! True when a feed this lane reads moved since it last looked, or a reader of what it
    //! produces asked for more since it was held back.
    bool feedsMoved(int32_t laneIndex) const;
    //! True when @p producer's outputs already lead every reader that states a demand by its max_lead.
    bool aheadOfReaders(int32_t producer, std::vector<size_t> const& members);
    //! Store what @p consumer now needs of each input it reads from another lane, and wake the producers.
    void reportDemand(int32_t consumer, size_t member, bool done);
    //! Record that @p member ended with @p reason unless its outcome is already set; true when this call set
    //! it. A member that did not complete is abandoned. Either way every lane is woken, since each lets the member
    //! go, or finishes it, on its own.
    bool endMember(LaneRun& run, size_t member, FinishReason reason, std::string const& error);
    //! Wake every parked lane to look at its members again.
    void wakeLanes();
    int32_t laneOf(int32_t stageIndex) const noexcept
    {
        return mConfig.stages[static_cast<size_t>(stageIndex)].streamLane;
    }

    MultiStageConfig mConfig;
    std::string mConfigRoot;
    std::vector<std::unique_ptr<IStage>> mStages;
    //! Per stage, the width it is built and admitted at.
    std::vector<int32_t> mStageWidths;
    std::vector<Lane> mLanes;
    //! One entry per in-flight request, in admission order. A seat's index is its batchSlot,
    //! which is what a stage keying per-request state off ctx.slot->batchSlot indexes by.
    std::vector<Seat> mSeats;
    uint64_t mNextRequestId{1};
    //! Per cohort row, one per cross-lane edge in the config. Empty on a single-lane topology.
    std::vector<std::vector<std::unique_ptr<Feed>>> mFeeds;
    std::unique_ptr<StallWatch> mStallWatch;
    std::chrono::milliseconds mStallGrace{5000};
};

} // namespace multiStage
} // namespace rt
} // namespace trt_edgellm
