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

#include "runtime/multiStage/multiStageRuntime.h"

#include "common/checkMacros.h"
#include "common/logger.h"
#include "profiling/timer.h"
#include "runtime/multiStage/route.h"
#include "runtime/multiStage/stageRegistry.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cuda_runtime_api.h>
#include <exception>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace trt_edgellm
{
namespace rt
{
namespace multiStage
{

namespace
{

std::string where(StageConfig const& stage)
{
    return "stage '" + stage.id + "': ";
}

std::string resolveArtifactDir(std::string const& configRoot, StageConfig const& stage)
{
    if (stage.artifact.empty())
    {
        return {};
    }
    auto const dir = (std::filesystem::path(configRoot) / stage.artifact).lexically_normal();
    ELLM_CHECK(
        std::filesystem::is_directory(dir), where(stage) + "artifact directory '" + dir.string() + "' does not exist");
    return dir.string();
}

//! Qualified request keys the resolved route will read. Anything a request carries outside
//! this set was carried for nothing.
std::vector<std::string> readRequestKeys(Route const& route)
{
    std::vector<std::string> keys;
    for (auto const& edge : route.edges())
    {
        if (edge.producer < 0)
        {
            keys.push_back("request:" + edge.port);
        }
    }
    return keys;
}

//! Whether any stage in the topology names @p requestKey, whether or not it is on this route.
//! This is what separates "this deployment cannot do that" from "you asked for a subset".
bool anyStageReads(MultiStageConfig const& config, std::string const& requestKey)
{
    for (auto const& stage : config.stages)
    {
        for (auto const& input : stage.inputs)
        {
            auto const ref = parseSourceRef(input.from);
            if (ref.fromRequest && "request:" + ref.requestField == requestKey)
            {
                return true;
            }
        }
    }
    return false;
}

std::string joinQuoted(std::vector<std::string> const& keys)
{
    std::string out;
    for (auto const& key : keys)
    {
        out += (out.empty() ? "'" : ", '") + key + "'";
    }
    return out;
}

//! Bind the caller's payload to the inputs that read it. Request-sourced edges carry the
//! bare field in `port`; the payload is keyed by the qualified name the config spells.
void publishRequestInputs(RequestSlot const& slot, std::vector<PortBindings>& bindings)
{
    for (auto const& edge : slot.route.edges())
    {
        if (edge.producer >= 0)
        {
            continue;
        }
        auto const* value = slot.payload.find("request:" + edge.port);
        if (value != nullptr)
        {
            bindings[static_cast<size_t>(edge.consumer)].bind(edge.inputName, *value);
        }
    }
}

//! Bind a producer's port values to the inputs on its own lane that consume them; the lanes
//! carry the rest.
void publishOutputs(int32_t producer, Route const& route, std::vector<PortBindings>& bindings)
{
    for (auto const& edge : route.edges())
    {
        if (edge.producer != producer || edge.crossLane)
        {
            continue;
        }
        auto const* value = bindings[static_cast<size_t>(producer)].find(edge.port);
        if (value != nullptr)
        {
            bindings[static_cast<size_t>(edge.consumer)].bind(edge.inputName, *value);
        }
    }
}

//! Only built on the stall path, where one more string costs nothing.
std::string blockedStages(
    MultiStageConfig const& config, std::vector<int32_t> const& order, std::vector<StageStatus> const& status)
{
    std::string names;
    for (auto const stageIndex : order)
    {
        auto const index = static_cast<size_t>(stageIndex);
        if (status[index] == StageStatus::kDone)
        {
            continue;
        }
        names += (names.empty() ? "" : ", ") + ("'" + config.stages[index].id + "'");
    }
    return names;
}

} // namespace

namespace
{

//! The width a stage is built and admitted at: max_batch when its runner batches, 1 otherwise.
int32_t stageWidth(StageConfig const& stage, RunnerDecl const& decl) noexcept
{
    return decl.batches ? std::max(stage.maxBatch, 1) : 1;
}

//! Above any count a port reaches; a feed only checks that counts never run backwards.
constexpr int64_t kUnboundedCount = int64_t{1} << 40;
//! How long a parked lane sleeps before looking again on its own; a publish or a cancel wakes it sooner.
constexpr std::chrono::milliseconds kParkTimeout{50};

bool livesOnDevice(PortKind kind) noexcept
{
    return kind == PortKind::kEmbeds || kind == PortKind::kHidden;
}

} // namespace

int32_t MultiStageRuntime::cohortLimit(Route const& route) const noexcept
{
    // route.order() holds only active stages, so a text-only request is not capped by the vocoder's width.
    int32_t width = std::numeric_limits<int32_t>::max();
    for (auto const stageIndex : route.order())
    {
        width = std::min(width, mStageWidths[static_cast<size_t>(stageIndex)]);
    }
    return std::max(width, 1);
}

/*!
 * @brief One binding table per stage, handed to it as both @c in and @c out.
 *
 * A producer writes its outputs under the port id; the executor then copies them into
 * the consumer's table under the consumer's input name. Two key spaces, one table,
 * because a seat owns exactly one PortBindings per stage.
 *
 * A stage receives a sink only for a terminal port it emits itself, so it learns whether
 * it has an exit without learning anything about the topology around it.
 */
StageExecContext MultiStageRuntime::contextFor(Seat& seat, int32_t stageIndex)
{
    auto const index = static_cast<size_t>(stageIndex);
    auto const& stage = mConfig.stages[index];

    StageExecContext ctx;
    ctx.slot = seat.slot.get();
    ctx.in = &seat.bindings[index];
    ctx.out = &seat.bindings[index];
    ctx.stream = mLanes[static_cast<size_t>(stage.streamLane)].stream;

    for (auto const& port : stage.emits)
    {
        if (!port.terminal)
        {
            continue;
        }
        if (port.kind == PortKind::kAudio)
        {
            ctx.audioSink = seat.sinks.audio;
        }
        else if (port.kind == PortKind::kImage)
        {
            ctx.videoSink = seat.sinks.video;
        }
        else
        {
            ctx.textSink = seat.sinks.text;
        }
    }
    return ctx;
}

bool MultiStageRuntime::inputsReady(int32_t stageIndex, Seat const& seat) const
{
    auto const& bindings = seat.bindings[static_cast<size_t>(stageIndex)];
    for (auto const& edge : seat.slot->route.edges())
    {
        if (edge.consumer != stageIndex)
        {
            continue;
        }
        if (bindings.find(edge.inputName) == nullptr)
        {
            return false;
        }
    }
    return true;
}

void MultiStageRuntime::joinLanes() noexcept
{
    mFeeds.clear();
    mStallWatch.reset();
    for (auto& lane : mLanes)
    {
        lane.worker.reset();
    }
}

void MultiStageRuntime::destroyLanes() noexcept
{
    joinLanes();
    for (auto& lane : mLanes)
    {
        if (lane.stream != nullptr)
        {
            cudaStreamDestroy(lane.stream);
        }
    }
    mLanes.clear();
}

MultiStageRuntime::MultiStageRuntime() = default;

MultiStageRuntime::~MultiStageRuntime()
{
    // Reverse of load(). A stage is torn down with no lane thread left to step it, and before the
    // streams it records work on.
    mSeats.clear();
    joinLanes();
    mStages.clear();
    destroyLanes();
}

void MultiStageRuntime::checkLoadable(MultiStageConfig const& config, StageRegistry const& runners)
{
    validateRunners(config, runners);
}

void MultiStageRuntime::load(std::string const& configRoot, SharedResources& shared, StageRegistry const* runners)
{
    load(MultiStageConfig::load(configRoot), configRoot, shared, runners);
}

void MultiStageRuntime::load(
    MultiStageConfig config, std::string const& configRoot, SharedResources& shared, StageRegistry const* runners)
{
    ELLM_CHECK(mStages.empty(), "MultiStageRuntime::load called twice");

    mConfig = std::move(config);
    validate(mConfig, configRoot);
    auto const& table = runners != nullptr ? *runners : builtinRunners();
    checkLoadable(mConfig, table);
    mConfigRoot = configRoot;
    // validateRunners() found every stage's runner in the table.
    mStageWidths.clear();
    for (auto const& stage : mConfig.stages)
    {
        mStageWidths.push_back(stageWidth(stage, table.find(stage.runner)->decl));
    }

    try
    {
        int32_t lanes = 1;
        for (auto const& stage : mConfig.stages)
        {
            lanes = std::max(lanes, stage.streamLane + 1);
        }
        mLanes.resize(static_cast<size_t>(lanes));
        // A lane further downstream is closer to the output a listener waits for, so it outranks
        // the lanes feeding it; one lane keeps the default priority.
        int32_t leastPriority = 0;
        int32_t greatestPriority = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&leastPriority, &greatestPriority));
        for (size_t index = 0; index < mLanes.size(); ++index)
        {
            int32_t const priority
                = lanes > 1 ? std::max(greatestPriority, leastPriority - static_cast<int32_t>(index)) : leastPriority;
            CUDA_CHECK(cudaStreamCreateWithPriority(&mLanes[index].stream, cudaStreamNonBlocking, priority));
        }

        mStages.resize(mConfig.stages.size());
        mSeats.clear();

        // Declaration order. Nothing at init may reach a sibling stage, so the topological
        // order Route computes per request buys nothing here.
        for (size_t i = 0; i < mConfig.stages.size(); ++i)
        {
            auto const& stage = mConfig.stages[i];
            try
            {
                StageInitContext init;
                init.config = &stage;
                init.artifactDir = resolveArtifactDir(configRoot, stage);
                init.shared = &shared;
                init.stream = mLanes[static_cast<size_t>(stage.streamLane)].stream;
                // Not stage.maxBatch: a runner that does not batch is never handed a second member.
                init.maxBatch = mStageWidths[i];
                init.maxSeq = stage.maxSeq;

                mStages[i] = table.find(stage.runner)->create(init);
                ELLM_CHECK(mStages[i] != nullptr, "runner '" + stage.runner + "' built no stage");
                mStages[i]->preallocate();
            }
            catch (std::exception const& error)
            {
                ELLM_CHECK(false, where(stage) + error.what());
            }
        }

        if (lanes > 1)
        {
            buildLanes();
        }
        LOG_INFO("multistage topology '%s': %zu stages on %d lane(s)", mConfig.label.c_str(), mStages.size(), lanes);
    }
    catch (...)
    {
        // Nothing half-built escapes: stop the lanes, drop the stages, then the streams.
        joinLanes();
        mStages.clear();
        mStageWidths.clear();
        mSeats.clear();
        destroyLanes();
        mConfig = MultiStageConfig{};
        mConfigRoot.clear();
        throw;
    }
}

RequestSlot* MultiStageRuntime::submit(PortBindings const& payload, Sinks const& sinks, std::string& error)
{
    error.clear();
    if (mStages.empty())
    {
        error = "MultiStageRuntime::submit before load()";
        return nullptr;
    }

    try
    {
        auto const wanted = sinks.attachedTerminals(mConfig);
        if (wanted.empty())
        {
            error = "no sink attached; a request with no reachable terminal has nothing to produce";
            return nullptr;
        }

        RequestCapabilities capabilities;
        capabilities.suppliedRequestKeys = payload.names();

        Route route;
        if (!Route::resolve(mConfig, wanted, capabilities, route, error))
        {
            return nullptr;
        }

        // A carried-but-unread input is the quietest way to get a wrong answer: the request
        // succeeds, the modality simply never happened. Refuse what this deployment cannot
        // serve; only warn when the field exists but the caller's sink choice pruned it.
        {
            auto const read = readRequestKeys(route);
            std::vector<std::string> unserved;
            std::vector<std::string> pruned;
            for (auto const& key : capabilities.suppliedRequestKeys)
            {
                if (std::find(read.begin(), read.end(), key) != read.end())
                {
                    continue;
                }
                (anyStageReads(mConfig, key) ? pruned : unserved).push_back(key);
            }
            if (!unserved.empty())
            {
                error = "no stage in topology '" + mConfig.label + "' reads " + joinQuoted(unserved)
                    + "; this deployment cannot serve that input";
                return nullptr;
            }
            if (!pruned.empty())
            {
                LOG_WARNING("request carries %s, which only stages outside the resolved route read; ignored",
                    joinQuoted(pruned).c_str());
            }
        }

        if (static_cast<int32_t>(mSeats.size()) >= cohortLimit(route))
        {
            error = "cohort is full at " + std::to_string(mSeats.size())
                + " requests; the narrowest stage on this route is that wide";
            return nullptr;
        }

        // Route::fingerprint() is the batching key: members that resolved different subgraphs
        // would each need their own stage order, and a stage would see a cohort whose members
        // do not all want the step it is about to take.
        if (!mSeats.empty() && route.fingerprint() != mSeats.front().slot->route.fingerprint())
        {
            error
                = "this request resolves a different route than the cohort already admitted; "
                  "only requests with the same active subgraph may share a batch";
            return nullptr;
        }

        Seat seat;
        seat.bindings.resize(mConfig.stages.size());
        seat.sinks = sinks;
        seat.slot = std::make_unique<RequestSlot>();
        seat.slot->requestId = mNextRequestId;
        seat.slot->batchSlot = static_cast<int32_t>(mSeats.size());
        seat.slot->route = std::move(route);
        seat.slot->payload = payload;

        // Before admission, so a stage may reject on what the request actually carries
        // rather than discovering it one prepare() too late.
        publishRequestInputs(*seat.slot, seat.bindings);

        for (auto const stageIndex : seat.slot->route.order())
        {
            auto const index = static_cast<size_t>(stageIndex);
            auto const& stage = mConfig.stages[index];
            auto ctx = contextFor(seat, stageIndex);
            std::string reason;
            bool admitted = false;
            try
            {
                admitted = mStages[index]->admit(ctx, reason);
            }
            catch (std::exception const& admitError)
            {
                error = where(stage) + admitError.what();
                return nullptr;
            }
            catch (...)
            {
                error = where(stage) + "unknown exception in admit()";
                return nullptr;
            }
            if (!admitted)
            {
                // admit() does no GPU work, and the seat dies with its bindings, so nothing
                // has to be unwound before the caller sees the refusal.
                error = where(stage) + "refused the request: " + reason;
                return nullptr;
            }
        }

        // The route is frozen from here: the step loop is its only reader.
        mSeats.push_back(std::move(seat));
        ++mNextRequestId;
        return mSeats.back().slot.get();
    }
    catch (std::exception const& admissionError)
    {
        error = admissionError.what();
        return nullptr;
    }
    catch (...)
    {
        error = "unknown exception in submit()";
        return nullptr;
    }
}

std::vector<Response> MultiStageRuntime::run()
{
    ELLM_CHECK(!mSeats.empty(), "run() with nothing admitted");
    if (mLanes.size() > 1)
    {
        return runOnLanes();
    }

    auto const cohort = mSeats.size();
    auto const stageCount = mConfig.stages.size();
    // submit() proved every member resolved the same subgraph, so one order covers the cohort.
    auto const& order = mSeats.front().slot->route.order();

    std::vector<Response> responses(cohort);
    for (size_t member = 0; member < cohort; ++member)
    {
        responses[member].requestId = mSeats[member].slot->requestId;
    }

    // Per stage, per member. prepare() reads the stage's inputs, so it cannot run before the
    // producers of those inputs have published; deferring it to the first round in which the
    // member is ready is what lets a topology deeper than one stage run at all.
    std::vector<StageStatus> status(stageCount * cohort, StageStatus::kMore);
    std::vector<char> prepared(stageCount * cohort, 0);
    auto const at
        = [cohort](int32_t stageIndex, size_t member) { return static_cast<size_t>(stageIndex) * cohort + member; };

    std::vector<FinishReason> reasons(cohort, FinishReason::kCompleted);
    // Cleared once a member is cancelled, fails or finishes: it stops being stepped, but the others
    // keep going, and every seat is still finished.
    std::vector<char> live(cohort, 1);
    // Route stages each member has not finished. A member leaves the live set the moment its last one
    // is done, so a cohort-mate's throw later in the same round cannot rewrite its outcome.
    std::vector<size_t> remaining(cohort, order.size());
    // Per stage and member, set when a member is finished before the cohort ends.
    std::vector<char> finished(stageCount * cohort, 0);

    // Reserved once so the per-round clear() and push_back() calls reuse their storage.
    std::vector<size_t> members;
    std::vector<StageExecContext> contexts;
    std::vector<StageExecContext*> handles;
    std::vector<StageStatus> results;
    members.reserve(cohort);
    contexts.reserve(cohort);
    handles.reserve(cohort);
    results.reserve(cohort);

    auto const retire = [&](size_t member, FinishReason reason) {
        live[member] = 0;
        reasons[member] = reason;
        for (auto const stageIndex : order)
        {
            status[at(stageIndex, member)] = StageStatus::kDone;
        }
    };

    try
    {
        int32_t iteration = 0;

        while (true)
        {
            bool progressed = false;

            // Topological order, so within one round every producer is stepped before the
            // consumers that read it. A consumer that still reports kBlocked has simply not
            // been given enough yet, and the next round is what advances its producer.
            for (auto const stageIndex : order)
            {
                auto const index = static_cast<size_t>(stageIndex);

                members.clear();
                contexts.clear();
                for (size_t member = 0; member < cohort; ++member)
                {
                    if (live[member] == 0)
                    {
                        continue;
                    }
                    if (mSeats[member].slot->abandon.requested())
                    {
                        retire(member, FinishReason::kCancelled);
                        continue;
                    }
                    if (status[at(stageIndex, member)] == StageStatus::kDone)
                    {
                        continue;
                    }
                    if (prepared[at(stageIndex, member)] == 0)
                    {
                        if (!inputsReady(stageIndex, mSeats[member]))
                        {
                            continue;
                        }
                        auto prepareCtx = contextFor(mSeats[member], stageIndex);
                        auto failure = prepareStage(index, prepareCtx);
                        if (!failure.empty())
                        {
                            responses[member].error = std::move(failure);
                            retire(member, FinishReason::kFailed);
                            progressed = true;
                            continue;
                        }
                        publishOutputs(stageIndex, mSeats[member].slot->route, mSeats[member].bindings);
                        prepared[at(stageIndex, member)] = 1;
                        progressed = true;
                    }
                    members.push_back(member);
                }

                if (members.empty())
                {
                    continue;
                }

                // contexts is filled first and only then addressed, because push_back may
                // reallocate and every handle would point at freed storage.
                for (auto const member : members)
                {
                    contexts.push_back(contextFor(mSeats[member], stageIndex));
                }
                handles.clear();
                for (auto& ctx : contexts)
                {
                    handles.push_back(&ctx);
                }
                results.assign(members.size(), StageStatus::kFailed);
                stepStage(index, handles, results);

                for (size_t i = 0; i < members.size(); ++i)
                {
                    auto const member = members[i];
                    status[at(stageIndex, member)] = results[i];
                    if (results[i] == StageStatus::kDone && --remaining[member] == 0)
                    {
                        live[member] = 0;
                    }
                    if (results[i] == StageStatus::kFailed)
                    {
                        responses[member].error = stepFailure(index, *mSeats[member].slot);
                        LOG_ERROR("multistage request %llu failed: %s",
                            static_cast<unsigned long long>(mSeats[member].slot->requestId),
                            responses[member].error.c_str());
                        retire(member, FinishReason::kFailed);
                        continue;
                    }
                    // Publish only after the whole cohort has stepped: a batched call writes
                    // every member's output, and a consumer must not read one mid-flight.
                    publishOutputs(stageIndex, mSeats[member].slot->route, mSeats[member].bindings);
                    if (results[i] != StageStatus::kBlocked)
                    {
                        progressed = true;
                    }
                    // A stage that sees the cancel inside its own step() returns normally with what
                    // it had, so without this read a cancel landing in the last stepped stage
                    // reads as kCompleted.
                    if (mSeats[member].slot->abandon.requested())
                    {
                        retire(member, FinishReason::kCancelled);
                    }
                }

                // A member this step left with every stage done is finished now rather than when the cohort is:
                // after the read above, so that a cancel seen in its last step still reads as one, and after every
                // member's outputs from the step are published.
                for (auto const member : members)
                {
                    if (remaining[member] != 0)
                    {
                        continue;
                    }
                    for (auto const routeStage : order)
                    {
                        auto const failure = finishMember(routeStage, member, reasons[member]);
                        finished[at(routeStage, member)] = 1;
                        if (!failure.empty())
                        {
                            failMember(responses, member, failure);
                        }
                    }
                }
            }

            if (std::none_of(live.begin(), live.end(), [](char isLive) { return isLive != 0; }))
            {
                break;
            }

            if (!progressed)
            {
                // Nothing prepared and nothing stepped, so the next round would repeat this
                // one exactly. Either a producer stopped short of what a consumer needs, or
                // an input no stage produces was left unbound.
                for (size_t member = 0; member < cohort; ++member)
                {
                    if (live[member] == 0)
                    {
                        continue;
                    }
                    std::vector<StageStatus> memberStatus(stageCount, StageStatus::kDone);
                    for (auto const stageIndex : order)
                    {
                        memberStatus[static_cast<size_t>(stageIndex)] = status[at(stageIndex, member)];
                    }
                    responses[member].error = "no stage made progress in iteration " + std::to_string(iteration)
                        + "; still blocked: " + blockedStages(mConfig, order, memberStatus);
                    retire(member, FinishReason::kFailed);
                }
                break;
            }
            ++iteration;
        }
    }
    catch (std::exception const& error)
    {
        // A throw cannot be pinned on one member: stepCohort() is one call for all of them.
        for (size_t member = 0; member < cohort; ++member)
        {
            if (live[member] != 0)
            {
                responses[member].error = error.what();
                retire(member, FinishReason::kFailed);
            }
        }
    }
    catch (...)
    {
        for (size_t member = 0; member < cohort; ++member)
        {
            if (live[member] != 0)
            {
                responses[member].error = "unknown exception on the step path";
                retire(member, FinishReason::kFailed);
            }
        }
    }

    // Reached from every exit above, including the two catches: a stage that never gets
    // finish() never emits its terminating chunk, and the caller waits forever.
    finishAll(reasons, finished, responses);
    for (size_t member = 0; member < cohort; ++member)
    {
        responses[member].ok = reasons[member] != FinishReason::kFailed && responses[member].error.empty();
    }
    return responses;
}

IStage const* MultiStageRuntime::stage(std::string const& stageId) const noexcept
{
    for (size_t index = 0; index < mConfig.stages.size() && index < mStages.size(); ++index)
    {
        if (mConfig.stages[index].id == stageId)
        {
            return mStages[index].get();
        }
    }
    return nullptr;
}

void MultiStageRuntime::buildLanes()
{
    int32_t device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    std::vector<LaneWorker const*> workers;
    for (auto& lane : mLanes)
    {
        lane.worker = std::make_unique<LaneWorker>(device);
        workers.push_back(lane.worker.get());
    }
    mStallWatch = std::make_unique<StallWatch>(std::move(workers));

    // One row per member a cohort can hold, so a run never builds a feed.
    int32_t rows = 1;
    for (auto const width : mStageWidths)
    {
        rows = std::max(rows, width);
    }
    mFeeds.resize(static_cast<size_t>(rows));
    for (auto& feeds : mFeeds)
    {
        for (size_t consumer = 0; consumer < mConfig.stages.size(); ++consumer)
        {
            auto const& stage = mConfig.stages[consumer];
            for (auto const& input : stage.inputs)
            {
                auto const ref = parseSourceRef(input.from);
                if (ref.fromRequest)
                {
                    continue;
                }
                auto const producer = mConfig.stageIndex(ref.stageId);
                auto const& source = mConfig.stages[static_cast<size_t>(producer)];
                if (source.streamLane == stage.streamLane)
                {
                    continue;
                }
                auto feed = std::make_unique<Feed>();
                feed->producer = producer;
                feed->consumer = static_cast<int32_t>(consumer);
                feed->port = ref.portId;
                feed->inputName = input.name;
                auto* const signal = &mLanes[static_cast<size_t>(stage.streamLane)].worker->signal();
                feed->stream.bind(nullptr, kUnboundedCount, signal);
                auto const* port = source.findPort(ref.portId);
                if (port != nullptr && livesOnDevice(port->kind))
                {
                    feed->handoff = std::make_unique<DeviceHandoff>();
                    feed->handoff->bind(signal);
                }
                feeds.push_back(std::move(feed));
            }
        }
    }
}

std::vector<Response> MultiStageRuntime::runOnLanes()
{
    auto const cohort = mSeats.size();
    auto const stageCount = mConfig.stages.size();

    std::vector<Response> responses(cohort);
    LaneRun run;
    run.cohort = cohort;
    run.status.assign(stageCount * cohort, StageStatus::kMore);
    run.prepared.assign(stageCount * cohort, 0);
    run.unfinished.assign(stageCount * cohort, 0);
    run.finished.assign(stageCount * cohort, 0);
    run.outcome = std::make_unique<std::atomic<uint8_t>[]>(cohort);
    run.remaining = std::make_unique<std::atomic<int32_t>[]>(cohort);
    run.errors.assign(cohort, std::string{});
    for (size_t member = 0; member < cohort; ++member)
    {
        auto& seat = mSeats[member];
        responses[member].requestId = seat.slot->requestId;
        run.outcome[member].store(0, std::memory_order_relaxed);
        run.remaining[member].store(static_cast<int32_t>(seat.slot->route.order().size()), std::memory_order_relaxed);
        for (auto& feed : mFeeds[static_cast<size_t>(seat.slot->batchSlot)])
        {
            feed->active = std::any_of(
                seat.slot->route.edges().begin(), seat.slot->route.edges().end(), [&feed](RouteEdge const& edge) {
                    return edge.producer == feed->producer && edge.consumer == feed->consumer
                        && edge.inputName == feed->inputName;
                });
            feed->stream.rearm();
            feed->started = false;
            feed->closed = false;
            feed->published = 0;
            feed->demandSeen = -1;
            feed->demand.store(-1, std::memory_order_relaxed);
            feed->prototype = PortValue{};
            feed->seenCount = -1;
            feed->seenEnd = StreamEnd::kOpen;
            feed->acquired = false;
        }
        // A lane parked on another lane's output learns of a cancel only through its signal.
        seat.slot->abandon.onRequest([this]() {
            for (auto& lane : mLanes)
            {
                lane.worker->signal().notify();
            }
        });
    }

    bool const profiling = getProfilingEnabled();
    for (size_t lane = 0; lane < mLanes.size(); ++lane)
    {
        mLanes[lane].worker->launch([this, lane, &run]() { runLane(static_cast<int32_t>(lane), run); }, profiling);
    }
    // Sampled between the waits below rather than waited on, so lanes that finish return run() at once.
    mStallWatch->reset();
    // The members the stall check failed; sized only when it fires.
    std::vector<char> stallFailed;
    while (true)
    {
        bool idle = true;
        for (size_t laneIndex = 0; laneIndex < mLanes.size(); ++laneIndex)
        {
            auto& worker = *mLanes[laneIndex].worker;
            if (!worker.waitFor(std::chrono::milliseconds(10)))
            {
                idle = false;
                continue;
            }
            // Joined as soon as its job returns: a lane whose thread could not run the job never steps its stages,
            // and the other lanes wait for every member's outcome. One the route does not reach keeps none waiting.
            try
            {
                worker.join();
            }
            catch (std::exception const& error)
            {
                auto const& order = mSeats.front().slot->route.order();
                if (std::any_of(order.begin(), order.end(),
                        [&](int32_t stageIndex) { return laneOf(stageIndex) == static_cast<int32_t>(laneIndex); }))
                {
                    for (size_t member = 0; member < cohort; ++member)
                    {
                        endMember(run, member, FinishReason::kFailed, error.what());
                    }
                }
            }
        }
        if (idle)
        {
            break;
        }
        if (stallFailed.empty() && mStallWatch->sample(mStallGrace, std::chrono::steady_clock::now()))
        {
            // Lanes park only on another lane's output and the graph has no cycles, so this is a
            // producer that stopped short of what its consumer waits for.
            stallFailed.assign(cohort, 0);
            for (size_t member = 0; member < cohort; ++member)
            {
                stallFailed[member] = endMember(run, member, FinishReason::kFailed,
                    "every lane with work left waited " + std::to_string(mStallGrace.count())
                        + " ms on another lane with nothing moving");
            }
        }
    }

    std::vector<FinishReason> reasons(cohort, FinishReason::kCompleted);
    for (size_t member = 0; member < cohort; ++member)
    {
        auto const outcome = run.outcome[member].load(std::memory_order_acquire);
        if (outcome != 0)
        {
            reasons[member] = static_cast<FinishReason>(outcome - 1);
        }
        responses[member].error = run.errors[member];
        if (!stallFailed.empty() && stallFailed[member] != 0)
        {
            // Each lane marked what it left unfinished as it let the member go.
            auto const& order = mSeats.front().slot->route.order();
            std::vector<StageStatus> memberStatus(stageCount, StageStatus::kDone);
            for (auto const stageIndex : order)
            {
                if (run.unfinished[static_cast<size_t>(stageIndex) * cohort + member] != 0)
                {
                    memberStatus[static_cast<size_t>(stageIndex)] = StageStatus::kMore;
                }
            }
            responses[member].error += "; still blocked: " + blockedStages(mConfig, order, memberStatus);
        }
    }

    // In route order, each on its own lane: finish() is where a producer completes what it hands
    // downstream, so the next stage's finish() reads it on the lane that receives it. The members whose
    // every stage completed were finished by their lanes already.
    for (auto const stageIndex : mSeats.front().slot->route.order())
    {
        auto const first = run.finished.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(stageIndex) * cohort);
        if (std::all_of(first, first + static_cast<std::ptrdiff_t>(cohort), [](char done) { return done != 0; }))
        {
            continue;
        }
        auto const laneIndex = laneOf(stageIndex);
        auto& worker = *mLanes[static_cast<size_t>(laneIndex)].worker;
        auto const note = [&](char const* what) {
            for (size_t member = 0; member < cohort; ++member)
            {
                if (run.finished[static_cast<size_t>(stageIndex) * cohort + member] != 0)
                {
                    continue;
                }
                auto& message = responses[member].error;
                message
                    += (message.empty() ? "" : "; ") + where(mConfig.stages[static_cast<size_t>(stageIndex)]) + what;
            }
        };
        bool reached = false;
        worker.launch(
            [this, stageIndex, laneIndex, &run, &reasons, &responses, &note, &reached]() {
                try
                {
                    receiveFeeds(laneIndex, run);
                }
                catch (std::exception const& error)
                {
                    note(error.what());
                }
                finishStage(stageIndex, reasons, run.finished, responses);
                reached = true;
                for (size_t member = 0; member < run.cohort; ++member)
                {
                    if (run.finished[static_cast<size_t>(stageIndex) * run.cohort + member] != 0)
                    {
                        continue;
                    }
                    publishFeeds(stageIndex, member, /*final=*/true);
                    releaseHandoffs(stageIndex, member);
                }
            },
            profiling);
        try
        {
            worker.join();
        }
        catch (std::exception const& error)
        {
            note(error.what());
        }
        if (!reached)
        {
            // The lane's thread never ran it, so the caller's does: finish() is what ends this stage's channels.
            finishStage(stageIndex, reasons, run.finished, responses);
        }
    }
    if (profiling)
    {
        // Lanes time into timers of their own; a caller reads the one on its thread, as on a single lane.
        for (auto& lane : mLanes)
        {
            gTimer.absorb(*lane.worker->laneTimer());
        }
    }
    collectReports(reasons, responses);
    for (size_t member = 0; member < cohort; ++member)
    {
        responses[member].ok = reasons[member] != FinishReason::kFailed && responses[member].error.empty();
    }
    return responses;
}

void MultiStageRuntime::runLane(int32_t laneIndex, LaneRun& run)
{
    auto const cohort = run.cohort;
    auto const& order = mSeats.front().slot->route.order();
    auto& lane = mLanes[static_cast<size_t>(laneIndex)];
    auto const at
        = [cohort](int32_t stageIndex, size_t member) { return static_cast<size_t>(stageIndex) * cohort + member; };

    std::vector<char> ended(cohort, 0);
    //! Members this lane let go of and has since finished its stages for.
    std::vector<char> settled(cohort, 0);
    std::vector<char> stepped(mConfig.stages.size(), 0);
    //! Stages this round held back for their readers (max_lead).
    std::vector<char> held(mConfig.stages.size(), 0);
    std::vector<size_t> members;
    std::vector<StageExecContext> contexts;
    std::vector<StageExecContext*> handles;
    std::vector<StageStatus> results;
    members.reserve(cohort);
    contexts.reserve(cohort);
    handles.reserve(cohort);
    results.reserve(cohort);
    bool const holdsStage
        = std::any_of(order.begin(), order.end(), [&](int32_t stageIndex) { return laneOf(stageIndex) == laneIndex; });

    // Stops this lane's stages for a member another lane ended or the caller cancelled.
    auto const live = [&](size_t member) {
        if (ended[member] != 0)
        {
            return false;
        }
        if (run.outcome[member].load(std::memory_order_acquire) == 0 && !mSeats[member].slot->abandon.requested())
        {
            return true;
        }
        endMember(run, member, FinishReason::kCancelled, {});
        ended[member] = 1;
        for (auto const stageIndex : order)
        {
            if (laneOf(stageIndex) == laneIndex)
            {
                auto& status = run.status[at(stageIndex, member)];
                run.unfinished[at(stageIndex, member)] = status != StageStatus::kDone;
                status = StageStatus::kDone;
            }
        }
        return false;
    };
    // Only a member whose every stage returned kDone is finished before the cohort ends: finish() for a member a
    // stage still holds may have to step it out, and a backbone steps its whole cohort to do so. A stage on another
    // lane may still return kDone for a member this lane let go of, so the check repeats until the lane stops.
    auto const finishable = [&](size_t member) {
        return ended[member] != 0 && settled[member] == 0 && run.remaining[member].load(std::memory_order_acquire) == 0;
    };
    auto const woken = [&]() {
        for (size_t member = 0; member < cohort; ++member)
        {
            if (ended[member] == 0
                && (run.outcome[member].load(std::memory_order_acquire) != 0
                    || mSeats[member].slot->abandon.requested()))
            {
                return true;
            }
            if (finishable(member))
            {
                return true;
            }
        }
        if (feedsMoved(laneIndex))
        {
            return true;
        }
        // A producer held back for its readers resumes when one of them asks for more. Only a held
        // producer is checked, so the producer-owned fields read here belong to this lane.
        for (size_t member = 0; member < cohort; ++member)
        {
            for (auto const& feed : mFeeds[static_cast<size_t>(mSeats[member].slot->batchSlot)])
            {
                if (held[static_cast<size_t>(feed->producer)] != 0 && ended[member] == 0 && feed->active
                    && !feed->closed && feed->demand.load(std::memory_order_acquire) != feed->demandSeen)
                {
                    return true;
                }
            }
        }
        return false;
    };

    try
    {
        // The previous request's readers have to be done with a window before this lane rewrites it.
        for (auto& feeds : mFeeds)
        {
            for (auto& feed : feeds)
            {
                if (feed->handoff != nullptr && laneOf(feed->producer) == laneIndex && feed->epoch != 0)
                {
                    feed->handoff->awaitRelease(lane.stream, feed->epoch);
                }
            }
        }

        while (true)
        {
            bool progressed = receiveFeeds(laneIndex, run);
            std::fill(held.begin(), held.end(), 0);
            for (auto const stageIndex : order)
            {
                if (laneOf(stageIndex) != laneIndex)
                {
                    continue;
                }
                auto const index = static_cast<size_t>(stageIndex);
                members.clear();
                contexts.clear();
                bool waiting = false;
                for (size_t member = 0; member < cohort; ++member)
                {
                    if (!live(member) || run.status[at(stageIndex, member)] == StageStatus::kDone)
                    {
                        continue;
                    }
                    if (run.prepared[at(stageIndex, member)] == 0)
                    {
                        if (!inputsReady(stageIndex, mSeats[member]))
                        {
                            waiting = true;
                            continue;
                        }
                        auto prepareCtx = contextFor(mSeats[member], stageIndex);
                        auto const failure = prepareStage(index, prepareCtx);
                        if (!failure.empty())
                        {
                            endMember(run, member, FinishReason::kFailed, failure);
                            reportDemand(stageIndex, member, /*done=*/true);
                            progressed = true;
                            continue;
                        }
                        publishOutputs(stageIndex, mSeats[member].slot->route, mSeats[member].bindings);
                        publishFeeds(stageIndex, member, /*final=*/false);
                        run.prepared[at(stageIndex, member)] = 1;
                        progressed = true;
                    }
                    members.push_back(member);
                }
                // A stage forms its cohort on its first step. Inputs from another lane can reach the
                // members in different rounds, so that step waits for all of them.
                if (members.empty() || (waiting && stepped[index] == 0))
                {
                    continue;
                }
                if (mConfig.stages[index].maxLead > 0 && aheadOfReaders(stageIndex, members))
                {
                    held[index] = 1;
                    continue;
                }

                for (auto const member : members)
                {
                    contexts.push_back(contextFor(mSeats[member], stageIndex));
                }
                handles.clear();
                for (auto& ctx : contexts)
                {
                    handles.push_back(&ctx);
                }
                results.assign(members.size(), StageStatus::kFailed);
                stepStage(index, handles, results);
                stepped[index] = 1;

                for (size_t i = 0; i < members.size(); ++i)
                {
                    auto const member = members[i];
                    run.status[at(stageIndex, member)] = results[i];
                    if (results[i] == StageStatus::kFailed)
                    {
                        endMember(run, member, FinishReason::kFailed, stepFailure(index, *mSeats[member].slot));
                        reportDemand(stageIndex, member, /*done=*/true);
                        continue;
                    }
                    publishOutputs(stageIndex, mSeats[member].slot->route, mSeats[member].bindings);
                    publishFeeds(stageIndex, member, /*final=*/results[i] == StageStatus::kDone);
                    reportDemand(stageIndex, member, /*done=*/results[i] == StageStatus::kDone);
                    if (results[i] != StageStatus::kBlocked)
                    {
                        progressed = true;
                    }
                    // Its last stage done, the member keeps its outcome whatever a cohort-mate does later.
                    // A cancel that landed during that step still reads as one, as on a single lane. One
                    // ended first elsewhere wakes the lanes too, since its stages can now be finished.
                    if (results[i] == StageStatus::kDone
                        && run.remaining[member].fetch_sub(1, std::memory_order_acq_rel) == 1
                        && !endMember(run, member,
                            mSeats[member].slot->abandon.requested() ? FinishReason::kCancelled
                                                                     : FinishReason::kCompleted,
                            {}))
                    {
                        wakeLanes();
                    }
                }
            }

            // The lane stays until every member has an outcome, even with nothing of its own left to step, since a
            // member another lane completes is finished here, on this lane's thread.
            bool open = false;
            for (size_t member = 0; member < cohort; ++member)
            {
                open = live(member) || open;
            }
            for (size_t member = 0; member < cohort; ++member)
            {
                if (finishable(member))
                {
                    settled[member] = 1;
                    finishOnLane(laneIndex, member, run);
                    progressed = true;
                }
            }
            if (!holdsStage || !open)
            {
                break;
            }
            if (progressed)
            {
                lane.worker->noteProgress();
            }
            else
            {
                lane.worker->park(woken, kParkTimeout);
            }
        }
    }
    catch (std::exception const& error)
    {
        // As on one lane: a throw from stepCohort() cannot be pinned on one member.
        for (size_t member = 0; member < cohort; ++member)
        {
            endMember(run, member, FinishReason::kFailed, error.what());
        }
    }
    catch (...)
    {
        for (size_t member = 0; member < cohort; ++member)
        {
            endMember(run, member, FinishReason::kFailed, "unknown exception on lane " + std::to_string(laneIndex));
        }
    }
}

bool MultiStageRuntime::receiveFeeds(int32_t laneIndex, LaneRun& run)
{
    bool changed = false;
    auto const stream = mLanes[static_cast<size_t>(laneIndex)].stream;
    for (size_t member = 0; member < run.cohort; ++member)
    {
        auto& seat = mSeats[member];
        for (auto& feed : mFeeds[static_cast<size_t>(seat.slot->batchSlot)])
        {
            if (!feed->active || laneOf(feed->consumer) != laneIndex)
            {
                continue;
            }
            auto const view = feed->stream.view();
            if (view.count == feed->seenCount && view.end == feed->seenEnd)
            {
                continue;
            }
            feed->seenCount = view.count;
            feed->seenEnd = view.end;
            // Nothing published yet, so the prototype is not this request's to read.
            if (view.count == 0 && view.end == StreamEnd::kOpen)
            {
                continue;
            }
            if (feed->handoff != nullptr && !feed->acquired && feed->prototype.data != nullptr)
            {
                ELLM_CHECK(feed->handoff->acquire(stream, seat.slot->requestId),
                    where(mConfig.stages[static_cast<size_t>(feed->producer)]) + "port '" + feed->port
                        + "' was published to another lane without its device handoff");
                feed->acquired = true;
            }
            feed->bound = feed->prototype;
            if (feed->bound.shape.empty())
            {
                feed->bound.shape.push_back(0);
            }
            feed->bound.shape.front() = view.count;
            feed->bound.complete = view.end != StreamEnd::kOpen;
            seat.bindings[static_cast<size_t>(feed->consumer)].bind(feed->inputName, feed->bound);
            changed = true;
        }
    }
    return changed;
}

void MultiStageRuntime::publishFeeds(int32_t producer, size_t member, bool final)
{
    if (mFeeds.empty())
    {
        return;
    }
    auto& seat = mSeats[member];
    auto const stream = mLanes[static_cast<size_t>(laneOf(producer))].stream;
    for (auto& feed : mFeeds[static_cast<size_t>(seat.slot->batchSlot)])
    {
        if (!feed->active || feed->producer != producer || feed->closed)
        {
            continue;
        }
        auto const* value = seat.bindings[static_cast<size_t>(producer)].find(feed->port);
        int64_t const rows = value != nullptr && !value->shape.empty() ? value->shape.front() : 0;
        bool const complete = value != nullptr && value->complete;
        if (!feed->started && value != nullptr && (rows > 0 || complete))
        {
            feed->prototype = *value;
            feed->started = true;
            if (feed->handoff != nullptr)
            {
                feed->handoff->publish(stream, seat.slot->requestId);
                feed->epoch = seat.slot->requestId;
            }
        }
        if (feed->started)
        {
            ELLM_CHECK(value != nullptr && value->data == feed->prototype.data,
                where(mConfig.stages[static_cast<size_t>(producer)]) + "port '" + feed->port
                    + "' moved its buffer while another lane reads it");
        }
        // A stage that is done produces nothing more, whether or not it said so on the port.
        if (complete || final)
        {
            feed->stream.close(StreamEnd::kCompleted, feed->started ? rows : 0);
            feed->closed = true;
        }
        else if (feed->started)
        {
            feed->stream.publish(rows);
            feed->published = rows;
        }
    }
}

bool MultiStageRuntime::feedsMoved(int32_t laneIndex) const
{
    for (auto const& seat : mSeats)
    {
        for (auto const& feed : mFeeds[static_cast<size_t>(seat.slot->batchSlot)])
        {
            if (!feed->active || laneOf(feed->consumer) != laneIndex)
            {
                continue;
            }
            auto const view = feed->stream.view();
            if (view.count != feed->seenCount || view.end != feed->seenEnd)
            {
                return true;
            }
        }
    }
    return false;
}

bool MultiStageRuntime::aheadOfReaders(int32_t producer, std::vector<size_t> const& members)
{
    auto const lead = static_cast<int64_t>(mConfig.stages[static_cast<size_t>(producer)].maxLead);
    bool held = false;
    for (auto const member : members)
    {
        for (auto& feed : mFeeds[static_cast<size_t>(mSeats[member].slot->batchSlot)])
        {
            if (!feed->active || feed->producer != producer || feed->closed)
            {
                continue;
            }
            auto const demand = feed->demand.load(std::memory_order_acquire);
            feed->demandSeen = demand;
            // A reader that cannot say what it needs may need everything, so it never holds the producer.
            if (demand < 0 || feed->published - demand < lead)
            {
                return false;
            }
            held = true;
        }
    }
    return held;
}

void MultiStageRuntime::reportDemand(int32_t consumer, size_t member, bool done)
{
    auto& seat = mSeats[member];
    for (auto& feed : mFeeds[static_cast<size_t>(seat.slot->batchSlot)])
    {
        if (!feed->active || feed->consumer != consumer)
        {
            continue;
        }
        int64_t const demand
            = done ? -1 : mStages[static_cast<size_t>(consumer)]->inputDemand(*seat.slot, feed->inputName);
        if (feed->demand.exchange(demand, std::memory_order_acq_rel) != demand)
        {
            mLanes[static_cast<size_t>(laneOf(feed->producer))].worker->signal().notify();
        }
    }
}

bool MultiStageRuntime::endMember(LaneRun& run, size_t member, FinishReason reason, std::string const& error)
{
    uint8_t expected = 0;
    if (!run.outcome[member].compare_exchange_strong(
            expected, static_cast<uint8_t>(static_cast<uint8_t>(reason) + 1), std::memory_order_acq_rel))
    {
        return false;
    }
    if (!error.empty())
    {
        LOG_ERROR("multistage request %llu: %s", static_cast<unsigned long long>(mSeats[member].slot->requestId),
            error.c_str());
        // A lane that saw the outcome above may already have recorded what finishing the member threw.
        std::lock_guard<std::mutex> const guard(run.errorMutex);
        auto& message = run.errors[member];
        message = message.empty() ? error : error + "; " + message;
    }
    if (reason != FinishReason::kCompleted)
    {
        // Wakes every lane, and stops the stages that watch the token.
        mSeats[member].slot->abandon.request();
    }
    else
    {
        wakeLanes();
    }
    return true;
}

void MultiStageRuntime::wakeLanes()
{
    for (auto& lane : mLanes)
    {
        lane.worker->signal().notify();
    }
}

void MultiStageRuntime::cancel(RequestSlot& slot) noexcept
{
    // One flag on the slot. The step loop reads it before and after each of this member's
    // steps, and every active stage then finishes it with kCancelled, so cancellation
    // reaches the whole topology rather than stopping at whichever stage was running.
    slot.abandon.request();
}

void MultiStageRuntime::finishAll(
    std::vector<FinishReason> const& reasons, std::vector<char> const& finished, std::vector<Response>& responses)
{
    for (auto const stageIndex : mSeats.front().slot->route.order())
    {
        finishStage(stageIndex, reasons, finished, responses);
    }
    collectReports(reasons, responses);
}

void MultiStageRuntime::finishStage(int32_t stageIndex, std::vector<FinishReason> const& reasons,
    std::vector<char> const& finished, std::vector<Response>& responses)
{
    auto const cohort = mSeats.size();
    for (size_t member = 0; member < cohort; ++member)
    {
        if (finished[static_cast<size_t>(stageIndex) * cohort + member] != 0)
        {
            continue;
        }
        // Keep going: one stage throwing must not cost the others their terminating
        // chunk, and the failure is this member's alone.
        auto const failure = finishMember(stageIndex, member, reasons[member]);
        if (!failure.empty())
        {
            failMember(responses, member, failure);
        }
    }
}

std::string MultiStageRuntime::finishMember(int32_t stageIndex, size_t member, FinishReason reason)
{
    auto const index = static_cast<size_t>(stageIndex);
    auto& seat = mSeats[member];
    auto ctx = contextFor(seat, stageIndex);
    try
    {
        mStages[index]->finish(ctx, reason);
        // finish() is where a producer marks its stream complete and a vocoder drains
        // its tail. Publishing here, in order(), is what lets the consumer's finish()
        // see that last binding.
        publishOutputs(stageIndex, seat.slot->route, seat.bindings);
        return {};
    }
    catch (std::exception const& error)
    {
        return where(mConfig.stages[index]) + error.what();
    }
    catch (...)
    {
        return where(mConfig.stages[index]) + "unknown exception in finish()";
    }
}

void MultiStageRuntime::finishOnLane(int32_t laneIndex, size_t member, LaneRun& run)
{
    auto const reason = static_cast<FinishReason>(run.outcome[member].load(std::memory_order_acquire) - 1);
    for (auto const stageIndex : mSeats[member].slot->route.order())
    {
        if (laneOf(stageIndex) != laneIndex)
        {
            continue;
        }
        auto failure = finishMember(stageIndex, member, reason);
        try
        {
            // Even when finish() threw: a reader on another lane must still see the end.
            publishFeeds(stageIndex, member, /*final=*/true);
            releaseHandoffs(stageIndex, member);
        }
        catch (std::exception const& error)
        {
            failure += (failure.empty() ? "" : "; ") + where(mConfig.stages[static_cast<size_t>(stageIndex)])
                + error.what();
        }
        catch (...)
        {
            failure += (failure.empty() ? "" : "; ") + where(mConfig.stages[static_cast<size_t>(stageIndex)])
                + "unknown exception publishing its end";
        }
        run.finished[static_cast<size_t>(stageIndex) * run.cohort + member] = 1;
        if (!failure.empty())
        {
            LOG_ERROR("multistage request %llu failed: %s",
                static_cast<unsigned long long>(mSeats[member].slot->requestId), failure.c_str());
            std::lock_guard<std::mutex> const guard(run.errorMutex);
            auto& error = run.errors[member];
            error += (error.empty() ? "" : "; ") + failure;
        }
    }
}

void MultiStageRuntime::releaseHandoffs(int32_t consumer, size_t member)
{
    auto const stream = mLanes[static_cast<size_t>(laneOf(consumer))].stream;
    auto const& slot = *mSeats[member].slot;
    for (auto& feed : mFeeds[static_cast<size_t>(slot.batchSlot)])
    {
        if (feed->consumer == consumer && feed->acquired)
        {
            feed->handoff->release(stream, slot.requestId);
        }
    }
}

void MultiStageRuntime::failMember(std::vector<Response>& responses, size_t member, std::string const& message) const
{
    LOG_ERROR("multistage request %llu failed: %s", static_cast<unsigned long long>(mSeats[member].slot->requestId),
        message.c_str());
    auto& error = responses[member].error;
    error += (error.empty() ? "" : "; ") + message;
}

std::string MultiStageRuntime::prepareStage(size_t index, StageExecContext& ctx)
{
    try
    {
        mStages[index]->prepare(ctx);
        return {};
    }
    catch (std::exception const& error)
    {
        return where(mConfig.stages[index]) + error.what();
    }
    catch (...)
    {
        return where(mConfig.stages[index]) + "unknown exception in prepare()";
    }
}

void MultiStageRuntime::stepStage(
    size_t index, std::vector<StageExecContext*> const& handles, std::vector<StageStatus>& results)
{
    try
    {
        mStages[index]->stepCohort(handles, results);
    }
    catch (std::exception const& error)
    {
        throw std::runtime_error(where(mConfig.stages[index]) + error.what());
    }
    catch (...)
    {
        throw std::runtime_error(where(mConfig.stages[index]) + "unknown exception in stepCohort()");
    }
}

std::string MultiStageRuntime::stepFailure(size_t index, RequestSlot const& slot) const
{
    auto const reason = mStages[index]->failureReason(slot);
    return where(mConfig.stages[index]) + (reason.empty() ? std::string("step failed") : reason);
}

void MultiStageRuntime::collectReports(std::vector<FinishReason> const& reasons, std::vector<Response>& responses)
{
    auto const cohort = mSeats.size();
    auto const& order = mSeats.front().slot->route.order();
    for (size_t member = 0; member < cohort; ++member)
    {
        auto const& slot = *mSeats[member].slot;
        for (auto const stageIndex : order)
        {
            auto const index = static_cast<size_t>(stageIndex);
            try
            {
                auto report = mStages[index]->diagnostics(slot);
                if (!report.empty())
                {
                    responses[member].stageDiagnostics[mConfig.stages[index].id] = std::move(report);
                }
            }
            catch (std::exception const& error)
            {
                failMember(responses, member, where(mConfig.stages[index]) + error.what());
            }
            catch (...)
            {
                failMember(responses, member, where(mConfig.stages[index]) + "unknown exception in diagnostics()");
            }
        }

        // An error from finish() or diagnostics() fails the member even when every step succeeded.
        auto const reason = responses[member].error.empty() ? reasons[member] : FinishReason::kFailed;
        responses[member].terminalReasons.reserve(mConfig.terminals.size());
        for (auto const& terminal : mConfig.terminals)
        {
            // validate() has already proved every terminal parses and names a real port.
            auto const ref = parseSourceRef(terminal);
            auto const producer = mConfig.stageIndex(ref.stageId);
            if (producer >= 0 && slot.route.isActive(producer))
            {
                responses[member].terminalReasons.emplace_back(terminal, reason);
            }
        }
    }
}

void MultiStageRuntime::take()
{
    // reset() is idempotent, so resetting every stage is cheaper than tracking which ones
    // the last route touched, and it cannot leave an inactive stage holding stale state.
    for (auto& stage : mStages)
    {
        if (stage != nullptr)
        {
            stage->reset();
        }
    }
    // The callers' references, the port tables and the borrowed payloads all die with the seats.
    mSeats.clear();
}

} // namespace multiStage
} // namespace rt
} // namespace trt_edgellm
