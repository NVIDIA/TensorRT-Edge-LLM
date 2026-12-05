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

#include "safetyBenchReport.h"

#include "safety_inference/runtime/safetyRuntime.h"
#include "safety_inference/runtime/safetyStatusUtils.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <getopt.h>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/utsname.h>
#include <unistd.h>
#include <vector>

#if defined(__QNXNTO__)
#include <devctl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/procfs.h>
#include <sys/procmgr.h>
#endif

#if __has_include(<NvInferVersion.h>)
#include <NvInferVersion.h>
#endif
#if __has_include("benchSourceRevision.h")
#include "benchSourceRevision.h"
#endif

#if IS_QNX_SAFE
#include <cuda_runtime_api_safe_ex.h>
#include <nvdvms_client.h>
#endif

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace
{
namespace safety = trt_edgellm::safety;

struct Args
{
    safety::SafetyRuntimeArtifactBundle artifacts;
    safety::SafetyRuntimeOptions options;
    std::filesystem::path inputFile;
    std::filesystem::path outputFile;
    bool help{false};
    //! Benchmark mode is enabled by a report file; measured requests follow `warmup` untimed requests.
    std::filesystem::path reportFile;
    int32_t warmup{5};
    int32_t iterations{20};
    std::string platform{"unspecified"};
    std::string driveOsVersion{"unspecified"};
    std::string command;
};

int32_t parseCount(char const* text, int32_t minimum)
{
    char* end{nullptr};
    auto const value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < minimum || value > std::numeric_limits<int32_t>::max())
    {
        throw std::invalid_argument(std::string("Invalid count: ") + text);
    }
    return static_cast<int32_t>(value);
}

Args parseArgs(int argc, char* argv[])
{
    option const options[]{{"engineDir", required_argument, nullptr, 'e'},
        {"multimodalEngineDir", required_argument, nullptr, 'v'}, {"inputFile", required_argument, nullptr, 'i'},
        {"outputFile", required_argument, nullptr, 'o'}, {"enableCudaGraphCapture", no_argument, nullptr, 'g'},
        {"benchmarkReport", required_argument, nullptr, 'r'}, {"warmup", required_argument, nullptr, 'w'},
        {"iterations", required_argument, nullptr, 'n'}, {"platform", required_argument, nullptr, 'p'},
        {"driveOsVersion", required_argument, nullptr, 'd'}, {"help", no_argument, nullptr, 'h'},
        {nullptr, 0, nullptr, 0}};
    Args args;
    for (int index = 0; index < argc; ++index)
    {
        args.command += (index == 0 ? "" : " ") + std::string(argv[index]);
    }
    for (int opt = getopt_long(argc, argv, "", options, nullptr); opt != -1;
        opt = getopt_long(argc, argv, "", options, nullptr))
    {
        switch (opt)
        {
        case 'e': args.artifacts.engineDir = optarg; break;
        case 'v': args.artifacts.multimodalEngineDir = optarg; break;
        case 'i': args.inputFile = optarg; break;
        case 'o': args.outputFile = optarg; break;
        case 'g': args.options.enableCudaGraphCapture = true; break;
        case 'r': args.reportFile = optarg; break;
        case 'w': args.warmup = parseCount(optarg, 0); break;
        case 'n': args.iterations = parseCount(optarg, 1); break;
        case 'p': args.platform = optarg; break;
        case 'd': args.driveOsVersion = optarg; break;
        case 'h': args.help = true; break;
        default: throw std::invalid_argument("Invalid command-line option");
        }
    }
    if (!args.help
        && (optind != argc || args.artifacts.engineDir.empty() || args.artifacts.multimodalEngineDir.empty()
            || args.inputFile.empty() || args.outputFile.empty()))
    {
        throw std::invalid_argument("Required: --engineDir --multimodalEngineDir --inputFile --outputFile");
    }
    return args;
}

using ImageOwner = std::unique_ptr<unsigned char, decltype(&stbi_image_free)>;

void loadImage(std::filesystem::path const& path, safety::LLMGenerationRequest& request, ImageOwner& image)
{
    int width{}, height{}, channels{};
    constexpr int kRGB_CHANNELS{3};
    image.reset(stbi_load(path.c_str(), &width, &height, &channels, kRGB_CHANNELS));
    if (image == nullptr || width <= 0 || height <= 0
        || static_cast<std::size_t>(width)
            > std::numeric_limits<std::size_t>::max() / kRGB_CHANNELS / static_cast<std::size_t>(height))
    {
        throw std::invalid_argument("Cannot decode RGB image: " + path.string());
    }
    auto const bytes = static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * kRGB_CHANNELS;
    request.requests[0].imageBuffers.push_back({image.get(), bytes, width, height});
}

safety::Message parseMessage(nlohmann::json const& message, std::filesystem::path const& inputDirectory,
    safety::LLMGenerationRequest& request, ImageOwner& image)
{
    safety::Message parsed;
    parsed.role = message.at("role").get<std::string>();
    auto const& content = message.at("content");
    if (!content.is_array())
    {
        throw std::invalid_argument("Expected a content array");
    }
    for (auto const& item : content)
    {
        auto const type = item.at("type").get<std::string>();
        if (type == "text")
        {
            parsed.contents.push_back({type, item.at("text").get<std::string>()});
        }
        else if (type == "image" && image == nullptr)
        {
            loadImage(inputDirectory / item.at("image").get<std::string>(), request, image);
            parsed.contents.push_back({type, ""});
        }
        else
        {
            throw std::invalid_argument("Expected text content and exactly one image");
        }
    }
    return parsed;
}

void loadRequest(std::filesystem::path const& path, safety::LLMGenerationRequest& request, ImageOwner& image)
{
    std::ifstream input(path);
    if (!input)
    {
        throw std::invalid_argument("Cannot open input JSON");
    }
    auto const json = nlohmann::json::parse(input);
    for (auto const& entry : json.items())
    {
        if (entry.key() != "requests" && entry.key() != "max_generate_length")
        {
            throw std::invalid_argument("Unsupported request setting: " + entry.key());
        }
    }
    auto const& length = json.at("max_generate_length");
    if (!length.is_number_integer())
    {
        throw std::invalid_argument("max_generate_length must be an integer");
    }
    request.maxGenerateLength = length.get<int64_t>();
    auto const& requests = json.at("requests");
    if (request.maxGenerateLength <= 0 || !requests.is_array() || requests.size() != 1)
    {
        throw std::invalid_argument("Expected one request and a positive max_generate_length");
    }
    request.requests.resize(1);
    auto const& messages = requests[0].at("messages");
    if (!messages.is_array() || messages.empty())
    {
        throw std::invalid_argument("Expected nonempty messages");
    }
    for (auto const& message : messages)
    {
        request.requests[0].messages.push_back(parseMessage(message, path.parent_path(), request, image));
    }
    if (image == nullptr)
    {
        throw std::invalid_argument("Missing image content");
    }
}

void prepareResponse(safety::LLMGenerationRequest const& request, safety::LLMGenerationResponse& response)
{
    response.outputIds.resize(1);
    response.outputIds[0].reserve(static_cast<std::size_t>(request.maxGenerateLength));
    response.outputTexts.resize(1);
    constexpr std::size_t kOUTPUT_TEXT_BYTES{64 * 1024};
    response.outputTexts[0].reserve(kOUTPUT_TEXT_BYTES);
}

void writeResponse(std::filesystem::path const& path, safety::LLMGenerationResponse const& response)
{
    std::ofstream output(path);
    output << nlohmann::json{{"output_ids", response.outputIds}, {"output_texts", response.outputTexts}}.dump(2)
           << '\n';
    output.close();
    if (!output)
    {
        throw std::runtime_error("Cannot write output JSON");
    }
}

// The application coordinates the VM; Runtime initialization includes engine warmup and synchronization.
bool initializeVmClient()
{
#if IS_QNX_SAFE
    auto const status = nvdvms_init();
    if (status != NvDvmsSuccess)
    {
        std::cerr << "nvdvms_init failed: " << static_cast<int>(status) << '\n';
        return false;
    }
    NvDvmsState state{};
    auto const stateStatus = nvdvms_get_vm_state(&state);
    if (stateStatus != NvDvmsSuccess || state != NVDVMS_INIT_DONE)
    {
        std::cerr << "Expected VM INIT_DONE: status=" << static_cast<int>(stateStatus)
                  << " state=" << static_cast<int>(state) << '\n';
        if (nvdvms_check_init_api() == NvDvmsSuccess || nvdvms_check_deinit_api() == NvDvmsSuccess)
        {
            auto const closeStatus = nvdvms_deinit();
            if (closeStatus != NvDvmsSuccess)
            {
                std::cerr << "nvdvms_deinit failed: " << static_cast<int>(closeStatus) << '\n';
            }
        }
        return false;
    }
#endif
    return true;
}

bool enterVmOperational()
{
#if IS_QNX_SAFE
    auto const ready = safety::fromCudaError(
        cudaSafeExNotifyNvDvmsTransitionToOperational(), "cudaSafeExNotifyNvDvmsTransitionToOperational", true);
    if (!ready.okStatus())
    {
        return false;
    }
    auto const status = nvdvms_set_vm_state(NVDVMS_OPERATIONAL);
    if (status != NvDvmsSuccess)
    {
        std::cerr << "VM Operational transition failed: " << static_cast<int>(status) << '\n';
        return false;
    }
#endif
    return true;
}

bool prepareVmTeardown()
{
#if IS_QNX_SAFE
    if (nvdvms_check_deinit_api() == NvDvmsSuccess)
    {
        return true;
    }
    auto const status = nvdvms_set_vm_state(NVDVMS_DEINIT_PREPARE);
    if (status != NvDvmsSuccess)
    {
        std::cerr << "VM Deinit Preparation transition failed: " << static_cast<int>(status) << '\n';
    }
    // This transition is best effort: check the resulting phase before any SDK cleanup.
    auto const allowed = nvdvms_check_deinit_api();
    if (allowed != NvDvmsSuccess)
    {
        std::cerr << "VM cleanup check failed: " << static_cast<int>(allowed) << '\n';
        return false;
    }
#endif
    return true;
}

bool closeVmClient()
{
#if IS_QNX_SAFE
    // Disconnect this client; final VM shutdown remains with the system supervisor.
    auto const status = nvdvms_deinit();
    if (status != NvDvmsSuccess)
    {
        std::cerr << "nvdvms_deinit failed: " << static_cast<int>(status) << '\n';
        return false;
    }
#endif
    return true;
}

bool closeRuntime(std::unique_ptr<safety::SafetyRuntime>& runtime, bool cleanupAllowed)
{
    if (runtime == nullptr)
    {
        return cleanupAllowed;
    }
    if (cleanupAllowed && !runtime->fatal() && prepareVmTeardown())
    {
        auto const status = runtime->deinitialize();
        if (status.okStatus())
        {
            runtime.reset();
            return true;
        }
        std::cerr << "Teardown failed: " << status.message() << '\n';
    }
    auto& recorder = runtime->errorRecorder();
    for (int32_t index = 0; index < recorder.getNbErrors(); ++index)
    {
        std::cerr << "Runtime error: " << recorder.getErrorDesc(index) << '\n';
    }
    // This one-shot application exits normally after diagnostics. Keep graphs and their recorder alive until exit.
    // A long-lived application retains the owner for further queries and delegates recovery to its supervisor.
    (void) runtime.release();
    return false;
}

using Clock = std::chrono::steady_clock;

double elapsedMs(Clock::time_point begin, Clock::time_point end)
{
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

struct BenchmarkRun
{
    double initializationMs{0.0};
    double deinitializationMs{0.0};
    std::vector<double> wallMs;
    std::vector<uint64_t> generatedTokens;
    std::vector<std::string> outputIdsSha256;
    nlohmann::json stages = nlohmann::json::array();
    nlohmann::json platform;
    nlohmann::json memoryAfterInitialization;
};

//! Snapshot after Runtime readiness, while Initialization-only SDK queries remain permitted.
safety::SafetyStatus captureMemorySnapshot(nlohmann::json& snapshot)
{
    std::size_t freeBytes{}, totalBytes{};
    auto const status = safety::fromCudaError(cudaMemGetInfo(&freeBytes, &totalBytes), "cudaMemGetInfo", true);
    if (!status.okStatus())
    {
        return status;
    }
    // CUDA figures are device-wide; process host memory is reported separately on unified-memory platforms.
    snapshot = {{"cuda_device_free_bytes", freeBytes}, {"cuda_device_total_bytes", totalBytes}};
#if defined(__QNXNTO__)
    snapshot["process_private_bytes"] = nullptr;
    snapshot["process_shared_sysram_bytes"] = nullptr;
    sigevent event{};
    SIGEV_NONE_INIT(&event);
    int const eventId = procmgr_value_notify_add(PROCMGR_VALUE_PRIVATE_MEM, static_cast<int>(getpid()), 0, &event);
    if (eventId != -1)
    {
        auto const bytes = procmgr_value_current(eventId);
        procmgr_event_notify_delete(eventId);
        if (bytes != std::numeric_limits<uint64_t>::max())
        {
            snapshot["process_private_bytes"] = bytes;
        }
    }
    std::unique_ptr<FILE, decltype(&std::fclose)> mappings{std::fopen("/proc/self/as", "r"), &std::fclose};
    int count{};
    if (mappings != nullptr && devctl(fileno(mappings.get()), DCMD_PROC_MAPINFO, nullptr, 0, &count) == EOK
        && count >= 0)
    {
        std::vector<procfs_mapinfo> entries(static_cast<std::size_t>(count));
        int returned{};
        if (devctl(fileno(mappings.get()), DCMD_PROC_MAPINFO, entries.data(), entries.size() * sizeof(procfs_mapinfo),
                &returned)
                == EOK
            && returned >= 0 && static_cast<std::size_t>(returned) <= entries.size())
        {
            uint64_t bytes{};
            for (int index = 0; index < returned; ++index)
            {
                auto const& entry = entries[static_cast<std::size_t>(index)];
                if ((entry.flags & MAP_SYSRAM) != 0 && (entry.flags & MAP_TYPE) == MAP_SHARED)
                {
                    bytes += entry.size;
                }
            }
            snapshot["process_shared_sysram_bytes"] = bytes;
        }
    }
#else
    snapshot["process_rss_bytes"] = nullptr;
    std::ifstream statm("/proc/self/statm");
    uint64_t virtualPages{}, residentPages{};
    auto const pageBytes = sysconf(_SC_PAGESIZE);
    if ((statm >> virtualPages >> residentPages) && pageBytes > 0
        && residentPages <= std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(pageBytes))
    {
        snapshot["process_rss_bytes"] = residentPages * static_cast<uint64_t>(pageBytes);
    }
#endif
    return status;
}

nlohmann::json statisticsJson(std::vector<double> values)
{
    auto const stats = trt_edgellm::safety_bench::computeStatistics(std::move(values));
    return {{"count", stats.count}, {"min", stats.min}, {"mean", stats.mean}, {"stddev", stats.stddev},
        {"median", stats.median}, {"p95", stats.p95}, {"p99", stats.p99}, {"max", stats.max}};
}

nlohmann::json fileIdentity(std::filesystem::path const& path)
{
    return {{"path", std::filesystem::absolute(path).string()}, {"bytes", std::filesystem::file_size(path)},
        {"sha256", trt_edgellm::safety_bench::sha256File(path)}};
}

//! Hashing runs before Initialization so it never contributes to measured latency.
nlohmann::json engineIdentity(safety::SafetyRuntimeArtifactBundle const& artifacts)
{
    auto const llm = std::filesystem::absolute(artifacts.engineDir / "llm_safety.engine");
    auto const visual = std::filesystem::absolute(artifacts.multimodalEngineDir / "visual_safety.engine");
    return {{"llm_engine", fileIdentity(llm)}, {"llm_companion", fileIdentity(llm.string() + ".so")},
        {"visual_engine", fileIdentity(visual)}, {"visual_companion", fileIdentity(visual.string() + ".so")}};
}

std::string tensorRtSafetyVersion()
{
#if defined(NV_TENSORRT_MAJOR) && defined(NV_TENSORRT_MINOR) && defined(NV_TENSORRT_PATCH) && defined(NV_TENSORRT_BUILD)
    return std::to_string(NV_TENSORRT_MAJOR) + "." + std::to_string(NV_TENSORRT_MINOR) + "."
        + std::to_string(NV_TENSORRT_PATCH) + "." + std::to_string(NV_TENSORRT_BUILD);
#else
    return "unknown";
#endif
}

safety::SafetyStatus capturePlatformIdentity(Args const& args, nlohmann::json& platform)
{
    platform = {{"drive_platform", args.platform}, {"drive_os_version", args.driveOsVersion}};
    utsname system{};
    if (uname(&system) == 0)
    {
        platform["os"] = {{"sysname", system.sysname}, {"release", system.release}, {"version", system.version},
            {"machine", system.machine}};
    }
    cudaDeviceProp properties{};
    int driverVersion{0};
    int runtimeVersion{0};
    auto status = safety::fromCudaError(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties", true);
    if (!status.okStatus())
    {
        return status;
    }
    status = safety::fromCudaError(cudaDriverGetVersion(&driverVersion), "cudaDriverGetVersion", true);
    if (!status.okStatus())
    {
        return status;
    }
    status = safety::fromCudaError(cudaRuntimeGetVersion(&runtimeVersion), "cudaRuntimeGetVersion", true);
    if (!status.okStatus())
    {
        return status;
    }
#if !IS_QNX_SAFE
    platform["gpu"] = properties.name;
#endif
    platform["gpu_compute_capability"] = std::to_string(properties.major) + "." + std::to_string(properties.minor);
    platform["cuda_driver_version"] = driverVersion;
    platform["cuda_runtime_version"] = runtimeVersion;
    return status;
}

bool runMeasuredRequests(safety::SafetyRuntime& runtime, safety::LLMGenerationRequest const& request,
    safety::LLMGenerationResponse& response, Args const& args, BenchmarkRun& run)
{
    for (int32_t index = 0; index < args.warmup; ++index)
    {
        if (!runtime.handleRequest(request, response))
        {
            return false;
        }
    }
    auto const count = static_cast<std::size_t>(args.iterations);
    for (std::size_t index = 0; index < count; ++index)
    {
        auto const begin = Clock::now();
        bool const succeeded = runtime.handleRequest(request, response);
        auto const end = Clock::now();
        if (!succeeded)
        {
            return false;
        }
        auto const& ids = response.outputIds[0];
        auto outputHash = trt_edgellm::safety_bench::sha256Bytes(
            {reinterpret_cast<char const*>(ids.data()), ids.size() * sizeof(int32_t)});
        run.wallMs.push_back(elapsedMs(begin, end));
        run.generatedTokens.push_back(ids.size());
        run.outputIdsSha256.push_back(std::move(outputHash));
    }
    return true;
}

nlohmann::json buildReport(Args const& args, nlohmann::json const& engines, nlohmann::json const& input,
    BenchmarkRun const& run, bool completed, std::string const& error)
{
    nlohmann::json requests = nlohmann::json::array();
    std::vector<double> tokensPerSecond;
    double totalSeconds{0.0};
    uint64_t totalGenerated{0};
    for (std::size_t index = 0; index < run.wallMs.size(); ++index)
    {
        double const seconds = run.wallMs[index] / 1000.0;
        double const rate = seconds > 0.0 ? static_cast<double>(run.generatedTokens[index]) / seconds : 0.0;
        tokensPerSecond.push_back(rate);
        totalSeconds += seconds;
        totalGenerated += run.generatedTokens[index];
        requests.push_back({{"wall_ms", run.wallMs[index]}, {"generated_tokens", run.generatedTokens[index]},
            {"tokens_per_second", rate}, {"output_ids_sha256", run.outputIdsSha256[index]}});
    }
    nlohmann::json report = {{"schema_version", 1}, {"status", completed ? "complete" : "failed"},
        {"mode", "e2e_production_like"}, {"api", "SafetyRuntime::handleRequest"}, {"debug_hooks_enabled", false},
        {"command", args.command}, {"platform", run.platform}, {"tensorrt_safety_version", tensorRtSafetyVersion()},
        {"engines", engines}, {"fixed_profile", run.stages}, {"input", input},
        {"configuration",
            {{"enable_cuda_graph_capture", args.options.enableCudaGraphCapture}, {"warmup_requests", args.warmup},
                {"measured_requests", args.iterations}}},
        {"initialization_ms", run.initializationMs}, {"deinitialization_ms", run.deinitializationMs},
        {"memory_after_initialization", run.memoryAfterInitialization}, {"request_count", run.wallMs.size()},
        {"request_wall_ms", statisticsJson(run.wallMs)},
        {"tokens_per_second",
            {{"aggregate", totalSeconds > 0.0 ? static_cast<double>(totalGenerated) / totalSeconds : 0.0},
                {"per_request", statisticsJson(tokensPerSecond)}}},
        {"generated_tokens", statisticsJson({run.generatedTokens.begin(), run.generatedTokens.end()})},
        {"requests", requests},
        {"statistics_definition", "population stddev; upper median; sorted[min(floor(N*p),N-1)] percentile"}};
    if (!error.empty())
    {
        report["error"] = error;
    }
#if defined(EDGELLM_BENCH_SOURCE_REVISION)
    report["edge_llm_revision"] = EDGELLM_BENCH_SOURCE_REVISION;
    report["edge_llm_dirty_at_build"] = static_cast<bool>(EDGELLM_BENCH_SOURCE_DIRTY);
#else
    report["edge_llm_revision"] = "unknown";
#endif
    return report;
}

void writeReport(std::filesystem::path const& path, nlohmann::json const& report)
{
    std::ofstream output(path);
    output << report.dump(2) << '\n';
    output.close();
    if (!output)
    {
        throw std::runtime_error("Cannot write benchmark report");
    }
    nlohmann::json summary{{"status", report.at("status")}, {"request_wall_ms", report.at("request_wall_ms")},
        {"memory_after_initialization", report.at("memory_after_initialization")},
        {"e2e_output_tokens_per_second", report.at("tokens_per_second").at("aggregate")}};
    std::cout << summary.dump(2) << '\n';
    std::cout << "Benchmark report: " << path << '\n';
}
} // namespace

int main(int argc, char* argv[])
{
#if IS_QNX_SAFE
    CUcontext context{};
#endif
    std::unique_ptr<safety::SafetyRuntime> runtime;
    ImageOwner image{nullptr, &stbi_image_free};
    safety::LLMGenerationRequest request;
    safety::LLMGenerationResponse response;
    Args args;
    BenchmarkRun run;
    nlohmann::json engines;
    nlohmann::json input;
    std::string error;
    int result{EXIT_FAILURE};
    bool vmClientInitialized{false};
    // VM transition failures can require retention even when Runtime itself is healthy.
    bool cleanupAllowed{true};
    try
    {
        args = parseArgs(argc, argv);
        if (args.help)
        {
            std::cout << "llm_inference_safe --engineDir DIR --multimodalEngineDir DIR\n"
                         "  --inputFile request.json --outputFile result.json [--enableCudaGraphCapture]\n"
                         "  [--benchmarkReport report.json [--warmup 5] [--iterations 20]\n"
                         "   [--platform NAME] [--driveOsVersion VERSION]]\n";
            return EXIT_SUCCESS;
        }
        loadRequest(args.inputFile, request, image);
        prepareResponse(request, response);
        bool const benchmark = !args.reportFile.empty();
        if (benchmark)
        {
            auto const count = static_cast<std::size_t>(args.iterations);
            run.wallMs.reserve(count);
            run.generatedTokens.reserve(count);
            run.outputIdsSha256.reserve(count);
            engines = engineIdentity(args.artifacts);
            auto const& pixels = request.requests[0].imageBuffers[0];
            input = {{"input_file", fileIdentity(args.inputFile)},
                {"image_rgb_sha256",
                    trt_edgellm::safety_bench::sha256Bytes(
                        {reinterpret_cast<char const*>(pixels.data), pixels.sizeInBytes})},
                {"image_width", pixels.width}, {"image_height", pixels.height},
                {"max_generate_length", request.maxGenerateLength}};
        }
        if (!initializeVmClient())
        {
            throw std::runtime_error("VM client initialization failed");
        }
        vmClientInitialized = true;

#if IS_QNX_SAFE
        // Safe CUDA uses an explicit application-owned context throughout initialization, execution and teardown.
        auto status = safety::fromCudaDriverError(cuInit(0), "cuInit", true);
        CUdevice device{};
        if (status.okStatus())
        {
            status = safety::fromCudaDriverError(cuDeviceGet(&device, 0), "cuDeviceGet", true);
        }
        if (status.okStatus())
        {
            status = safety::fromCudaDriverError(cuCtxCreate(&context, 0, device), "cuCtxCreate", true);
        }
#else
        auto status = safety::fromCudaError(cudaSetDevice(0), "cudaSetDevice", true);
#endif
        if (!status.okStatus())
        {
            // A fatal CUDA failure blocks all further SDK calls, including teardown.
            cleanupAllowed = false;
            throw std::runtime_error("CUDA initialization failed");
        }
        // Safe CUDA device/version queries are restricted to Initialization.
        if (benchmark && !capturePlatformIdentity(args, run.platform).okStatus())
        {
            cleanupAllowed = false;
            throw std::runtime_error("CUDA platform query failed");
        }
        runtime = std::make_unique<safety::SafetyRuntime>();
        auto const initializationBegin = Clock::now();
        status = runtime->initialize(args.artifacts, args.options);
        run.initializationMs = elapsedMs(initializationBegin, Clock::now());
        if (benchmark && status.okStatus())
        {
            for (auto const& context : runtime->contexts())
            {
                run.stages.push_back({{"stage", context.plan.id}, {"slot", context.plan.slot},
                    {"executor_index", context.plan.executorIndex}, {"profiles", context.plan.profiles}});
            }
        }
        if (!status.okStatus())
        {
            error = std::string("Initialization failed: ") + status.message();
            std::cerr << error << '\n';
        }
        else if (benchmark && !captureMemorySnapshot(run.memoryAfterInitialization).okStatus())
        {
            cleanupAllowed = false;
            error = "Initialization memory query failed";
            std::cerr << error << '\n';
        }
        else if (!enterVmOperational())
        {
            cleanupAllowed = false;
            error = "VM Operational transition failed";
        }
        else if (!(benchmark ? runMeasuredRequests(*runtime, request, response, args, run)
                             : runtime->handleRequest(request, response)))
        {
            error = std::string("Request failed: ") + runtime->requestStatus().message();
            std::cerr << error << '\n';
        }
        else
        {
            auto const deinitializationBegin = Clock::now();
            cleanupAllowed = closeRuntime(runtime, cleanupAllowed);
            run.deinitializationMs = elapsedMs(deinitializationBegin, Clock::now());
            if (cleanupAllowed)
            {
                writeResponse(args.outputFile, response);
                result = EXIT_SUCCESS;
            }
            else
            {
                error = "Runtime teardown failed";
            }
        }
    }
    catch (std::exception const& exception)
    {
        error = exception.what();
        std::cerr << error << '\n';
    }
    catch (...)
    {
        error = "Unexpected application error";
        std::cerr << error << '\n';
    }
#if IS_QNX_SAFE
    // Also cover host allocation failure between context creation and Runtime construction.
    if (vmClientInitialized && cleanupAllowed && runtime == nullptr && context != nullptr)
    {
        cleanupAllowed = prepareVmTeardown();
    }
#endif
    if (!closeRuntime(runtime, cleanupAllowed))
    {
        result = EXIT_FAILURE;
        if (error.empty())
        {
            error = "Runtime cleanup failed";
        }
    }
    else if (vmClientInitialized)
    {
#if IS_QNX_SAFE
        auto const status = safety::fromCudaDriverError(cuCtxDestroy(context), "cuCtxDestroy", true);
        cleanupAllowed = status.okStatus();
        if (!cleanupAllowed)
        {
            error = "CUDA context teardown failed";
            result = EXIT_FAILURE;
        }
#endif
        if (cleanupAllowed && !closeVmClient())
        {
            error = "VM client teardown failed";
            result = EXIT_FAILURE;
        }
    }
    if (!args.reportFile.empty())
    {
        try
        {
            writeReport(args.reportFile, buildReport(args, engines, input, run, result == EXIT_SUCCESS, error));
        }
        catch (std::exception const& exception)
        {
            std::cerr << "Cannot save benchmark report: " << exception.what() << '\n';
            result = EXIT_FAILURE;
        }
    }
    return result;
}
