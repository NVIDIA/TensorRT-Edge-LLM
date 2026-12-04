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

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unistd.h>

#define EDGELLM_STRING_IMPL(x) #x
#define EDGELLM_STRING(x) EDGELLM_STRING_IMPL(x)
#define EDGELLM_EXPORT extern "C" __attribute__((visibility("default")))

namespace
{
enum class Domain
{
    Runtime,
    Driver
};
struct Api
{
    char const* symbol;
    char const* logical;
    Domain domain;
    bool diagnostic;
    bool injectable;
};
Api const apis[] = {
#define STATUS(domain, name, logical, params, args) {EDGELLM_STRING(name), #logical, Domain::domain, false, true},
#include "wrappers.inc"
#undef STATUS
    {"cudaGetLastError", "cudaGetLastError", Domain::Runtime, true, true},
    {"cudaPeekAtLastError", "cudaPeekAtLastError", Domain::Runtime, true, true},
    {"cudaGetErrorName", "cudaGetErrorName", Domain::Runtime, true, false},
    {"cudaGetErrorString", "cudaGetErrorString", Domain::Runtime, true, false},
    {"cuGetErrorName", "cuGetErrorName", Domain::Driver, true, true},
    {"cuGetErrorString", "cuGetErrorString", Domain::Driver, true, true},
};
struct ErrorName
{
    char const* name;
    int value;
    Domain domain;
};
ErrorName const errorNames[] = {
#include "error_names.inc"
};

[[noreturn]] void internalError(char const* api) noexcept
{
    std::fprintf(stderr, "[EDGELLM_CUDA_CHECK] INTERNAL_ERROR api=%s reason=unexpected_cpp_exception\n", api);
    std::fflush(stderr);
    std::abort();
}

[[noreturn]] void configurationError(char const* message)
{
    std::fprintf(stderr, "[EDGELLM_CUDA_CHECK] CONFIG_ERROR %s\n", message);
    std::fflush(stderr);
    std::abort();
}

Api const* findApi(char const* name)
{
    for (auto const& api : apis)
        if (std::strcmp(name, api.symbol) == 0 || std::strcmp(name, api.logical) == 0)
            return &api;
    return nullptr;
}

struct Counts
{
    unsigned long long calls{};
    unsigned long long injections{};
    unsigned long long realErrors{};
    std::map<int, unsigned long long> realErrorCodes;
    unsigned long long notReady{};
    unsigned long long resolverErrors{};
};
struct State
{
    std::mutex mutex;
    std::string function, error, number, generation;
    Api const* target{};
    long long failAt{};
    int errorValue{};
    unsigned long long matchedCalls{};
    unsigned long long revision{1};
    bool latched{};
    std::map<std::string, Counts> counts;
};
thread_local unsigned int nesting = 0;
thread_local unsigned long long shadowRevision = 0;
thread_local cudaError_t shadowError = cudaSuccess;

void report();
State& state()
{
    // Deliberately process-lifetime storage: CUDA can be called by global
    // destructors after the reporting callback. Never destroy its mutex early.
    static State* instance = [] {
        auto* result = new State;
        if (std::atexit(report) != 0)
            configurationError("cannot register report callback");
        return result;
    }();
    return *instance;
}

char const* environment(char const* name)
{
    char const* value = std::getenv(name);
    return value != nullptr ? value : "";
}

int parseError(char const* value, Domain domain)
{
    if (value[0] == '\0')
        return domain == Domain::Runtime ? static_cast<int>(cudaErrorUnknown) : static_cast<int>(CUDA_ERROR_UNKNOWN);
    for (auto const& entry : errorNames)
        if (entry.domain == domain && std::strcmp(value, entry.name) == 0)
            return entry.value;
    char* end = nullptr;
    errno = 0;
    long integer = std::strtol(value, &end, 10);
    if (errno == 0 && end != value && *end == '\0' && integer > 0 && integer <= INT_MAX)
        for (auto const& entry : errorNames)
            if (entry.domain == domain && entry.value == integer)
                return static_cast<int>(integer);
    configurationError("CUD_ERR_VAL must name a non-success error in the target API domain (or its numeric value)");
}

void refresh(State& s)
{
    auto const* mock = environment("CUD_ERR_MOCK");
    if (mock[0] != '\0' && std::strcmp(mock, "0") != 0)
        configurationError("CUD_ERR_MOCK must be 0; this library forwards to real CUDA");
    auto const* function = environment("CUD_ERR_FUNC");
    auto const* error = environment("CUD_ERR_VAL");
    auto const* number = environment("CUD_ERR_NUM");
    auto const* generation = environment("EDGELLM_CUDA_CHECK_GENERATION");
    if (s.function == function && s.error == error && s.number == number && s.generation == generation)
        return;
    s.function = function;
    s.error = error;
    s.number = number;
    s.generation = generation;
    s.target = nullptr;
    s.matchedCalls = 0;
    s.latched = false;
    ++s.revision;
    if (s.function.empty())
    {
        if (!s.number.empty() || !s.error.empty())
            configurationError("CUD_ERR_VAL/CUD_ERR_NUM require CUD_ERR_FUNC");
        return;
    }
    s.target = findApi(function);
    if (s.target == nullptr || !s.target->injectable)
        configurationError("CUD_ERR_FUNC is unknown or does not return a CUDA error status");
    char* end = nullptr;
    errno = 0;
    s.failAt = std::strtoll(number, &end, 10);
    if (errno != 0 || end == number || *end != '\0' || s.failAt < -2)
        configurationError("CUD_ERR_NUM must be 0 (disabled), a positive integer, -1, or -2");
    s.errorValue = parseError(error, s.target->domain);
}

struct Decision
{
    bool inject{};
    int error{};
};
Decision begin(Api const& api)
{
    auto& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    refresh(s);
    if (shadowRevision != s.revision)
    {
        shadowError = cudaSuccess;
        shadowRevision = s.revision;
    }
    auto& counts = s.counts[api.symbol];
    ++counts.calls;
    if (s.latched && !api.diagnostic)
    {
        std::fprintf(stderr, "[EDGELLM_CUDA_CHECK] ABORT api=%s reason=CUDA_call_after_injected_error\n", api.symbol);
        std::fflush(stderr);
        std::abort();
    }
    if (s.target == nullptr || std::strcmp(s.target->symbol, api.symbol) != 0)
        return {};
    ++s.matchedCalls;
    bool inject = s.failAt == -1 || (s.failAt == -2 && s.matchedCalls == 1)
        || (s.failAt > 0 && s.matchedCalls == static_cast<unsigned long long>(s.failAt));
    if (!inject)
        return {};
    ++counts.injections;
    if (s.failAt == -2)
        s.latched = true;
    if (api.domain == Domain::Runtime)
        shadowError = static_cast<cudaError_t>(s.errorValue);
    std::fprintf(stderr, "[EDGELLM_CUDA_CHECK] INJECT api=%s error=%d call=%llu logical=%s\n", api.symbol, s.errorValue,
        s.matchedCalls, api.logical);
    return {true, s.errorValue};
}

void finish(Api const& api, int status, bool resolverError = false)
{
    if (status == 0)
        return;
    auto& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    auto& counts = s.counts[api.symbol];
    if (resolverError)
        ++counts.resolverErrors;
    else if ((api.domain == Domain::Runtime && status == static_cast<int>(cudaErrorNotReady))
        || (api.domain == Domain::Driver && status == static_cast<int>(CUDA_ERROR_NOT_READY)))
        ++counts.notReady;
    else
    {
        ++counts.realErrors;
        ++counts.realErrorCodes[status];
    }
}

void* resolve(Api const& api)
{
    // We deliberately do not interpose dlsym or CUDA proc-address queries.
    // RTLD_NEXT therefore retains the loader's ordinary bootstrap semantics.
    dlerror();
    void* result = dlsym(RTLD_NEXT, api.symbol);
    if (result == nullptr)
    {
        // Handle a real library loaded RTLD_LOCAL by the application. A NOLOAD
        // lookup does not introduce a fake CUDA backend or initialize a GPU.
        char const* library = api.domain == Domain::Driver ? "libcuda.so.1" : "libcudart.so";
        void* handle = dlopen(library, RTLD_LAZY | RTLD_NOLOAD);
        if (handle != nullptr)
        {
            result = dlsym(handle, api.symbol);
            dlclose(handle);
        }
    }
    if (result == nullptr)
        std::fprintf(stderr, "[EDGELLM_CUDA_CHECK] RESOLVE_ERROR api=%s\n", api.symbol);
    return result;
}

struct CallDepth
{
    bool outer;
    CallDepth()
        : outer(nesting++ == 0)
    {
    }
    ~CallDepth()
    {
        --nesting;
    }
};

template <typename Function, typename... Args>
auto invoke(Api const& api, Function function, Args... args) -> decltype(function(args...))
{
    using Result = decltype(function(args...));
    CallDepth depth;
    if (depth.outer)
    {
        auto decision = begin(api);
        if (decision.inject)
            return static_cast<Result>(decision.error);
    }
    if (function == nullptr)
    {
        int missing = api.domain == Domain::Runtime ? static_cast<int>(cudaErrorSharedObjectSymbolNotFound)
                                                    : static_cast<int>(CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND);
        if (depth.outer)
            finish(api, missing, true);
        return static_cast<Result>(missing);
    }
    Result result = function(args...);
    if (depth.outer)
        finish(api, static_cast<int>(result));
    return result;
}

bool referenceSafety(Api const& api)
{
    // Observational snapshot only: this is not a certification or validator.
    static char const* names[] = {
#include "reference_safety_apis.inc"
    };
    for (auto name : names)
        if (std::strcmp(name, api.logical) == 0 || std::strcmp(name, api.symbol) == 0)
            return true;
    return false;
}

std::string escaped(std::string const& input)
{
    std::string output;
    for (char c : input)
    {
        switch (c)
        {
        case '&': output += "&amp;"; break;
        case '<': output += "&lt;"; break;
        case '>': output += "&gt;"; break;
        case '"': output += "&quot;"; break;
        default: output += c;
        }
    }
    return output;
}

void report()
{
    try
    {
        auto const* directory = environment("CUD_ERR_DIR");
        if (directory[0] == '\0')
            return;
        std::filesystem::create_directories(directory);
        auto path = std::filesystem::path(directory) / "libcuda_call_summary.html";
        std::ofstream output(path);
        if (!output)
            throw std::runtime_error("cannot open HTML summary");
        auto& s = state();
        std::lock_guard<std::mutex> lock(s.mutex);
        output << "<!doctype html><html><head><meta charset=\"utf-8\"><title>Edge-LLM CUDA calls</title></head><body>"
               << "<h1>Edge-LLM CUDA interposer</h1><p>PID " << getpid()
               << "; real CUDA forwarding; no resource or safety-policy validation.</p>"
               << "<table><thead><tr><th>API</th><th>Logical API</th><th>Domain</th><th>Calls</th>"
               << "<th>Injections</th><th>Real non-success statuses</th><th>Resolver errors</th>"
               << "<th>Not ready</th><th>Real error codes</th><th>In reference SafeCUDA API "
                  "snapshot</th></tr></thead><tbody>";
        for (auto const& entry : s.counts)
        {
            auto const* api = findApi(entry.first.c_str());
            auto const& count = entry.second;
            output << "<tr><td>" << escaped(entry.first) << "</td><td>" << escaped(api->logical) << "</td><td>"
                   << (api->domain == Domain::Runtime ? "Runtime" : "Driver") << "</td><td>" << count.calls
                   << "</td><td>" << count.injections << "</td><td>" << count.realErrors << "</td><td>"
                   << count.resolverErrors << "</td><td>" << count.notReady << "</td><td>{";
            char const* separator = "";
            for (auto const& error : count.realErrorCodes)
            {
                output << separator << '"' << error.first << "\":" << error.second;
                separator = ",";
            }
            output << "}</td><td>" << (referenceSafety(*api) ? "yes" : "no") << "</td></tr>";
        }
        output << "</tbody></table><p>API-name snapshot: TRT interposer commit "
               << "9f7cbc9acf154e4c8f55eaf9c285825966417ece, certified/functions.txt; "
               << "observational classification only, no parameter checking or certification.</p></body></html>\n";
        output.close();
        if (!output)
            throw std::runtime_error("cannot write HTML summary");
        std::fprintf(stderr, "[EDGELLM_CUDA_CHECK] SUMMARY path=%s\n", path.c_str());
    }
    catch (std::exception const& error)
    {
        std::fprintf(stderr, "[EDGELLM_CUDA_CHECK] REPORT_ERROR %s\n", error.what());
    }
}
} // namespace

#define RETURN_Runtime cudaError_t
#define RETURN_Driver CUresult
#define STATUS(domain, name, logical, params, args)                                                                    \
    EDGELLM_EXPORT RETURN_##domain name params                                                                         \
    try                                                                                                                \
    {                                                                                                                  \
        static Api const& api = *findApi(EDGELLM_STRING(name));                                                        \
        using Function = RETURN_##domain(*) params;                                                                    \
        static Function real = reinterpret_cast<Function>(resolve(api));                                               \
        return [&](auto... forwarded) { return invoke(api, real, forwarded...); } args;                                \
    }                                                                                                                  \
    catch (...)                                                                                                        \
    {                                                                                                                  \
        internalError(EDGELLM_STRING(name));                                                                           \
    }
#include "wrappers.inc"
#undef STATUS

EDGELLM_EXPORT cudaError_t cudaGetLastError()
try
{
    static Api const& api = *findApi("cudaGetLastError");
    static auto real = reinterpret_cast<cudaError_t (*)()>(resolve(api));
    CallDepth depth;
    if (depth.outer)
    {
        auto decision = begin(api);
        if (decision.inject)
        {
            shadowError = cudaSuccess;
            return static_cast<cudaError_t>(decision.error);
        }
        if (shadowError != cudaSuccess)
        {
            auto result = shadowError;
            shadowError = cudaSuccess;
            return result;
        }
    }
    auto result = real != nullptr ? real() : cudaErrorSharedObjectSymbolNotFound;
    if (depth.outer)
        finish(api, result, real == nullptr);
    return result;
}

catch (...)
{
    internalError("cudaGetLastError");
}

EDGELLM_EXPORT cudaError_t cudaPeekAtLastError()
try
{
    static Api const& api = *findApi("cudaPeekAtLastError");
    static auto real = reinterpret_cast<cudaError_t (*)()>(resolve(api));
    CallDepth depth;
    if (depth.outer)
    {
        auto decision = begin(api);
        if (decision.inject)
            return static_cast<cudaError_t>(decision.error);
        if (shadowError != cudaSuccess)
            return shadowError;
    }
    auto result = real != nullptr ? real() : cudaErrorSharedObjectSymbolNotFound;
    if (depth.outer)
        finish(api, result, real == nullptr);
    return result;
}

catch (...)
{
    internalError("cudaPeekAtLastError");
}

#define ERROR_TEXT(name)                                                                                               \
    EDGELLM_EXPORT char const* name(cudaError_t error)                                                                 \
    try                                                                                                                \
    {                                                                                                                  \
        static Api const& api = *findApi(#name);                                                                       \
        static auto real = reinterpret_cast<char const* (*) (cudaError_t)>(resolve(api));                              \
        CallDepth depth;                                                                                               \
        if (depth.outer)                                                                                               \
            begin(api);                                                                                                \
        if (real != nullptr)                                                                                           \
            return real(error);                                                                                        \
        if (depth.outer)                                                                                               \
            finish(api, 1, true);                                                                                      \
        return "CUDA error text unavailable (interposer resolver failed)";                                             \
    }                                                                                                                  \
    catch (...)                                                                                                        \
    {                                                                                                                  \
        internalError(#name);                                                                                          \
    }
ERROR_TEXT(cudaGetErrorName)
ERROR_TEXT(cudaGetErrorString)
#undef ERROR_TEXT

#define DRIVER_ERROR_TEXT(name)                                                                                        \
    EDGELLM_EXPORT CUresult name(CUresult error, char const** text)                                                    \
    try                                                                                                                \
    {                                                                                                                  \
        static Api const& api = *findApi(#name);                                                                       \
        static auto real = reinterpret_cast<CUresult (*)(CUresult, char const**)>(resolve(api));                       \
        return invoke(api, real, error, text);                                                                         \
    }                                                                                                                  \
    catch (...)                                                                                                        \
    {                                                                                                                  \
        internalError(#name);                                                                                          \
    }
DRIVER_ERROR_TEXT(cuGetErrorName)
DRIVER_ERROR_TEXT(cuGetErrorString)
#undef DRIVER_ERROR_TEXT
