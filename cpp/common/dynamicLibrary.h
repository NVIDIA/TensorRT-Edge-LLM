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

#include "logger.h"
#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace trt_edgellm
{

#if defined(_WIN32)
inline constexpr char kDEFAULT_EDGELLM_PLUGIN_PATH[] = "NvInfer_edgellm_plugin.dll";

//! @brief Open a dynamic library and return its native handle.
inline void* openDynamicLibrary(char const* path) noexcept
{
    return static_cast<void*>(LoadLibraryA(path));
}

//! @brief Close a dynamic library handle.
inline void closeDynamicLibrary(void* handle) noexcept
{
    FreeLibrary(static_cast<HMODULE>(handle));
}

//! @brief Log the platform error from a failed dynamic library load.
inline void logDynamicLibraryOpenError(char const* path) noexcept
{
    LOG_ERROR("Cannot open plugin library %s (Windows error %lu)", path, static_cast<unsigned long>(GetLastError()));
}

//! @brief Resolve a symbol from a loaded dynamic library.
inline void* getDynamicLibrarySymbol(void* handle, char const* name) noexcept
{
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle), name));
}

//! @brief Resolve a symbol from the loaded TensorRT Edge-LLM plugin library.
inline void* getLoadedEdgellmPluginSymbol(char const* name) noexcept
{
    HMODULE const module = GetModuleHandleA(kDEFAULT_EDGELLM_PLUGIN_PATH);
    return module == nullptr ? nullptr : getDynamicLibrarySymbol(static_cast<void*>(module), name);
}
#else
inline constexpr char kDEFAULT_EDGELLM_PLUGIN_PATH[] = "build/libNvInfer_edgellm_plugin.so";

//! @brief Open a dynamic library and return its native handle.
inline void* openDynamicLibrary(char const* path) noexcept
{
    // RTLD_GLOBAL exposes plugin registration entry points to runtime resource
    // registration through dlsym(RTLD_DEFAULT, ...), avoiding build-time plugin
    // linkage and duplicate CUDA device code. RTLD_NODELETE keeps TensorRT plugin
    // code mapped through engine teardown.
    return dlopen(path, RTLD_LAZY | RTLD_GLOBAL | RTLD_NODELETE);
}

//! @brief Close a dynamic library handle.
inline void closeDynamicLibrary(void* handle) noexcept
{
    dlclose(handle);
}

//! @brief Log the platform error from a failed dynamic library load.
inline void logDynamicLibraryOpenError(char const* path) noexcept
{
    LOG_ERROR("Cannot open plugin library %s: %s", path, dlerror());
}

//! @brief Resolve a symbol from a loaded dynamic library.
inline void* getDynamicLibrarySymbol(void* handle, char const* name) noexcept
{
    return dlsym(handle, name);
}

//! @brief Resolve a symbol from the loaded TensorRT Edge-LLM plugin library.
inline void* getLoadedEdgellmPluginSymbol(char const* name) noexcept
{
    return dlsym(RTLD_DEFAULT, name);
}
#endif

/*!
 * @brief Custom deleter for dynamic library handles.
 */
struct DlDeleter
{
    //! @brief Delete operator for library handles.
    void operator()(void* handle) const noexcept
    {
        if (handle)
        {
            closeDynamicLibrary(handle);
        }
    }
};

} // namespace trt_edgellm
