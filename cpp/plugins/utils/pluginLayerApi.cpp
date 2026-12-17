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

#include "pluginLayerApi.h"
#include "common/checkMacros.h"
#include "common/dynamicLibrary.h"
#include "common/logger.h"
#include "common/trtUtils.h"

#include <NvInfer.h>
#include <typeinfo>

namespace trt_edgellm
{
namespace plugins
{
namespace
{

// PYBIND11_PLATFORM_ABI_ID from pybind11/conduit/pybind11_platform_abi_id.h for the toolchains Edge-LLM supports.
#if defined(_MSC_VER) && defined(_MT) && defined(_DLL) && (_MSC_VER / 100 == 19) && !defined(_DEBUG)
constexpr char const* kPYBIND11_PLATFORM_ABI_ID = "msvc_md_mscver19";
#elif defined(_MSC_VER) && defined(_MT) && defined(_DLL) && (_MSC_VER / 100 == 19)
constexpr char const* kPYBIND11_PLATFORM_ABI_ID = "msvc_md_mscver19_debug";
#elif !defined(_MSC_VER) && defined(_GLIBCXX_USE_CXX11_ABI) && defined(__GXX_ABI_VERSION) && __GXX_ABI_VERSION >= 1002 \
    && __GXX_ABI_VERSION < 2000
constexpr char const* kPYBIND11_PLATFORM_ABI_ID
    = "system_libstdcpp_gxx_abi_1xxx_use_cxx11_abi_" TRT_EDGELLM_STRINGIFY(_GLIBCXX_USE_CXX11_ABI);
#else
constexpr char const* kPYBIND11_PLATFORM_ABI_ID = nullptr;
#endif

#if IS_TRT_RTX
//! TensorRT-RTX private network API, as declared by TensorRT's ONNX parser (parsers/onnx/ImporterContext.cpp).
struct INetworkDefinitionPrivate
{
    //! Equivalent to INetworkDefinition::addPluginV3. Available since version 1.
    nvinfer1::IPluginV3Layer* (*addPluginV3)(nvinfer1::INetworkDefinition& network, nvinfer1::ITensor* const* inputs,
        int32_t nbInputs, nvinfer1::ITensor* const* shapeInputs, int32_t nbShapeInputs,
        nvinfer1::IPluginV3& plugin) noexcept;

    static constexpr uint64_t kAPI_ID = 0xB38F642A771BA941;
    static constexpr int32_t kVERSION = 1;
};

#if defined(_WIN32)
constexpr char const* kTENSORRT_LIBRARY
    = "tensorrt_rtx_" TRT_EDGELLM_STRINGIFY(NV_TENSORRT_MAJOR) "_" TRT_EDGELLM_STRINGIFY(NV_TENSORRT_MINOR) ".dll";
#else
constexpr char const* kTENSORRT_LIBRARY = "libtensorrt_rtx.so." TRT_EDGELLM_STRINGIFY(NV_TENSORRT_MAJOR);
#endif

//! Resolve the private network API from the TensorRT-RTX library this plugin library links.
INetworkDefinitionPrivate const* privateNetworkApi() noexcept
{
    static INetworkDefinitionPrivate const* const api = []() -> INetworkDefinitionPrivate const* {
        using GetPrivateApi = void* (*) (uint64_t, int32_t);
#if defined(_WIN32)
        void* const library = static_cast<void*>(GetModuleHandleA(kTENSORRT_LIBRARY));
#else
        void* const library = dlopen(kTENSORRT_LIBRARY, RTLD_LAZY | RTLD_NOLOAD);
#endif
        if (library == nullptr)
        {
            LOG_ERROR("%s is not loaded", kTENSORRT_LIBRARY);
            return nullptr;
        }
        auto const getPrivateApi
            = reinterpret_cast<GetPrivateApi>(trt_edgellm::getDynamicLibrarySymbol(library, "getPrivateApi_INTERNAL"));
        if (getPrivateApi == nullptr)
        {
            LOG_ERROR("%s does not export getPrivateApi_INTERNAL", kTENSORRT_LIBRARY);
            return nullptr;
        }
        auto const* const result = static_cast<INetworkDefinitionPrivate const*>(
            getPrivateApi(INetworkDefinitionPrivate::kAPI_ID, INetworkDefinitionPrivate::kVERSION));
        if (result == nullptr || result->addPluginV3 == nullptr)
        {
            LOG_ERROR("%s does not provide the private network API", kTENSORRT_LIBRARY);
            return nullptr;
        }
        return result;
    }();
    return api;
}
#endif

//! Implements edgellmAddPluginV3.
void* addPluginV3Layer(void* network, void* const* inputs, int32_t nbInputs, void* const* shapeInputs,
    int32_t nbShapeInputs, void* plugin) noexcept
{
    if (network == nullptr || plugin == nullptr || nbInputs < 0 || nbShapeInputs < 0
        || (nbInputs > 0 && inputs == nullptr) || (nbShapeInputs > 0 && shapeInputs == nullptr))
    {
        LOG_ERROR("edgellmAddPluginV3: invalid arguments");
        return nullptr;
    }
    auto& net = *static_cast<nvinfer1::INetworkDefinition*>(network);
    auto* const* const tensors = reinterpret_cast<nvinfer1::ITensor* const*>(inputs);
    auto* const* const shapeTensors = reinterpret_cast<nvinfer1::ITensor* const*>(shapeInputs);
    auto& pluginV3 = *static_cast<nvinfer1::IPluginV3*>(plugin);
#if IS_TRT_RTX
    INetworkDefinitionPrivate const* const api = privateNetworkApi();
    if (api == nullptr)
    {
        return nullptr;
    }
    return api->addPluginV3(net, tensors, nbInputs, shapeTensors, nbShapeInputs, pluginV3);
#else
    return net.addPluginV3(tensors, nbInputs, shapeTensors, nbShapeInputs, pluginV3);
#endif
}

//! Implements edgellmPybind11PlatformAbiId.
char const* pybind11PlatformAbiId() noexcept
{
    return kPYBIND11_PLATFORM_ABI_ID;
}

} // namespace
} // namespace plugins
} // namespace trt_edgellm

extern "C" EDGELLM_PLUGIN_EXPORT char const* edgellmPybind11PlatformAbiId() noexcept
{
    return trt_edgellm::plugins::pybind11PlatformAbiId();
}

extern "C" EDGELLM_PLUGIN_EXPORT char const* edgellmTypeInfoCapsuleName() noexcept
{
    return typeid(std::type_info).name();
}

extern "C" EDGELLM_PLUGIN_EXPORT void const* edgellmTensorRTTypeInfo(int32_t kind) noexcept
{
    switch (kind)
    {
    case kEDGELLM_TRT_TYPE_NETWORK_DEFINITION: return &typeid(nvinfer1::INetworkDefinition);
    case kEDGELLM_TRT_TYPE_TENSOR: return &typeid(nvinfer1::ITensor);
    case kEDGELLM_TRT_TYPE_PLUGIN_V3: return &typeid(nvinfer1::IPluginV3);
    default: return nullptr;
    }
}

extern "C" EDGELLM_PLUGIN_EXPORT void* edgellmAddPluginV3(void* network, void* const* inputs, int32_t nbInputs,
    void* const* shapeInputs, int32_t nbShapeInputs, void* plugin) noexcept
{
    return trt_edgellm::plugins::addPluginV3Layer(network, inputs, nbInputs, shapeInputs, nbShapeInputs, plugin);
}
