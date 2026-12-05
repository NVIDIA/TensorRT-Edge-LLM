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

// STATUS(domain, exported name, logical name, parameters, arguments)
STATUS(Runtime, cudaDeviceGetAttribute, cudaDeviceGetAttribute, (int* value, cudaDeviceAttr attr, int device),
    (value, attr, device))
STATUS(Runtime, cudaDeviceSynchronize, cudaDeviceSynchronize, (), ())
STATUS(Runtime, cudaEventCreate, cudaEventCreate, (cudaEvent_t * event), (event))
STATUS(Runtime, cudaEventCreateWithFlags, cudaEventCreateWithFlags, (cudaEvent_t * event, unsigned int flags),
    (event, flags))
STATUS(Runtime, cudaEventDestroy, cudaEventDestroy, (cudaEvent_t event), (event))
STATUS(Runtime, cudaEventElapsedTime, cudaEventElapsedTime, (float* ms, cudaEvent_t start, cudaEvent_t end),
    (ms, start, end))
STATUS(Runtime, cudaEventRecord, cudaEventRecord, (cudaEvent_t event, cudaStream_t stream), (event, stream))
STATUS(Runtime, cudaEventSynchronize, cudaEventSynchronize, (cudaEvent_t event), (event))
STATUS(Runtime, cudaEventQuery, cudaEventQuery, (cudaEvent_t event), (event))
STATUS(Runtime, cudaFree, cudaFree, (void* ptr), (ptr))
#if CUDART_VERSION >= 11020
STATUS(Runtime, cudaFreeAsync, cudaFreeAsync, (void* ptr, cudaStream_t stream), (ptr, stream))
STATUS(Runtime, cudaMallocAsync, cudaMallocAsync, (void** ptr, size_t size, cudaStream_t stream), (ptr, size, stream))
#endif
STATUS(Runtime, cudaFreeHost, cudaFreeHost, (void* ptr), (ptr))
STATUS(Runtime, cudaFuncSetAttribute, cudaFuncSetAttribute, (void const* function, cudaFuncAttribute attr, int value),
    (function, attr, value))
STATUS(Runtime, cudaFuncGetAttributes, cudaFuncGetAttributes, (cudaFuncAttributes * attr, void const* function),
    (attr, function))
STATUS(Runtime, cudaGetDevice, cudaGetDevice, (int* device), (device))
STATUS(Runtime, cudaGetDeviceCount, cudaGetDeviceCount, (int* count), (count))
STATUS(Runtime, cudaGetDeviceProperties, cudaGetDeviceProperties, (cudaDeviceProp * prop, int device), (prop, device))
STATUS(Runtime, cudaGraphDestroy, cudaGraphDestroy, (cudaGraph_t graph), (graph))
STATUS(Runtime, cudaGraphExecDestroy, cudaGraphExecDestroy, (cudaGraphExec_t graph), (graph))
#if CUDART_VERSION >= 12000
STATUS(Runtime, cudaGraphInstantiate, cudaGraphInstantiate,
    (cudaGraphExec_t * exec, cudaGraph_t graph, unsigned long long flags), (exec, graph, flags))
#else
STATUS(Runtime, cudaGraphInstantiate, cudaGraphInstantiate,
    (cudaGraphExec_t * exec, cudaGraph_t graph, cudaGraphNode_t* errorNode, char* log, size_t size),
    (exec, graph, errorNode, log, size))
#endif
STATUS(Runtime, cudaGraphLaunch, cudaGraphLaunch, (cudaGraphExec_t exec, cudaStream_t stream), (exec, stream))
STATUS(Runtime, cudaLaunchKernel, cudaLaunchKernel,
    (void const* function, dim3 grid, dim3 block, void** args, size_t shared, cudaStream_t stream),
    (function, grid, block, args, shared, stream))
#if CUDART_VERSION >= 11080
STATUS(Runtime, cudaLaunchKernelExC, cudaLaunchKernelEx,
    (cudaLaunchConfig_t const* config, void const* function, void** args), (config, function, args))
#endif
STATUS(Runtime, cudaMalloc, cudaMalloc, (void** ptr, size_t size), (ptr, size))
STATUS(Runtime, cudaMallocHost, cudaMallocHost, (void** ptr, size_t size), (ptr, size))
STATUS(Runtime, cudaHostAlloc, cudaHostAlloc, (void** ptr, size_t size, unsigned int flags), (ptr, size, flags))
STATUS(Runtime, cudaMemGetInfo, cudaMemGetInfo, (size_t* freeBytes, size_t* totalBytes), (freeBytes, totalBytes))
STATUS(Runtime, cudaMemcpy, cudaMemcpy, (void* dst, void const* src, size_t count, cudaMemcpyKind kind),
    (dst, src, count, kind))
STATUS(Runtime, cudaMemcpyAsync, cudaMemcpyAsync,
    (void* dst, void const* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream),
    (dst, src, count, kind, stream))
STATUS(Runtime, cudaMemcpyFromSymbol, cudaMemcpyFromSymbol,
    (void* dst, void const* symbol, size_t count, size_t offset, cudaMemcpyKind kind),
    (dst, symbol, count, offset, kind))
STATUS(Runtime, cudaMemset, cudaMemset, (void* ptr, int value, size_t count), (ptr, value, count))
STATUS(Runtime, cudaMemsetAsync, cudaMemsetAsync, (void* ptr, int value, size_t count, cudaStream_t stream),
    (ptr, value, count, stream))
STATUS(Runtime, cudaOccupancyMaxActiveBlocksPerMultiprocessor, cudaOccupancyMaxActiveBlocksPerMultiprocessor,
    (int* blocks, void const* function, int blockSize, size_t shared), (blocks, function, blockSize, shared))
STATUS(Runtime, cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags,
    cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags,
    (int* blocks, void const* function, int blockSize, size_t shared, unsigned int flags),
    (blocks, function, blockSize, shared, flags))
STATUS(Runtime, cudaSetDevice, cudaSetDevice, (int device), (device))
STATUS(Runtime, cudaStreamBeginCapture, cudaStreamBeginCapture, (cudaStream_t stream, cudaStreamCaptureMode mode),
    (stream, mode))
STATUS(Runtime, cudaStreamCreate, cudaStreamCreate, (cudaStream_t * stream), (stream))
STATUS(Runtime, cudaStreamCreateWithFlags, cudaStreamCreateWithFlags, (cudaStream_t * stream, unsigned int flags),
    (stream, flags))
STATUS(Runtime, cudaStreamDestroy, cudaStreamDestroy, (cudaStream_t stream), (stream))
STATUS(Runtime, cudaStreamEndCapture, cudaStreamEndCapture, (cudaStream_t stream, cudaGraph_t* graph), (stream, graph))
STATUS(Runtime, cudaStreamQuery, cudaStreamQuery, (cudaStream_t stream), (stream))
STATUS(Runtime, cudaStreamSynchronize, cudaStreamSynchronize, (cudaStream_t stream), (stream))
STATUS(Runtime, cudaStreamWaitEvent, cudaStreamWaitEvent, (cudaStream_t stream, cudaEvent_t event, unsigned int flags),
    (stream, event, flags))
STATUS(Driver, cuFuncSetAttribute, cuFuncSetAttribute, (CUfunction function, CUfunction_attribute attr, int value),
    (function, attr, value))
STATUS(Driver, cuLaunchKernel, cuLaunchKernel,
    (CUfunction function, unsigned int gx, unsigned int gy, unsigned int gz, unsigned int bx, unsigned int by,
        unsigned int bz, unsigned int shared, CUstream stream, void** params, void** extra),
    (function, gx, gy, gz, bx, by, bz, shared, stream, params, extra))
STATUS(Driver, cuModuleGetFunction, cuModuleGetFunction, (CUfunction * function, CUmodule module, char const* name),
    (function, module, name))
STATUS(Driver, cuModuleGetGlobal, cuModuleGetGlobal,
    (CUdeviceptr * ptr, size_t* size, CUmodule module, char const* name), (ptr, size, module, name))
STATUS(Driver, cuModuleLoadData, cuModuleLoadData, (CUmodule * module, void const* image), (module, image))
STATUS(Driver, cuModuleUnload, cuModuleUnload, (CUmodule module), (module))
STATUS(Driver, cuInit, cuInit, (unsigned int flags), (flags))
