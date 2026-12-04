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

// Observational API-name intersection with TRT certified/functions.txt
// commit 9f7cbc9acf154e4c8f55eaf9c285825966417ece. Not certification.
"cuFuncSetAttribute", "cuGetErrorName", "cuGetErrorString", "cuInit", "cuLaunchKernel", "cuModuleGetFunction",
    "cuModuleGetGlobal", "cuModuleLoadData", "cuModuleUnload", "cudaDeviceGetAttribute", "cudaDeviceSynchronize",
    "cudaEventCreate", "cudaEventCreateWithFlags", "cudaEventDestroy", "cudaEventElapsedTime", "cudaEventQuery",
    "cudaEventRecord", "cudaEventSynchronize", "cudaFree", "cudaFreeHost", "cudaFuncGetAttributes",
    "cudaFuncSetAttribute", "cudaGetDevice", "cudaGetDeviceCount", "cudaGetDeviceProperties", "cudaGetErrorName",
    "cudaGetErrorString", "cudaGetLastError", "cudaGraphDestroy", "cudaGraphExecDestroy", "cudaGraphInstantiate",
    "cudaGraphLaunch", "cudaHostAlloc", "cudaLaunchKernel", "cudaLaunchKernelExC", "cudaMalloc", "cudaMallocHost",
    "cudaMemGetInfo", "cudaMemcpyAsync", "cudaMemsetAsync", "cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags",
    "cudaPeekAtLastError", "cudaSetDevice", "cudaStreamBeginCapture", "cudaStreamCreateWithFlags", "cudaStreamDestroy",
    "cudaStreamEndCapture", "cudaStreamQuery", "cudaStreamSynchronize", "cudaStreamWaitEvent",
