<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Supported API manifest

`src/wrappers.inc` defines the status-returning wrappers. Diagnostic wrappers are
in `src/interposer.cpp`. Current headers produce **57 exported CUDA C entries**:
48 Runtime and 9 Driver. The complete 49-name first-party source inventory is
represented, including C++ helper-to-C-entry mappings; actual interception still
requires a dynamic call through an exported entry.

| Domain | Header API / exported entry | Injection rule logical name |
|---|---|---|
| Driver | `cuFuncSetAttribute` | `cuFuncSetAttribute` |
| Driver | `cuGetErrorName` | `cuGetErrorName` |
| Driver | `cuGetErrorString` | `cuGetErrorString` |
| Driver | `cuInit` | `cuInit` |
| Driver | `cuLaunchKernel` | `cuLaunchKernel` |
| Driver | `cuModuleGetFunction` | `cuModuleGetFunction` |
| Driver | `cuModuleGetGlobal_v2 (header alias)` | `cuModuleGetGlobal` |
| Driver | `cuModuleLoadData` | `cuModuleLoadData` |
| Driver | `cuModuleUnload` | `cuModuleUnload` |
| Runtime | `cudaDeviceGetAttribute` | `cudaDeviceGetAttribute` |
| Runtime | `cudaDeviceSynchronize` | `cudaDeviceSynchronize` |
| Runtime | `cudaEventCreate` | `cudaEventCreate` |
| Runtime | `cudaEventCreateWithFlags` | `cudaEventCreateWithFlags` |
| Runtime | `cudaEventDestroy` | `cudaEventDestroy` |
| Runtime | `cudaEventElapsedTime` | `cudaEventElapsedTime` |
| Runtime | `cudaEventQuery` | `cudaEventQuery` |
| Runtime | `cudaEventRecord` | `cudaEventRecord` |
| Runtime | `cudaEventSynchronize` | `cudaEventSynchronize` |
| Runtime | `cudaFree` | `cudaFree` |
| Runtime | `cudaFreeAsync` | `cudaFreeAsync` |
| Runtime | `cudaFreeHost` | `cudaFreeHost` |
| Runtime | `cudaFuncGetAttributes` | `cudaFuncGetAttributes` |
| Runtime | `cudaFuncSetAttribute` | `cudaFuncSetAttribute` |
| Runtime | `cudaGetDevice` | `cudaGetDevice` |
| Runtime | `cudaGetDeviceCount` | `cudaGetDeviceCount` |
| Runtime | `cudaGetDeviceProperties` | `cudaGetDeviceProperties` |
| Runtime | `cudaGetErrorName` | `cudaGetErrorName` |
| Runtime | `cudaGetErrorString` | `cudaGetErrorString` |
| Runtime | `cudaGetLastError` | `cudaGetLastError` |
| Runtime | `cudaGraphDestroy` | `cudaGraphDestroy` |
| Runtime | `cudaGraphExecDestroy` | `cudaGraphExecDestroy` |
| Runtime | `cudaGraphInstantiate` | `cudaGraphInstantiate` |
| Runtime | `cudaGraphLaunch` | `cudaGraphLaunch` |
| Runtime | `cudaHostAlloc` | `cudaHostAlloc` |
| Runtime | `cudaLaunchKernel` | `cudaLaunchKernel` |
| Runtime | `cudaLaunchKernelExC` | `cudaLaunchKernelEx` |
| Runtime | `cudaMalloc` | `cudaMalloc` |
| Runtime | `cudaMallocAsync` | `cudaMallocAsync` |
| Runtime | `cudaMallocHost` | `cudaMallocHost` |
| Runtime | `cudaMemGetInfo` | `cudaMemGetInfo` |
| Runtime | `cudaMemcpy` | `cudaMemcpy` |
| Runtime | `cudaMemcpyAsync` | `cudaMemcpyAsync` |
| Runtime | `cudaMemcpyFromSymbol` | `cudaMemcpyFromSymbol` |
| Runtime | `cudaMemset` | `cudaMemset` |
| Runtime | `cudaMemsetAsync` | `cudaMemsetAsync` |
| Runtime | `cudaOccupancyMaxActiveBlocksPerMultiprocessor` | `cudaOccupancyMaxActiveBlocksPerMultiprocessor` |
| Runtime | `cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` | `cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` |
| Runtime | `cudaPeekAtLastError` | `cudaPeekAtLastError` |
| Runtime | `cudaSetDevice` | `cudaSetDevice` |
| Runtime | `cudaStreamBeginCapture` | `cudaStreamBeginCapture` |
| Runtime | `cudaStreamCreate` | `cudaStreamCreate` |
| Runtime | `cudaStreamCreateWithFlags` | `cudaStreamCreateWithFlags` |
| Runtime | `cudaStreamDestroy` | `cudaStreamDestroy` |
| Runtime | `cudaStreamEndCapture` | `cudaStreamEndCapture` |
| Runtime | `cudaStreamQuery` | `cudaStreamQuery` |
| Runtime | `cudaStreamSynchronize` | `cudaStreamSynchronize` |
| Runtime | `cudaStreamWaitEvent` | `cudaStreamWaitEvent` |

`cudaLaunchKernelEx` is a C++ template: target its `cudaLaunchKernelExC` wrapper
using either name. `cuModuleGetGlobal` and the actual `_v2` name select the same
rule. For occupancy, target the actual C entry used by the caller; C++ helpers
frequently call the `WithFlags` entry. The two occupancy C entries remain separate
rules so explicit entry-specific tests have unambiguous counters.

`cudaGetErrorName` and `cudaGetErrorString` are diagnostic text-returning APIs,
not error-status injection targets. Other diagnostic entries return CUDA status
and can be explicitly targeted; ordinary target rules do not inject into them.

`cudaMallocAsync`/`cudaFreeAsync` and `cudaLaunchKernelExC` are compiled only when
the selected headers supply those declarations. `cudaGraphInstantiate` uses the
selected headers' signature. These compile-time API adaptations do not gate the
injection policy on a Toolkit version. This manifest does not promise a universal
precompiled ABI across toolchains.

Additional entries beyond the source inventory support binary-generated calls,
fixture setup, and library probes: `cudaFuncGetAttributes`, `cudaEventCreateWithFlags`,
`cudaEventQuery`, `cudaHostAlloc`, `cudaStreamWaitEvent`, `cuInit`, `cuModuleUnload`,
and `cuGetErrorString`. The observed SafeCUDA name classification is a report-only
snapshot and has no rejection behavior.

Not implemented: allocation ranges/types/ownership, resource generations,
stream/event lifecycle validation, capture state machines, initialization versus
inference phase enforcement, asynchronous completion/synchronization emulation,
full caller attribution, arbitrary CUDA API generation, a mock compute backend,
`dlsym`/proc-address interception, or every legacy/PTDS alias. The initial Edge-LLM
negative tests use direct calls and assert each expected injection hit.
