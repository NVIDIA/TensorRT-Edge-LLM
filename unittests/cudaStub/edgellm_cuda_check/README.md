<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Edge-LLM CUDA check interposer

This first implementation provides real CUDA forwarding, deterministic synthetic
error injection, the `-2` error-followed-by-CUDA-call check, and per-API reporting.
It is a Linux development/test tool. Resource, phase, ownership, capture, and
asynchronous-completion validation are outside its current scope.
It never launches a deliberately faulty kernel or makes a CUDA context fatal.
Tool contract violations and internal failures can intentionally call `abort()`.

The library is part of the [CUDA stub test framework](../README.md). This file
documents its control and forwarding contract; the parent README describes the
framework architecture, process runner, and test extension workflow.

## Build and run

The main project builds target `edgellm_cuda_check` when its CUDA check tests are
enabled. The library can also be built independently using the project's headers:

```sh
cmake -S unittests/cudaStub/edgellm_cuda_check -B /tmp/edgellm-cuda-check \
  -DCUDA_DIR=/usr/local/cuda -DEDGELLM_CUDA_CHECK_BUILD_PROBE=ON
cmake --build /tmp/edgellm-cuda-check -j4
python3 unittests/cudaStub/edgellm_cuda_check/probes/run_probes.py \
  --library /tmp/edgellm-cuda-check/libedgellm_cuda_check.so \
  --probe /tmp/edgellm-cuda-check/edgellmCudaCheckProbe \
  --reports /tmp/edgellm-cuda-check/reports
```

Set `CUDA_DIR` to the toolchain used by the application. No particular CUDA version
is required by the injection policy. The wrappers compile against that toolchain's
public declarations; conditional compilation handles a few API availability and
signature differences. Recompile for a different toolchain. The optional probe
requires a working NVIDIA GPU; the interposer library itself does not link either
`libcudart` or `libcuda` (check its `DT_NEEDED`).

Preload only the target process, not the surrounding test runner or shell:

```sh
env LD_PRELOAD=/absolute/path/libedgellm_cuda_check.so \
  CUD_ERR_MOCK=0 CUD_ERR_DIR=/tmp/case-unique-report \
  /absolute/path/cudaStubTest --gtest_filter=SelectedSuite.SelectedTest
```

## Control contract

Include `include/errorInjectionApi.h`; no control C ABI or extra library link is
needed. `setCudaError(function, error, number)`, `clearCudaError()`, and
`ScopedCudaError(function, error, number)` update the environment. The struct
`CudaNegativeTestCase` and its overloads are also available.

| Variable | Meaning |
|---|---|
| `CUD_ERR_FUNC` | Supported actual symbol or logical API name; see the manifest |
| `CUD_ERR_VAL` | Error enum name from the selected public headers, or its decimal value; must be non-success and match the Runtime/Driver domain; omitted means `cudaErrorUnknown` / `CUDA_ERROR_UNKNOWN` |
| `CUD_ERR_NUM` | `0`: disabled; positive N: only the Nth matching call fails; `-1`: every matching call fails; `-2`: first matching call fails and arms a global abort check |
| `CUD_ERR_MOCK` | Unset or `0`; other values fail explicitly; no simulated compute backend |
| `CUD_ERR_DIR` | Per-process HTML report directory; unset means no HTML output |
| `EDGELLM_CUDA_CHECK_GENERATION` | Internal epoch updated by the helper so identical consecutive settings restart counting |

Counters are process-wide across host threads. Each helper `setCudaError` starts a
new rule, even when all three public values match the previous rule. Setting or
clearing configuration requires that no other host thread be calling CUDA. An
asynchronous operation already on the GPU is not itself a host environment reader.
Direct environment configuration at process launch is supported. Re-setting
identical environment strings without the helper is not an observable reset.

Only one scope is active at a time. Its destructor clears configuration rather
than restoring an outer rule. Helpers must not overwrite an enclosing scope.
Clear or rearm resets the matching counter, the abort latch, and synthetic
last-error state; aggregated report counts remain for the process lifetime.

`-2` aborts on the next intercepted non-diagnostic CUDA call, including another
call to the injection target. The following diagnostics are exempt:
`cudaGetLastError`, `cudaPeekAtLastError`, `cudaGetErrorName`, `cudaGetErrorString`,
`cuGetErrorName`, `cuGetErrorString`. Consuming the Runtime last-error shadow does
not release the global abort latch. Clear configuration before intentional test
cleanup. A call already in flight when the latch is armed cannot be rolled back.

An injected error returns before invoking the real CUDA function and leaves its
output parameters unchanged. Runtime injections set a thread-local synthetic
last-error value. Peek preserves it and Get consumes it once; consuming a synthetic
value does not clear a separate error stored by the real Runtime. Driver injections
do not set the Runtime shadow. Successful later calls do not implicitly consume
it. Use a non-success status appropriate to the tested call; injection of
`cudaErrorNotReady` is a synthetic return, not proof of completed work.

Unknown API names, unsupported return types, invalid errors/N, and enabled mock
mode emit `CONFIG_ERROR` then abort when the next intercepted call examines the
configuration. Invalid helper arguments or an environment update failure abort
immediately. Missing real symbols return the corresponding Runtime/Driver shared
object symbol error and emit `RESOLVE_ERROR`. An unexpected C++ exception inside a
wrapper emits `INTERNAL_ERROR` and aborts rather than escaping the CUDA C ABI.

## Evidence and limitations

Each injection emits exactly one stderr line:

```text
[EDGELLM_CUDA_CHECK] INJECT api=cudaDeviceGetAttribute error=1 call=2 logical=cudaDeviceGetAttribute
```

An error-after-error violation emits `ABORT api=<trigger>`. A normal process exit
writes `CUD_ERR_DIR/libcuda_call_summary.html` with actual/logical API, Runtime or
Driver, calls, injections, real non-success statuses, separate NotReady statuses,
and resolver errors. `Real error codes` records a JSON object of numeric error
code to count for each API, for example `{"1":2}`. These counts exclude synthetic
injections, diagnostic shadow reads, resolver failures, and NotReady returns;
their sum equals that row's `Real non-success statuses`. A real last-error query
that returns a backend error is itself an observed real non-success return.
The component validator rejects undeclared real errors even if GoogleTest passes;
see the parent README for the per-case allowance contract.

Counts cover outer intercepted API calls; CUDA calls nested
inside a forwarded call bypass injection and recording to protect runtime
bootstrap. Diagnostic shadow reads are counted as calls, not fresh injections or
real failures. A harness must verify case execution and injection hits; return
code zero or library presence alone is insufficient.

The final column is an **observational API-name match** against the TRT reference
`certified/functions.txt` at commit
`9f7cbc9acf154e4c8f55eaf9c285825966417ece`. It is not certification, parameter
validation, or a policy gate. Only the covered-name intersection is stored in
`src/reference_safety_apis.inc`.

Use a different directory for each process. The report is a normal-exit `atexit`
snapshot; aborts, signals, `_exit`, or CUDA calls by later exit callbacks are not
included. Abort tests must verify the child signal and stderr marker rather than
requiring an HTML report. Report write failures emit `REPORT_ERROR` and must fail
the harness's evidence check.

Direct dynamic ELF calls are supported. Explicit `dlsym` lookups on the real
library and CUDA proc-address queries can bypass this interposer; they are not
rewritten. PTDS-suffixed entry points and legacy ABI aliases absent from the
selected headers are not exported automatically. Statically linked cudart calls
cannot be assumed intercepted. See [MANIFEST.md](MANIFEST.md) for scope. No
unintercepted call may be counted as covered merely because preload was enabled.
