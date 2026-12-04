<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# CUDA stub test framework

This framework runs C++ / GoogleTest tests against real Edge-LLM APIs while a
preloaded CUDA interposer injects selected error returns. GoogleTest checks the
application's behavior. The existing `tests/defs/test_common.py` pytest module
launches tests through the shared `run_command` helper and checks execution and
injection evidence. There is no separate CUDA-stub process runner.

It uses the existing `gtest_main` and `edgellmCore`, standard CUDA, and a working
GPU. Tests live in this directory and are excluded from the ordinary unit-test
executable.

## Architecture

The framework's C++ tests and interposer live together under this directory:

```text
unittests/cudaStub/
  README.md                  # Framework architecture and usage
  CMakeLists.txt             # Interposer and component-test targets
  cudaInitializationTest.cpp # Example component tests
  test_result_validation.py  # Host-only evidence-validation regressions
  edgellm_cuda_check/
    README.md                # Library control contract and limitations
    MANIFEST.md              # Supported CUDA entry points
    CMakeLists.txt           # Also supports standalone library builds
    generate_error_names.py
    include/                 # Environment-based injection control
    src/                     # CUDA wrappers, forwarding, and reporting
    probes/                  # Library contract and expected-abort probes
tests/
  defs/test_common.py         # Existing pytest module, including CUDA stub UTs
  defs/utils/cuda_stub.py     # Artifact validation only; no subprocess logic
  pytest_helpers.py          # Shared run_command and remote artifact access
  test_lists/cuda_stub.yml    # Exact GoogleTest cases selected by pytest
```

```mermaid
flowchart LR
    CTest[Optional CTest entry] --> Pytest[test_common.py / pytest]
    List[cuda_stub.yml] --> Pytest
    Pytest --> Executor[Shared run_command]
    Executor -->|env then exec with exact filter| Test
    subgraph Child[One isolated test process]
        Test[C++ GoogleTest / Edge-LLM API] --> Stub[libedgellm_cuda_check.so]
        Stub -->|forward uninjected calls| CUDA[Real CUDA Runtime / Driver]
        Stub -->|return synthetic error| Test
    end
    Test -->|GTest XML| Validator[Artifact validator]
    Stub -->|Injection log and HTML summary| Validator
    Pytest --> Validator
    Validator --> Result[Pytest result / artifacts]
```

| Component | Responsibility | Implementation |
| --- | --- | --- |
| Build and registration | Create separate targets and register an optional CTest entry that delegates to pytest | [Root CMake](../../CMakeLists.txt), [test target](CMakeLists.txt) |
| C++ test executable | Prepare real resources, configure injection around an operation, assert Edge-LLM behavior, and verify recovery | `safetyCudaUnitTest`, using GoogleTest and `edgellmCore` |
| Injection control | Set or clear the active rule through environment variables; provide `ScopedCudaError` | [errorInjectionApi.h](edgellm_cuda_check/include/errorInjectionApi.h) |
| CUDA interposer | Intercept direct dynamic CUDA calls, return synthetic errors or forward to real CUDA, and record evidence | [Library implementation and contract](edgellm_cuda_check/README.md) |
| Pytest entry | Use existing environment and logger fixtures, select cases from YAML, and collect results | [test_common.py](../../tests/defs/test_common.py), [case list](../../tests/test_lists/cuda_stub.yml) |
| Shared execution | Launch commands locally or over the existing SSH transport; handle output and timeout | [pytest_helpers.py](../../tests/pytest_helpers.py) |
| CUDA evidence validation | Check XML, injection logs, and HTML counts without starting processes | [cuda_stub.py](../../tests/defs/utils/cuda_stub.py) |

The test executable links GoogleTest, `edgellmCore`, and CUDA libraries. The stub
is a build dependency, loaded at execution time through `LD_PRELOAD`; it is not
linked into the test executable. The stub itself does not link cudart or the
Driver library and resolves real functions through the dynamic loader.

The pytest entry passes `env LD_PRELOAD=... <binary>` to `run_command`, applying
preload at exec of the C++ binary. Compiler, CTest, pytest, and the remote shell
do not receive preload from this launch path.
Interception currently covers direct dynamic ELF calls; explicit `dlsym` or CUDA
proc-address lookups and static cudart calls must not be assumed intercepted.

## Execution lifecycle

1. The existing pytest YAML mechanism supplies one fully qualified GoogleTest
   name as `test_param` to each `test_cuda_stub_unit_tests` invocation. CTest is
   an optional entry to this same pytest suite, using `edgellm_cuda_gpu` as its
   resource lock.
2. The pytest entry creates a fresh report directory, clears inherited injection
   and sharding overrides for the child, and sets `LD_PRELOAD`, `CUD_ERR_MOCK=0`,
   and `CUD_ERR_DIR`. Shared `run_command` launches the binary with an exact
   filter and XML output path.
3. The C++ fixture clears injection, checks real CUDA readiness, and prepares
   resources before arming a rule. Required GPU readiness failures fail the test.
4. The test records its injection metadata and uses `ScopedCudaError` around the
   real Edge-LLM operation. It asserts the returned error or exception and any
   relevant state changes. Matching injected calls return without invoking the
   real CUDA function; other intercepted calls continue to use real CUDA.
5. The test clears injection before recovery and cleanup, then checks the
   applicable recovery behavior. Fixture teardown also clears the rule.
6. The pytest entry passes the process result, XML, log, and HTML to the CUDA
   validator, saves its result, and reports a normal pytest pass or failure.

Each command has a 60-second timeout through `run_command`; CTest allows 300
seconds for the current suite. Partial command output is retained on timeout.
Each C++ case runs in a fresh process. CTest reports one component-suite result,
while pytest reports each parameterized case separately. The same `cuda-stub`
label also runs `cudaStub.resultValidation`, a host-only validator regression
suite that does not need a GPU.

For remote execution, the same helper starts the binary on the target, and
`get_file_content` retrieves XML/HTML into the local report directory. Build
paths refer to the target workspace; `TEST_LOG_DIR` is local. Remote execution
inherits the existing SSH transport's timeout behavior; it is not a new remote
process-group cleanup mechanism.

## Injection and result contracts

Injection remains controlled by `CUD_ERR_FUNC`, `CUD_ERR_VAL`, and `CUD_ERR_NUM`,
using `setCudaError`, `clearCudaError`, or one active `ScopedCudaError`. Positive
N fails only the Nth matching call; `0` disables injection; `-1` fails every
matching call; `-2` injects once and checks subsequent non-diagnostic CUDA calls
with a host-side abort. Every helper rule setting resets the matching counter,
including an identical setting. Scope destruction clears the rule without
restoring an enclosing rule. Configuration updates require that no other host
thread is calling CUDA.

Each negative case writes the following GoogleTest properties using
`RecordProperty`:

| Property | Meaning |
| --- | --- |
| `cuda_stub_api` | Actual intercepted symbol expected in the injection log and HTML |
| `cuda_stub_error` | Injected error name, retained for traceability and checked by the C++ behavior assertions |
| `cuda_stub_n` | Configured target call number or injection mode, retained in the result |
| `cuda_stub_expected_hits` | Positive expected injection count for that API |
| `cuda_stub_expected_real_errors` | Optional JSON object of actual API to decimal error-code/count pairs; omitted means no real CUDA failures are expected |

The CUDA validator accepts exactly one executed case with one expected target
API and a positive injection count. It requires all of the following:

- The process exits successfully and XML identifies exactly the selected case,
  completed without a failure or skip.
- Injection counts in the process log match the expected API and count, with no
  additional API injections.
- The HTML summary exists, has no symbol-resolution errors, and its injection
  counts agree with the process log.
- Real CUDA failures match the case's exact API, error code, and count allowance
  (default: none). An additional failure fails the result even if GoogleTest
  passed and the expected synthetic injection occurred.
- The log contains no configuration, resolution, internal, report, or abort
  error from the interposer.

The C++ assertions establish behavior; matching evidence establishes injection.
An empty filter, missing stub, missing report, or exception unrelated to the
intended CUDA failure cannot substitute for both checks. The pytest entry preserves
synthetic error/mode metadata but does not independently validate the injected
error code or call ordinal; tests must assert the behavior relevant to their
selected fault. Real-error codes and counts are checked separately.

For a case that deliberately exercises a real Driver invalid-value return, an
explicit allowance could be recorded as:

```cpp
RecordProperty("cuda_stub_expected_real_errors", R"({"cuLaunchKernel":{"1":1}})");
```

The example requires exactly one observed `cuLaunchKernel` return of error code
`1`; it does not allow other errors or excuse a failed C++ assertion. Use actual
exported API names and numeric error codes from the selected CUDA headers.
Counts describe observed API returns: if a real Runtime failure is also returned
by a later real `cudaGetLastError`, both API returns must be declared. Synthetic
injections and shadow reads are not real-error entries.

Real `cudaErrorNotReady` / `CUDA_ERROR_NOT_READY` returns remain separate in the
`Not ready` column and the result's `not_ready` mapping; these normal pending
statuses do not fail the validator. They do not establish asynchronous completion.
The HTML `Real error codes` column contains a JSON code/count object per API; its
sum must equal `Real non-success statuses`. Missing or malformed error evidence
fails validation, so rebuild the interposer when updating the validator.
`result.json` includes `expected_real_errors` and `observed_real_errors` for
diagnosis.

Run the host-only regressions directly from the repository root with:

```bash
python3 unittests/cudaStub/test_result_validation.py
```

Expected aborts use the separate
[library probe runner](edgellm_cuda_check/probes/run_probes.py),
which checks the child signal and diagnostic marker. The component validator above
treats aborts as failures, including markers emitted by a death-test child.
Observation-only tests, multiple injection targets, and expected-abort component
tests need an appropriate result contract before being added to this pytest entry.
Synthetic failures and tool aborts do not deliberately create GPU faults.

## Build, run, and artifacts

From the repository root, reuse a build directory configured with the project's
CUDA and TensorRT paths. Select a Python interpreter with the project's pytest
dependencies installed (`pytest` and `PyYAML` are required by this entry):

```bash
cmake -S . -B build -DBUILD_UNIT_TESTS=ON -DEDGELLM_BUILD_CUDA_CHECK_TESTS=ON \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build build --target safetyCudaUnitTest -j8
ctest --test-dir build -L cuda-stub --output-on-failure --no-tests=error
```

`EDGELLM_BUILD_CUDA_CHECK_TESTS` defaults to OFF. Enabling it requires
`BUILD_UNIT_TESTS=ON` and Linux, selects shared CUDA runtime linkage, and builds
`build/lib/libedgellm_cuda_check.so` and
`build/bin/unitTests/safetyCudaUnitTest`. It adds no CUDA version requirement beyond the project's toolchain.
The CTest suite also carries the `safety-cuda-component` label and sets the
existing pytest environment variables. Its `ONNX_DIR` is an unused output
directory required by the shared environment fixture; no model is loaded.

The same tests can be selected directly through the existing pytest entry:

```bash
export LLM_SDK_DIR="$PWD"
export BUILD_DIR="$PWD/build"
export TEST_LOG_DIR="$BUILD_DIR/cuda-stub-reports"
export ONNX_DIR="$BUILD_DIR/cuda-stub-test-env/onnx"
python3 -m pytest tests/defs/test_common.py::test_cuda_stub_unit_tests \
  --priority=cuda_stub
```

Each execution writes to `TEST_LOG_DIR/<case>/run-*/` (under
`build/cuda-stub-reports/` when using CTest). Fresh directories prevent stale
reports from satisfying a new run's evidence checks. Existing pytest logging
also creates a per-parameter log in `TEST_LOG_DIR`.

| Artifact | Producer | Purpose |
| --- | --- | --- |
| `gtest.xml` | GoogleTest | Case identity, assertions, execution status, and injection properties |
| `run.log` | Pytest entry saving shared command output | GTest output, injection markers, and tool diagnostics |
| `libcuda_call_summary.html` | Interposer on normal exit | Per-API call, injection, real-error, and resolution statistics |
| `result.json` | Pytest entry and validator | Expected/observed counts, exit status, source paths, and validation errors |

Aborted or timed-out children may not produce XML or the normal-exit HTML
summary; those missing artifacts are part of the failed component result.
Run component tests through pytest or its CTest entry so these checks apply.

## Adding tests

Add C++ / GoogleTest sources under this directory and list them in the
[test target's CMake](CMakeLists.txt). Add each fully qualified case to
[cuda_stub.yml](../../tests/test_lists/cuda_stub.yml) as a parameter of
`test_common.py::test_cuda_stub_unit_tests`. The existing pytest hooks collect
these parameters; no additional runner or per-case CTest registration is needed.

Follow the fixture lifecycle above: prepare real resources, record the expected
API/error/mode/hits, scope injection to the operation, assert its failure
behavior, then clear injection and verify recovery or cleanup. Keep metadata
consistent with the actual exported symbol, including aliases. Supported entry
points and mappings are listed in the
[library manifest](edgellm_cuda_check/MANIFEST.md).

For examples, see `SecondCapabilityQueryFailure` in
[cudaInitializationTest.cpp](cudaInitializationTest.cpp) for selecting a later
call within one operation, and `DeviceTensorAllocationFailure` in the same file
for constructor failure followed by successful recovery. These illustrate how
to use the framework; the source files remain the case catalog.

Resource/phase validators, full caller attribution, and model-level safety
runtime fixtures remain extensions described in the design document. Their
coverage should be added through explicit tests and evidence contracts.
