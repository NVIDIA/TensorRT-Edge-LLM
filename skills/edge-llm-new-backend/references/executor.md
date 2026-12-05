<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# The EngineExecutor interface

A backend is one class derived from `rt::EngineExecutor`
(`cpp/runtime/exec/engineExecutor.h`, TensorRT-free) and one factory.
`TrtEngineExecutor` (`cpp/runtime/exec/trtEngineExecutor.cpp`) implements
the same class. Use the binding-name constants in `cpp/common/bindingNames.h`,
not string literals.

## Lifecycle

```text
factory(engineDir, registry, options)     once per model: load it
certify(config, label)                    once: throw to decline a setting
getRequiredContextMemorySize()            once
setContextMemory(sharedMem)               once
captureGraph(stream)                      at startup, after a prepare() (optional; return false)
prepare(profileIndex, dims, map, stream)  every step: bind the step's tensors
execute(stream)                           every step: launch
```

All calls come from one thread; every `prepare()` is followed by the
`execute()` or `captureGraph()` that uses it.

## Factory

```cpp
std::unique_ptr<rt::EngineExecutor> create(
    std::filesystem::path const& engineDir, rt::TensorRegistry registry, BackendOptions options);
```

- `engineDir` holds `config.json`, `backend.json` and your artifact. Load
  everything that does not depend on a step.
- `registry` lists every tensor the runtime binds: name, direction, dtype,
  and how its shape follows the step. Keep it.
- `options` carries TensorRT's inputs; ignore it. `options.enginePath`'s
  file name tells a base model (`spec_base.engine`) from a draft
  (`spec_draft.engine`).
- Initialize on a stream you create (`cudaStreamNonBlocking`), synchronize
  and destroy it. Never use the default stream.
- On failure throw `std::runtime_error("<name>: ...")` naming the file or
  setting.

## Startup checks

Answer `getNumIOTensors()`, `getIOTensorName()`, `hasIOTensor()`,
`isInputTensor()` and `getBindingDataType()` from the registry, as the
template does.

`certify(config, label)` receives the parsed `config.json`. Call the base
(it checks the bindings `config.json` implies), check that your artifact
agrees with `config` (layers, heads, limits), and throw naming every setting
you do not run. Go through the feature fields of `LLMEngineConfig`
(`cpp/runtime/config/llmEngineConfig.h`): LoRA, speculative decoding,
another `kv_cache_dtype`, sliding window, RoPE variants, reduced vocabulary,
and limits above the platform's are common.

Compact (mixed prefill/decode) steps run only when
`compactStepBlocker(config)` returns an empty string. The default returns a
reason, which declines them: under `ifbSchedulingMode` auto the runtime then
serves single-cohort steps, under mixed it fails with that reason.

## Memory

`getRequiredContextMemorySize()` returns the scratch bytes a step needs, or
0. `setContextMemory(sharedMem)` then gives at least that many bytes,
256-byte aligned, valid for the executor's life and shared with other
models on the stream: contents do not survive between steps. Return false
to reject it.

## prepare and execute

`prepare(profileIndex, dims, map, stream)`:

- Call `rt::validateStepDims(registry, profileIndex, dims)` first.
- The step is `static_cast<rt::ExecutionPhase>(dims.executionPhaseLen)`:
  `kContextPrefill`, `kContextChunk`, `kAutoregressiveDecode`, and
  `kMixedPrefillDecode` only if you declared compact steps. Return false
  for any other.
- `profileIndex` is 0 for context and 1 for generation steps; a backend
  without profiles ignores it.
- `map.get(name)->rawPointer()` is a tensor's device memory, and
  `registry.resolveShape(spec.shape, dims)` its shape **this step**. The
  tensor's `getShape()` is its maximum allocation; do not use it.
- Build the platform call and keep it. Launch nothing and read no device
  data on the host.

`execute(stream)` launches the prepared call on `stream`. Both return false
on failure and never throw.

## CUDA graphs (optional)

Pass the ladder eagerly first; `captureGraph()` returning false is correct.
To add graphs: in `captureGraph(stream)`, run the prepared step once,
capture `execute()` with `cudaStreamBeginCapture`/`EndCapture`, and keep
the graph keyed by the phase and every bound tensor's address and shape.
`execute()` replays the graph whose key matches the current preparation and
launches eagerly otherwise. Count replays in `graphLaunches()`.
`TrtEngineExecutor` is a complete example.
