---
name: edge-llm-new-backend
license: Apache-2.0
metadata:
  author: TensorRT Edge-LLM Team <noreply@nvidia.com>
  tags: [edge-llm, backend, runtime, engine-executor]
description: Bridge an existing inference platform (a library other than TensorRT that runs a model's forward pass on CUDA) into EdgeLLM as a backend, without changing the runtime. Apply when asked to add, port, wire up or evaluate a new backend, or to run an EdgeLLM deployment on something other than TensorRT.
---

<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Bridging a new backend

A **backend** computes one forward pass. The **runtime** keeps everything
else: tokenizer, embedding lookup, sampling, batching, KV cache memory and
page assignment, context reuse. A backend is an **adapter**, a class derived
from `rt::EngineExecutor` that runs the platform on the runtime's buffers.

```text
llm_inference ─► LLMInferenceRuntime ─► EngineExecutor ─┬─► TrtEngineExecutor ─► TensorRT
                 (unchanged)                            └─► your adapter       ─► the platform
                                                            cpp/backends/<name>/
```

An engine directory's `backend.json`, `{"backend": "<name>"}`, selects the
backend by name. Without it the backend is TensorRT.

## Rules

1. **The runtime does not change.** Touch only `cpp/backends/<name>/**`, one
   entry in `cpp/backends/builtinBackends.cpp`, one option in
   `cpp/backends/CMakeLists.txt`, tests and docs. If the bridge needs more,
   stop and report what and why.
2. **The platform computes on the runtime's buffers**, including the KV
   cache the runtime owns. Copying the cache in and out per step is not a
   bridge; if the platform can only use its own cache, report that first.
3. **The adapter compiles without TensorRT headers.** The build enforces it.
4. **Done means the verification ladder passed**, not "it runs".
5. **Decline what the platform cannot do at startup**, by name, from the
   factory or `certify()`. Accepting a step and computing something else is
   the worst outcome.

## Workflow

Tick each step with its evidence.

1. **Feasibility.** Build the platform and run its own example. Answer
   every question in [feasibility.md](references/feasibility.md) with the
   platform API that satisfies it; a "no" is a blocker to report.
2. **Interface.** Read [executor.md](references/executor.md) (the class
   and its lifecycle) and [llm-decoder-ports.md](references/llm-decoder-ports.md)
   (every tensor a decoder receives, and the size limits).
3. **Template.** Copy `cpp/backends/template/` to `cpp/backends/<name>/`,
   rename, add the option and table entry
   ([build-and-register.md](references/build-and-register.md)), and build
   once with the option ON before changing any logic.
4. **Adapter.** Factory and loading, then `certify()`, then `prepare()` and
   `execute()`. `prepare()` only translates tensors; `execute()` only
   launches on its stream.
5. **Engine directory.** Write the runtime's files next to your platform's
   artifact ([deployment-dir.md](references/deployment-dir.md)). This
   replaces export and engine build; the ladder is the inference.
6. **Verification ladder** V1 to V5 in
   [verification.md](references/verification.md), in order.
7. **Report** every rung's command and result, what the backend declines,
   and every place the interface or this skill was unclear or wrong. Check
   that `git status` shows only the files rule 1 allows.
