<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# World-Action Models

World-action models are video world models that generate robot actions: a diffusion transformer
denoises a robot action chunk, conditioned on VAE-encoded camera observations and an instruction.
Each workflow exports on the host, builds all required
TensorRT engines on the target, and invokes one end-to-end runtime executable.

| Model | Input | Output | Executable |
|---|---|---|---|
| [Cosmos3-Edge policy](cosmos3.md) | observation image or frame list, instruction | robot action chunk | `cosmos3_policy_inference` |

```{toctree}
:maxdepth: 1
:hidden:

cosmos3.md
```
