<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Feasibility questions

Answer each with the platform API (function, field, option) that satisfies
it. `llm-decoder-ports.md` specifies the runtime side.

| # | Can the platform... |
|---|---|
| F1 | take **input embeddings** (FP16, one row per token) instead of token ids? |
| F2 | run on a **caller's CUDA stream**, with no host synchronization inside the call? |
| F3 | use a **KV cache it did not allocate**: pages of 128 tokens per layer, addressed through a per-sequence page table, in the runtime's element order? |
| F4 | **write** the new tokens' K/V into that cache itself, at a position the caller gives? |
| F5 | take a **batch of sequences of different lengths**, each with its own cached length? |
| F6 | **skip padding rows** inside a sequence (neither cached nor attended to)? |
| F7 | produce **FP32 logits for selected rows** only? |
| F8 | meet the deployment's **limits**: sequences per call, rows per call, tokens per sequence? |
| F9 | **load the model from its own artifact** in the engine directory? |
| F10 | Optional: be **captured into a CUDA graph** and replayed on the same buffers? Without it every step runs eagerly, which is correct. |

A "no" on F1 to F9 blocks the decoder path. Report it with the platform
documentation that shows it; do not work around it by copying data per step.
