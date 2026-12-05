---
name: edge-llm-accuracy-debugging
license: Apache-2.0
metadata:
  author: TensorRT Edge-LLM Team <noreply@nvidia.com>
description: Debug a TensorRT Edge-LLM accuracy mismatch against the model provider's PyTorch reference, such as garbage output, cosine collapse, or an NVFP4 or other quantized mismatch. Runs few-layer validation first, triages a failure without lowering the gate, then localizes the first incorrect operation with debug-tensor capture.
---

<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Edge-LLM accuracy debugging

Work in this order and do not jump to tensor capture. Never weaken a gate to make
a mismatch pass.

## 1. Run few-layer validation first

It runs the first N decoder layers through the PyTorch reference and the
Edge-LLM engine and compares logits, KV cache, and recurrent or conv state. It
needs a source checkout with the C++ build and a Python environment that has
torch, transformers, and the TensorRT wheel.

1. Ask the user which checkpoint variant to validate. Never infer it from the
   model name. If Hugging Face has no matching implementation, stop and ask;
   there is no proxy reference.
2. Run the driver directly, not through pytest. A deliberately loose `--cos`
   measures the mismatch rather than gating it:

   ```bash
   bash scripts/few-layer-validation.sh --model <checkpoint> --num-layers 4 \
     --build-dir "$PWD/build" --python "$PWD/venv/bin/python" --cos 0.80 --verbose
   ```

   Add `--direct-builder` and any modality or draft flags the architecture
   needs; `scripts/few-layer-validation.sh` documents every option.
3. Confirm the PyTorch reference loaded real weights (no missing or unexpected
   keys, not randomly initialized) before reading any cosine value. Hugging Face
   does not fail on keys it does not recognize.

## 2. Triage a failure before touching a threshold

In order:

1. Read the per-tensor `--verbose` output. Decide whether only the logits
   disagree (a discrete, routing-style difference) or the KV or recurrent-state
   tensors disagree too.
2. Re-run unchanged and take more than one sample before writing down a number.
3. Re-run with `--no-quantize-activations` to isolate activation quantization.
4. Do not lower the cosine gate to turn CI green. A gate comes from measurement,
   and a lowered one must still describe what the case protects.

## 3. Capture intermediate tensors only if the cause is still unknown

If the mismatch remains after the reference and threshold are validated and the
first incorrect operation is still unknown, use TensorRT debug-tensor
instrumentation (`IDebugListener`) to capture intermediate values from that
layer. The [full-intermediate guide](references/full-intermediate-tensors.md)
and `assets/debugTensorDumper.{h,cpp}` describe the diagnostic path; the
standalone [comparator](scripts/compare_hf_trt_tensors.py) can compare a
compatible dump with model-provider PyTorch captures. Match checkpoint bytes,
inputs, preprocessing, dtype, and prefill/decode step before comparing values.
An exported ONNX graph is not the golden reference.

The [source-injection guide](references/source-injection.md) provides a way to
instrument the builder and runtime with `IDebugListener`. Check the bundled
patch against the current code before applying it in an isolated worktree;
the technique is active, but the patch is revision-specific. Do not reset
unrelated changes. After fixing the first incorrect operation, rerun the
few-layer test and the original end-to-end workload.

In a source checkout, `docs/source/developer_guide/testing/few-layer-validation.md`
explains the two gates, and [`edge-llm-few-layer-test`](../edge-llm-few-layer-test/SKILL.md)
covers adding or gating a case.
