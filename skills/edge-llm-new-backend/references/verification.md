<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Verification ladder

Climb in order; a higher rung does not excuse a lower one. Record each
rung's command and decisive output line. First make sure the platform
matches its own reference on its own: the ladder tests the bridge, not the
platform's kernels.

`LLM_INFERENCE` is the built `llm_inference`, `DIR` your engine directory,
`HF` the checkpoint, `S` is `skills/edge-llm-new-backend/scripts`. Run the
scripts from the repository root with `PYTHONPATH=$PWD`.

Harmless log lines: `Cannot open plugin library libNvInfer_edgellm_plugin.so`
(the TensorRT plugin, not built with `llm_inference` alone), and one
`Failed to capture CUDA graph ...` warning while `captureGraph()` returns
false.

## V1 Startup

```bash
$LLM_INFERENCE --engine-dir $DIR --input-file tests/test_cases/llm_basic.json --output-file /tmp/v1.json
```

Pass: the run reaches generation.

## V2 One request matches the reference

```bash
python $S/compare_outputs.py /tmp/v1.json --against-hf $HF
```

Pass: the first 32 reference tokens agree, or the first difference is a
near-tie (`ok (near-tie at token k ...)`). An early non-tie difference means
a binding is misread (positions, real rows, where K/V go, which row gives
logits); check `llm-decoder-ports.md` before suspecting numerics.
`--num-logprobs 2` on `llm_inference` records per-token log-probabilities
to localize it. If a TensorRT engine directory of the same model exists,
also compare with `--against` it.

## V3 Batching and padding

```bash
$LLM_INFERENCE --engine-dir $DIR --input-file tests/test_cases/ragged_batch.json --output-file /tmp/v3_b4.json
$LLM_INFERENCE --engine-dir $DIR --input-file tests/test_cases/ragged_batch.json --output-file /tmp/v3_b1.json --batch-size 1
python $S/compare_outputs.py /tmp/v3_b4.json --against /tmp/v3_b1.json
python $S/compare_outputs.py /tmp/v3_b4.json --against-hf $HF --min-tokens 6
```

Needs `max_batch_size >= 4`. Pass: each request equals its batch-1 run and
the reference. Right alone but wrong in a batch usually means padding rows
were cached or attended to, or a per-sequence index came from the wrong row.

## V4 Context reuse

Write the engine directory with `--max-kv-pool-pages` at least twice the
minimum, so pages survive between requests.

```bash
$LLM_INFERENCE --engine-dir $DIR --input-file tests/test_cases/llm_context_reuse.json \
  --output-file /tmp/v4.json --enable-context-reuse
$LLM_INFERENCE --engine-dir $DIR --input-file tests/test_cases/llm_context_reuse.json \
  --output-file /tmp/v4_cold.json
python $S/compare_outputs.py /tmp/v4.json --same 0 2
python $S/compare_outputs.py /tmp/v4.json --against /tmp/v4_cold.json --logprob-tol 0.02
```

The third prompt reuses the second's cached prefix and runs the rest as a
`kContextChunk` step with `past_lengths > 0`. Pass: both comparisons pass;
FP16 noise is a few 1e-3, a wrong cache read is 0.1 or a different token.
Confirm a chunk step ran (count phases in `prepare()`, log at destruction);
the runtime also logs `reuse <n>/<m> tokens`.

## V5 Declined features fail at startup

For each setting the backend declines, make an engine directory that asks
for it and check that startup fails naming it. At minimum: a platform
artifact that disagrees with `config.json` (layer count, or limits above the
platform's). Some settings never reach the backend: the runtime itself
rejects, for example, a `spec_decode_type` on a plain `llm` engine directory.

## Optional

- **CUDA graphs.** After V1 to V4 pass eagerly, implement `captureGraph()`,
  repeat V2 to V4, check `graphLaunches()` is non-zero, and compare with the
  eager run (`--against`; `--logprob-tol` only if both runs used
  `--num-logprobs 2`). Keep a switch to run eagerly.
- **Compact execution.** Only in-flight batching issues mixed steps: run
  `tests/ifb/ifb_test.sh --mode mixed` on your engine directory and on a
  TensorRT one of the same model (`tests/ifb/README.md`; needs
  `-DBUILD_PYTHON_BINDINGS=ON` and the `nanobind` and `nanobind-backend`
  packages), and compare their outputs. If you cannot run it, do not declare
  compact steps.
- **Performance.** Record tokens per second next to TensorRT; do not gate.
