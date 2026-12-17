# Speculative Decoding Method Comparison on Jetson AGX Thor

This page compares speculative decoding methods in TensorRT Edge-LLM 0.12.0
on Qwen3-8B and Qwen3.8-27B. All results were measured on a Jetson AGX Thor at
batch size 1 with NVFP4 quantization, across HumanEval, MT-Bench, and
SPEED-Bench.

Speculative decoding generates several tokens in each base-model pass: a draft
proposes candidate tokens, and the base model verifies them in parallel. For
the workflow of each method, see
[Speculative Decoding](../examples/speculative-decoding.md). For results on
other models and platforms, see [Performance Benchmarks](../performance/performance-benchmarks.md).

## Test Setup

| Item | Value |
|------|-------|
| SDK version | TensorRT Edge-LLM 0.12.0 |
| Device | Jetson AGX Thor |
| JetPack | 7.2 |
| CUDA | 13.2.2 |
| TensorRT | 10.16.2.10 |
| Power mode | MAXN |
| Batch size | 1 |

The speculative configurations use an NVFP4 base model with an FP8 KV cache
and an NVFP4 draft. The EAGLE-4 draft is the one exception: its decoder is
NVFP4 and its LM head stays in FP16. The vanilla NVFP4 baseline uses the same
base model. Qwen3-8B also has an FP16 vanilla row for reference.

| Dataset | Content | Requests |
|---------|---------|---------:|
| HumanEval | Code completion | 164 |
| MT-Bench | Conversation | 80 |
| SPEED-Bench | Mixed task categories | 880 |

### Metrics

| Column | Description |
|--------|-------------|
| **Decode (tok/s)** | Generated tokens per second during decoding, excluding base-model prefill |
| **Speedup** | Decode throughput divided by the vanilla NVFP4 decode throughput for the same model and dataset |
| **Acceptance Length** | Average tokens committed per decode round: the accepted draft tokens plus one bonus token from the base model |
| **Draft Time (ms/round)** | Average time to produce the draft proposal for one round |
| **Verify Time (ms/round)** | Average time for the base model to verify one round |
| **End-to-End (tok/s)** | Total generated tokens divided by the total wall-clock time of the run, including prefill |
| **Prefill Time (ms)** | Average time to process the input prompt |
| **Prefill (tok/s)** | Prompt tokens processed per second during prefill |
| **Peak GPU Mem (MB)** | Peak GPU memory allocated by the inference process |

Each table is sorted by decode throughput. For DFlash, DFlash2, DSpark, Domino,
and MTP, the `+ DDTree` row verifies a tree of draft candidates and the row
without the suffix verifies a single linear chain. JetSpec, EAGLE3, and EAGLE-4
have one row each and verify a tree that the method builds itself.

### Draft Checkpoints

| Model | Method | Draft checkpoint |
|-------|--------|------------------|
| Qwen3-8B | DFlash | [z-lab/Qwen3-8B-DFlash-b16](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16) |
| Qwen3-8B | Domino | [Huang2020/Qwen3-8B-Domino-b16](https://huggingface.co/Huang2020/Qwen3-8B-Domino-b16) |
| Qwen3-8B | DSpark | [deepseek-ai/dspark_qwen3_8b_block7](https://huggingface.co/deepseek-ai/dspark_qwen3_8b_block7) |
| Qwen3-8B | JetSpec | [JetSpec/jetspec-qwen3-8b](https://huggingface.co/JetSpec/jetspec-qwen3-8b) |
| Qwen3-8B | EAGLE3 | [Tengyunw/qwen3_8b_eagle3](https://huggingface.co/Tengyunw/qwen3_8b_eagle3) |
| Qwen3.8-27B | DFlash2 | [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) |
| Qwen3.8-27B | DSpark | [RadixArk/Qwen3.8-27B-DSpark](https://huggingface.co/RadixArk/Qwen3.8-27B-DSpark) |
| Qwen3.8-27B | EAGLE-4 | [EAGLE-Corp/Qwen3.8-27B-EAGLE4](https://huggingface.co/EAGLE-Corp/Qwen3.8-27B-EAGLE4) |
| Qwen3.8-27B | MTP | Embedded in the base checkpoint |

### Method Settings

Each method ran with one fixed configuration on all three datasets.

| Method | `--spec-draft-top-k` | `--spec-verify-tokens` | `--max-spec-verify-tokens` | `--max-spec-draft-tokens` | Other |
|--------|---------------------:|-----------------------:|---------------------------:|--------------------------:|-------|
| DFlash | 1 | 16 | 64 | 16 | - |
| DFlash + DDTree | 8 | 64 | 64 | 16 | - |
| JetSpec | 8 | 64 | 64 | 128 | - |
| DSpark | 1 | 8 | 32 | 7 | `--dspark-max-proposal-len 7` |
| DSpark + DDTree | 4 | 32 | 32 | 7 | `--dspark-max-proposal-len 7` |
| EAGLE3 | 10 | 60 | 60 | 60 | `--spec-draft-step 6` |
| Domino | 1 | 16 | 60 | 60 | `--spec-proposal-tokens 15` |
| Domino + DDTree | 4 | 60 | 60 | 60 | - |
| DFlash2 | 1 | 8 | 32 | 16 | - |
| DFlash2 + DDTree | 4 | 32 | 32 | 16 | - |
| MTP | 1 | 4 | 16 | 16 | `--spec-draft-step 3` |
| MTP + DDTree | 4 | 16 | 16 | 16 | `--spec-draft-step 6` |
| EAGLE-4 | 4 | 16 | 16 | 48 | `--spec-draft-step 12` |

The `--spec-*` and `--dspark-*` flags are `llm_inference` settings. The
`--max-spec-*` flags are the capacities that the base and draft engines were
built with. For the meaning of each flag, see
[Speculative Decoding](../examples/speculative-decoding.md).

## Qwen3-8B

### HumanEval

| Method | Decode (tok/s) | Speedup | Acceptance Length | Draft Time (ms/round) | Verify Time (ms/round) | End-to-End (tok/s) | Prefill Time (ms) | Prefill (tok/s) | Peak GPU Mem (MB) |
|--------|---------------:|--------:|------------------:|----------------------:|-----------------------:|-------------------:|------------------:|----------------:|------------------:|
| Domino + DDTree | 307.21 | 5.55x | 8.19 | 6.40 | 20.27 | 301.14 | 28.54 | 5,124.3 | 8,297 |
| DFlash + DDTree | 301.94 | 5.45x | 7.98 | 5.89 | 20.54 | 295.53 | 29.97 | 4,879.6 | 7,347 |
| JetSpec | 268.52 | 4.85x | 7.11 | 5.95 | 20.54 | 263.81 | 28.66 | 5,102.3 | 7,385 |
| Domino | 267.20 | 4.83x | 6.72 | 6.26 | 18.88 | 262.57 | 28.77 | 5,082.1 | 8,279 |
| DFlash | 244.38 | 4.41x | 5.95 | 5.47 | 18.89 | 240.29 | 30.02 | 4,870.5 | 7,299 |
| DSpark + DDTree | 230.82 | 4.17x | 6.26 | 7.83 | 19.27 | 227.27 | 28.75 | 5,086.0 | 7,637 |
| DSpark | 212.77 | 3.84x | 5.55 | 7.46 | 18.62 | 209.81 | 28.49 | 5,132.9 | 7,611 |
| EAGLE3 | 162.77 | 2.94x | 4.39 | 5.70 | 20.25 | 160.96 | 28.52 | 5,127.8 | 6,257 |
| Vanilla NVFP4 | 55.38 | 1.00x | - | - | - | 55.15 | 29.23 | 5,002.2 | 5,849 |
| Vanilla FP16 | 16.20 | 0.29x | - | - | - | 16.15 | 71.27 | 2,051.6 | 21,127 |

### MT-Bench

| Method | Decode (tok/s) | Speedup | Acceptance Length | Draft Time (ms/round) | Verify Time (ms/round) | End-to-End (tok/s) | Prefill Time (ms) | Prefill (tok/s) | Peak GPU Mem (MB) |
|--------|---------------:|--------:|------------------:|----------------------:|-----------------------:|-------------------:|------------------:|----------------:|------------------:|
| Domino + DDTree | 180.97 | 3.27x | 4.82 | 6.36 | 20.26 | 178.90 | 26.72 | 2,993.1 | 8,297 |
| DFlash + DDTree | 171.34 | 3.09x | 4.51 | 5.84 | 20.51 | 169.30 | 30.06 | 2,660.3 | 7,347 |
| JetSpec | 165.05 | 2.98x | 4.36 | 5.90 | 20.52 | 163.38 | 26.47 | 3,021.7 | 7,385 |
| DSpark + DDTree | 164.71 | 2.97x | 4.46 | 7.83 | 19.27 | 162.97 | 26.61 | 3,005.5 | 7,637 |
| EAGLE3 | 155.20 | 2.80x | 4.19 | 5.72 | 20.23 | 153.68 | 26.31 | 3,040.2 | 6,257 |
| Domino | 152.83 | 2.76x | 3.84 | 6.23 | 18.87 | 151.35 | 26.75 | 2,989.5 | 8,279 |
| DSpark | 144.42 | 2.61x | 3.76 | 7.45 | 18.61 | 143.12 | 26.40 | 3,029.0 | 7,611 |
| DFlash | 130.96 | 2.36x | 3.18 | 5.43 | 18.88 | 129.73 | 30.16 | 2,652.1 | 7,299 |
| Vanilla NVFP4 | 55.39 | 1.00x | - | - | - | 55.17 | 29.30 | 2,729.9 | 5,849 |
| Vanilla FP16 | 16.16 | 0.29x | - | - | - | 16.12 | 68.82 | 1,162.1 | 21,127 |

### SPEED-Bench

| Method | Decode (tok/s) | Speedup | Acceptance Length | Draft Time (ms/round) | Verify Time (ms/round) | End-to-End (tok/s) | Prefill Time (ms) | Prefill (tok/s) | Peak GPU Mem (MB) |
|--------|---------------:|--------:|------------------:|----------------------:|-----------------------:|-------------------:|------------------:|----------------:|------------------:|
| Domino + DDTree | 185.43 | 3.34x | 4.97 | 6.41 | 20.38 | 182.81 | 37.54 | 8,556.4 | 14,391 |
| DFlash + DDTree | 181.25 | 3.27x | 4.81 | 5.92 | 20.65 | 178.76 | 37.67 | 8,526.9 | 13,441 |
| JetSpec | 176.28 | 3.18x | 4.68 | 5.93 | 20.64 | 173.92 | 37.60 | 8,542.7 | 13,479 |
| DSpark + DDTree | 166.78 | 3.01x | 4.55 | 7.86 | 19.41 | 164.68 | 37.58 | 8,546.9 | 15,237 |
| Domino | 155.34 | 2.80x | 3.93 | 6.28 | 19.00 | 153.49 | 37.69 | 8,520.9 | 14,373 |
| DSpark | 144.69 | 2.61x | 3.79 | 7.48 | 18.73 | 143.08 | 37.80 | 8,497.5 | 15,211 |
| DFlash | 137.82 | 2.49x | 3.39 | 5.59 | 19.02 | 136.36 | 37.76 | 8,505.0 | 13,393 |
| EAGLE3 | 136.89 | 2.47x | 3.71 | 5.73 | 20.34 | 135.42 | 37.72 | 8,515.5 | 11,771 |
| Vanilla NVFP4 | 55.46 | 1.00x | - | - | - | 55.19 | 37.45 | 8,577.5 | 9,881 |
| Vanilla FP16 | 16.14 | 0.29x | - | - | - | 16.07 | 118.14 | 2,718.6 | 33,081 |

Speculative decoding delivers 2.94x to 5.55x the decode throughput of vanilla
NVFP4 on HumanEval, 2.36x to 3.27x on MT-Bench, and 2.47x to 3.34x on
SPEED-Bench. Domino + DDTree is the fastest configuration on all three datasets,
and DFlash + DDTree is second on all three.

Throughput is lower on MT-Bench and SPEED-Bench because the acceptance length is
shorter, while the draft and verification times per round stay almost the same.
Domino + DDTree has an acceptance length of 8.19 on HumanEval, compared with
4.82 on MT-Bench and 4.97 on SPEED-Bench.

## Qwen3.8-27B

### HumanEval

| Method | Decode (tok/s) | Speedup | Acceptance Length | Draft Time (ms/round) | Verify Time (ms/round) | End-to-End (tok/s) | Prefill Time (ms) | Prefill (tok/s) | Peak GPU Mem (MB) |
|--------|---------------:|--------:|------------------:|----------------------:|-----------------------:|-------------------:|------------------:|----------------:|------------------:|
| EAGLE-4 | 99.05 | 6.04x | 9.13 | 23.81 | 66.17 | 95.51 | 92.72 | 1,639.4 | 20,189 |
| DFlash2 + DDTree | 92.85 | 5.66x | 7.40 | 9.80 | 69.93 | 89.86 | 91.81 | 1,655.6 | 19,765 |
| DFlash2 | 89.69 | 5.47x | 6.68 | 9.73 | 64.71 | 86.85 | 92.05 | 1,651.3 | 19,589 |
| DSpark + DDTree | 77.38 | 4.72x | 6.35 | 11.90 | 70.15 | 75.22 | 94.31 | 1,611.8 | 19,749 |
| DSpark | 74.52 | 4.55x | 5.69 | 11.43 | 64.87 | 72.54 | 93.88 | 1,619.2 | 19,703 |
| MTP + DDTree | 67.89 | 4.14x | 6.05 | 19.82 | 65.43 | 66.27 | 92.26 | 1,647.5 | 18,041 |
| MTP | 49.61 | 3.03x | 3.74 | 7.75 | 63.67 | 48.72 | 92.81 | 1,637.8 | 18,061 |
| Vanilla NVFP4 | 16.39 | 1.00x | - | - | - | 16.29 | 90.64 | 1,677.0 | 16,917 |

### MT-Bench

| Method | Decode (tok/s) | Speedup | Acceptance Length | Draft Time (ms/round) | Verify Time (ms/round) | End-to-End (tok/s) | Prefill Time (ms) | Prefill (tok/s) | Peak GPU Mem (MB) |
|--------|---------------:|--------:|------------------:|----------------------:|-----------------------:|-------------------:|------------------:|----------------:|------------------:|
| DFlash2 + DDTree | 62.95 | 3.85x | 5.01 | 9.75 | 69.77 | 62.35 | 85.11 | 947.6 | 19,765 |
| DFlash2 | 52.07 | 3.19x | 3.86 | 9.68 | 64.52 | 51.67 | 84.63 | 953.0 | 19,589 |
| EAGLE-4 | 47.58 | 2.91x | 4.37 | 23.93 | 65.69 | 47.24 | 85.15 | 947.2 | 20,187 |
| MTP + DDTree | 45.52 | 2.79x | 4.05 | 19.81 | 65.32 | 45.17 | 86.05 | 937.3 | 18,041 |
| MTP | 38.51 | 2.36x | 2.90 | 7.75 | 63.67 | 38.27 | 85.97 | 938.1 | 18,061 |
| DSpark + DDTree | 38.16 | 2.34x | 3.12 | 11.87 | 69.99 | 37.94 | 87.45 | 922.2 | 19,749 |
| DSpark | 33.82 | 2.07x | 2.58 | 11.42 | 64.76 | 33.64 | 87.73 | 919.3 | 19,703 |
| Vanilla NVFP4 | 16.34 | 1.00x | - | - | - | 16.30 | 84.10 | 959.0 | 16,917 |

### SPEED-Bench

| Method | Decode (tok/s) | Speedup | Acceptance Length | Draft Time (ms/round) | Verify Time (ms/round) | End-to-End (tok/s) | Prefill Time (ms) | Prefill (tok/s) | Peak GPU Mem (MB) |
|--------|---------------:|--------:|------------------:|----------------------:|-----------------------:|-------------------:|------------------:|----------------:|------------------:|
| DFlash2 + DDTree | 62.69 | 3.86x | 5.00 | 9.84 | 69.93 | 61.76 | 126.08 | 2,555.2 | 25,645 |
| DFlash2 | 51.82 | 3.19x | 3.86 | 9.75 | 64.65 | 51.18 | 126.16 | 2,553.5 | 25,469 |
| EAGLE-4 | 46.91 | 2.89x | 4.29 | 24.07 | 65.27 | 46.38 | 126.32 | 2,550.2 | 25,611 |
| MTP + DDTree | 46.45 | 2.86x | 4.14 | 19.84 | 65.41 | 45.92 | 126.73 | 2,542.1 | 22,067 |
| MTP | 39.05 | 2.41x | 2.94 | 7.74 | 63.70 | 38.69 | 126.17 | 2,553.4 | 22,087 |
| DSpark + DDTree | 38.60 | 2.38x | 3.16 | 11.85 | 69.90 | 38.24 | 127.14 | 2,534.0 | 27,511 |
| DSpark | 34.11 | 2.10x | 2.60 | 11.38 | 64.76 | 33.83 | 127.09 | 2,534.9 | 27,465 |
| Vanilla NVFP4 | 16.22 | 1.00x | - | - | - | 16.20 | 124.91 | 2,579.2 | 20,385 |

EAGLE-4 is the fastest method on HumanEval, and DFlash2 + DDTree is the fastest
on MT-Bench and SPEED-Bench. EAGLE-4 drafts autoregressively, so its draft time
is about 24 ms per round, compared with about 10 ms for DFlash2 + DDTree. On
HumanEval, its acceptance length of 9.13 is long enough to make up for that
cost. On MT-Bench and SPEED-Bench, its acceptance length falls to 4.37 and
4.29, below the 5.01 and 5.00 of DFlash2 + DDTree, so it is slower on both.

## Effect of DDTree

DDTree builds a tree from the draft candidates, verifies its nodes in a single
base-model pass, and keeps the longest accepted continuation. Verifying several
candidate paths at once raises the acceptance length at the cost of a longer
verification pass.

![Animation showing DDTree candidate generation, tree construction, parallel verification, and token acceptance. The base model accepts "robot" and "moves" along a tree path, then supplies "quickly" as the next token.](images/ddtree-decode-round.gif)

*One DDTree decode round. The animation labels the base model as the target
model. The candidates and log probabilities are illustrative.*

The following table shows the decode throughput gain of each `+ DDTree`
configuration over the linear configuration of the same method.

| Model | Method | HumanEval | MT-Bench | SPEED-Bench |
|-------|--------|----------:|---------:|-----------:|
| Qwen3-8B | DFlash | +23.6% | +30.8% | +31.5% |
| Qwen3-8B | DSpark | +8.5% | +14.0% | +15.3% |
| Qwen3-8B | Domino | +15.0% | +18.4% | +19.4% |
| Qwen3.8-27B | DFlash2 | +3.5% | +20.9% | +21.0% |
| Qwen3.8-27B | DSpark | +3.8% | +12.8% | +13.2% |
| Qwen3.8-27B | MTP | +36.8% | +18.2% | +19.0% |

For DFlash, DFlash2, DSpark, and Domino, DDTree raises throughput by 3.5% to
31.5%. The longer acceptance length outweighs the extra draft and verification
time: the acceptance length rises by 11% to 42%, while the draft and
verification time per round rises by 4% to 9%.

The two MTP rows use different `--spec-draft-step` values: 3 for MTP and 6 for
MTP + DDTree. Each value gave the highest decode throughput for its
configuration during tuning. This page doesn't include the tuning runs. The
18.2% to 36.8% MTP gain therefore compares the fastest linear setting with the
fastest DDTree setting, and it combines a longer draft with tree verification.

## Key Takeaways

These takeaways apply to the tested models, datasets, and precisions.

- **Qwen3-8B: Domino + DDTree and DFlash + DDTree are the two fastest methods
  on all three datasets,** at 3.27x to 5.55x and 3.09x to 5.45x the vanilla
  NVFP4 throughput.
- **Qwen3.8-27B: DFlash2 + DDTree is the fastest method on MT-Bench and
  SPEED-Bench,** at 3.85x and 3.86x. EAGLE-4 leads on HumanEval at 6.04x, with
  DFlash2 + DDTree at 5.66x.
- **The gains from NVFP4 and speculative decoding multiply.** On Qwen3-8B with
  HumanEval, 3.42x from NVFP4 and 5.55x from Domino + DDTree give 18.97x over
  vanilla FP16.
- **Structured output such as code gives the longest acceptance lengths.** Every
  method has its longest acceptance length on HumanEval, a code-completion
  dataset. On MT-Bench and SPEED-Bench, whose output is more open-ended, the same
  method's acceptance length is 5% to 55% shorter, and throughput falls with it
  because the time per round barely changes.
- **DDTree raises throughput in every tested pair,** by 3.5% to 31.5% over the
  linear configuration for DFlash, DFlash2, DSpark, and Domino. MTP + DDTree
  gains 18.2% to 36.8% with each configuration at its fastest
  `--spec-draft-step`.

## See Also

- To prepare the dataset input files, see the
  [accuracy examples](source:examples/accuracy/README.md).
- To quantize, export, build, and run each method, see
  [Speculative Decoding](../examples/speculative-decoding.md).
- For the full list of compatible base and draft checkpoints, see
  [Speculative Draft Checkpoints](../getting_started/supported-models.md#speculative-draft-checkpoints).
