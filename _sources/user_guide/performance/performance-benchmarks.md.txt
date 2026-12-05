---
html_theme.sidebar_secondary.remove: true
---

# Performance Benchmarks

> **Platforms:** NVIDIA Jetson AGX Thor Developer Kit, Jetson AGX Orin 64GB, Jetson Orin NX 16GB, Jetson Orin Nano 8GB, and NVIDIA DGX Spark (GB10; 128GB and 64GB from v0.11.1). Older release sections may include a narrower platform set.

## Explore the results

Every published result, from v0.4.0 to v0.12.0, in one place. Query by **model**, **precision**, **dataset** and **batch size**; narrow further by release, hardware, decoding mode, benchmark type or kind. With no query, every result is shown.

- **Table:** sortable, with the metric columns that apply to your query. Select a row to see all of its fields.
- **Compare configurations:** ranks the matching configurations on one metric, colored by hardware.
- **Across releases:** follows one configuration through the releases it was measured in.
- **Visual encoder:** ViT latency and throughput for VLMs, in separate tables: a fixed image size per model with its image-token count, and the COCO runs with average image tokens (see below).

The address bar keeps your query, so you can share a view by copying the link.

```{raw} html
<link rel="stylesheet" href="../../_static/perf/perf-explorer.css">
<div id="perf-explorer"><noscript><p>The interactive performance explorer needs JavaScript. The underlying data is in <code>docs/perf/data</code> in the repository, one JSON file per release.</p></noscript></div>
<script src="../../_static/perf/perf-data.js"></script>
<script src="../../_static/perf/perf-explorer.js"></script>
```

### Benchmark types

| Type | What it measures |
|------|------------------|
| **Runtime (llm_inference)** | End-to-end runs of `llm_inference` on benchmark request files (MTBench for LLMs, COCO for VLMs): prefill time and throughput, decode throughput, speculative acceptance rate, peak GPU memory, and ViT time for VLMs |
| **Component (llm_bench)** | Synthetic fixed-length `llm_bench` runs: prefill at a fixed sequence length and decode at a fixed past KV length. Dataset independent |
| **Visual encoder (llm_bench)** | `llm_bench` visual mode: the vision encoder alone on one fixed image per model, so the number of image tokens is fixed. Reports latency and tokens per second. Shown in its own tab |
| **Serving (AIPerf)** | Streaming OpenAI-compatible serving driven with AIPerf at client concurrency 1 and engine batch size 1: SPEED-Bench throughput_1k and throughput_2k in v0.11.1, HumanEval, MT-Bench and SPEED-Bench in v0.12.0. Reports TTFT for the listed input tokens, and throughput |
| **Speculative decoding sweep** | HumanEval, MT-Bench and SPEED-Bench at batch size 1 with greedy decoding and at most 1024 generated tokens, across the supported speculative methods |

### Datasets

The **Dataset** filter uses the name of the dataset the benchmark ran on.

| Dataset | Used by | Content |
|---------|---------|---------|
| MTBench (mtbench_eagle3.json) | Runtime (LLM) | 160 MT-Bench prompts, each sent with a system prompt. Used by v0.4.0 to v0.11.1 |
| MTBench (mtbench_dataset.json) | Runtime (LLM) | 50 MT-Bench prompts without a system prompt. Used by v0.9.0 to v0.11.1 |
| COCO (dataset.json, 101 images) | Runtime (VLM) | 101 COCO image requests (image plus text prompt). Used by v0.4.0 to v0.11.1 |
| COCO (dataset.json, 50 images) | Runtime (VLM) | 50 COCO image requests. Used by v0.9.0 to v0.11.1 |
| MTBench (first turn) | Speculative decoding sweep | First turn of each MT-Bench conversation |
| MTBench (all turns) | Serving, v0.12.0 | All turns of the 80 MT-Bench conversations |
| HumanEval | Speculative decoding sweep, serving | HumanEval code-completion prompts |
| SPEED-Bench throughput_1k, throughput_2k | Serving (AIPerf) | SPEED-Bench throughput workloads with about 1k and 2k input tokens |
| SPEED-Bench (880 prompts) | v0.12.0 | The 880-prompt SPEED-Bench set |
| llm_bench (synthetic) | Component (llm_bench) | Fixed-length synthetic prompts with no dataset content. Prefill runs at an input length of 2048 tokens and decode starts from a 2048-token KV cache (see **Prefill tokens** and **Past KV** in the table). Exceptions: Alpamayo-R1-10B in v0.11.1 uses 3072 tokens for both, and v0.8.0 did not record the decode KV length |
| llm_bench (synthetic image) | Visual encoder (llm_bench) | One fixed synthetic image per model; see the table below |

The datasets are the request files the benchmark logs name. Prepare them with `examples/accuracy/scripts/prepare_dataset.py` (see [Prepare Datasets](#1-prepare-datasets)). The two prompt sets of a dataset can both appear in one release, for the same model, precision and batch size. They are separate rows: the **Prefill tokens** column shows each run's average prompt length (for example 375 tokens for `mtbench_eagle3.json` and 66 for `mtbench_dataset.json` at batch size 1), and prefill time scales with it. Compare rows with the same dataset.

Fixed image sizes of the **Visual encoder** tab:

| Model family | Image size | Image tokens per image |
|--------------|------------|------------------------|
| Qwen3-VL, Qwen3.5, Qwen3.6 | 1024x2048 | 2,048 |
| Qwen2.5-VL | 896x1792 | 2,048 |
| Gemma 4 | 672x960 | 280 |
| Nemotron 3 Nano Omni | 1024x2048 | 768 |
| Alpamayo-R1 | 416x416, 16 camera images per run | 169 per image |

At batch size N the benchmark encodes N images (N times the images of a sample), so image tokens and ViT time scale with the batch size.

### Platforms

Each hardware platform is listed under its own name. **DGX Spark 128GB** and **DGX Spark 64GB** are different DGX Spark configurations and are never merged. The v0.9.0 and v0.10.0 results are listed as **DGX Spark (GB10)** because those releases did not record the memory size. v0.4.0 to v0.7.1 were measured on Jetson AGX Thor, v0.8.0 to v0.11.1 add the other Jetson platforms and DGX Spark, and v0.12.0 covers Jetson AGX Thor and DGX Spark 128GB.

## Definitions

| Term | Description |
|------|-------------|
| **Prefill time** | Average wall-clock time (ms) to process the input prompt |
| **TTFT** | Serving benchmarks only: mean time to first token measured by AIPerf. It includes request handling, so it is not pure prefill time |
| **Prefill throughput** | Prompt tokens processed per second during prefill (tok/s) |
| **Generation throughput** | Tokens generated per second during decoding (tok/s). Shown as **Decode** in the explorer |
| **E2E throughput** | All generated tokens divided by wall-clock time (tok/s) |
| **llm_bench throughput** | `llm_bench` rows report aggregate throughput over the whole batch: prefill is batch size x input tokens / prefill time, decode is batch size / decode step time. They are comparable with runtime rows at the same batch size |
| **Batch size** | Number of concurrent sequences (BS=1 = single-user latency, BS=8 = multi-user throughput) |
| **Acceptance length (AL)** | Speculative decoding: average tokens accepted per verify step, including the bonus token the target model adds (higher is better). Reported for every speculative method as **AL** |
| **Acceptance rate** | Speculative decoding, where the benchmark reports it: fraction of the proposed draft tokens that were accepted |
| **Drafting config** | Speculative decoding settings of the run: tree top-K (1 is a linear chain), draft steps, and tokens verified per step. Shown for v0.12.0; it is not a filter |
| **Prefill tokens** | The prompt length that **Prefill (ms)**, **Prefill (tok/s)** and **TTFT** refer to: the average over the dataset requests (marked avg) or the fixed sequence length of `llm_bench` (marked fixed) |
| **Run mode** | **Offline**: `llm_inference` or `llm_bench` run directly on the engine. **Server**: requests sent to the Edge-LLM OpenAI-compatible server and measured with AIPerf || **Speedup** | Speculative decoding generation throughput / vanilla generation throughput (same model, precision, batch size) |
| **ViT time** | Total visual encoder processing time per inference run (ms) |
| **ViT throughput** | Image tokens processed per second by the visual encoder (tok/s). In the Visual encoder tab: image tokens / ViT time at the fixed image size |
| **Image tokens** | Visual tokens the encoder produces for the benchmark images of one run |
| **GPU memory** | Peak GPU memory usage during inference (MB) |
| **MTP** | Multi-token prediction speculative decoding |
| **DFlash** | z-lab paired-draft speculative decoding with a dedicated external draft checkpoint |
| **JetSpec** | JetSpec paired-draft speculative decoding with causal proposal attention and branching tree verification |

### Precision Key

| Precision | Description | Platform Requirement |
|-----------|-------------|---------------------|
| FP16 | Half-precision float | All platforms |
| FP8 | 8-bit float | SM89+ (Ada Lovelace and newer) |
| INT4 AWQ | 4-bit integer (AWQ quantization) | All platforms |
| INT4 GPTQ | 4-bit integer (GPTQ quantization) | All platforms |
| NVFP4 | NVIDIA 4-bit float | SM100+ (Blackwell and newer) |

## Measurement Strategy

Every result follows the same four-stage flow. The quantization stage decides the precision label of the result.

1. **Quantize.** Start from the FP16/BF16 HuggingFace checkpoint, or from a supported pre-quantized checkpoint (skip this stage for those; GPTQ checkpoints are always loaded pre-quantized). Create the quantized checkpoint with `trtedge quantize` (see [Quantization](../features/quantization.md)):

   | Precision label | Quantization step |
   |-----------------|-------------------|
   | FP16 | None. The unmodified FP16/BF16 checkpoint |
   | FP8 | `trtedge quantize llm --model-dir <hf-model> --output-dir <ckpt> --quantization fp8 --lm-head-quantization fp8` |
   | INT4 AWQ | `trtedge quantize llm ... --quantization int4_awq --lm-head-quantization int4_awq` |
   | NVFP4 | `trtedge quantize llm ... --quantization nvfp4 --lm-head-quantization nvfp4` |
   | INT4 GPTQ | Pre-quantized GPTQ checkpoint loaded as is; Edge-LLM does not create GPTQ models |

   - Calibration uses the default `cnn_dailymail` text dataset (`--text-dataset` selects another). The quantizer is NVIDIA ModelOpt.
   - A draft model for speculative decoding is quantized separately with `trtedge quantize draft` (EAGLE3 and DFlash drafts) or comes from the same checkpoint (MTP). The precision label lists base, draft and visual precision in that order, for example `NVFP4 / NVFP4 / FP16`.
   - The visual encoder of VLMs stays FP16 unless the label says otherwise (`--visual-quantization fp8` calibrates it on the `mmmu` image set).
   - The filter **Precision** uses the base precision (the first entry of the label).
2. **Export.** `trtedge export` writes ONNX for the quantized checkpoint, using the export layout of the decoding mode (see [Speculative Decoding](../examples/speculative-decoding.md)).
3. **Build.** `llm_build` and `visual_build` create TensorRT engines on the target device with the limits in [Export and Build Specs](#2-export-and-build-specs): maximum input length 2048, KV capacity 2200 and the benchmark batch size.
4. **Measure.** The benchmark type decides the tool and workload (next section).

### How each benchmark type is measured

| Type | Tool and workload | Statistic |
|------|-------------------|-----------|
| Runtime | `llm_inference --warmup 10 --dump-profile` over the MTBench (LLM) or COCO (VLM) request file at the row's batch size | Averages over the dataset requests from the profile JSON: prefill time per run, prefill tokens per second, generation tokens per second (overall tokens per second for speculative modes), acceptance rate, peak GPU memory; ViT throughput for VLMs |
| Component | `llm_bench --warmup 3 --iterations 10`; prefill at input length 2048, decode at past KV length 2048 | Average over the 10 iterations |
| Serving | AIPerf against the Edge-LLM OpenAI-compatible server, client concurrency 1, engine batch size 1, SPEED-Bench throughput_1k and throughput_2k | AIPerf mean TTFT and output token throughput |
| Speculative decoding sweep | HumanEval and MT-Bench first turn, batch size 1, greedy decoding, up to 1024 generated tokens | Accepted tokens per verify step and generation throughput |

- Each configuration (model, precision, decoding mode, batch size, hardware) is built and measured in isolation on the target device.
- Warmup runs are discarded; the reported number is the profile average, not the best run.
- Jetson runs pin maximum clocks with `jetson_clocks` in the MAXN power mode.
- Vanilla and speculative rows of the same model, precision and batch size use the same checkpoint and the same prompts, so **Speedup** is a like-for-like ratio.
- Configurations that fail to build or run produce no row.
- Accuracy is not measured here. The numbers are performance only.

## Reproducing Benchmark Runs

Use the public TensorRT Edge-LLM user guides for model export, engine build, and
basic inference:

- [Quick Start Guide](../getting_started/quick-start-guide.md) for LLM and VLM
  export, component engine builds, `llm_inference`, and `llm_bench`.
- [Speculative Decoding](../examples/speculative-decoding.md) for EAGLE3, MTP,
  DFlash, and JetSpec export/build layouts.
- [Input Format Guide](../format/input-format.md) for the Edge-LLM JSON request
  format and chat-template behavior.

This section records the benchmark-specific dataset choices, build-time limits,
runtime flags, and `llm_bench` shapes used to reproduce the tables.

### 1. Prepare Datasets

Generate datasets with the scripts under `examples/accuracy/scripts`. MTBench
and MMLU are text-only LLM datasets. COCO and MMMU are VLM datasets.

```bash
python3 -m pip install -r examples/accuracy/requirements-datasets.txt

DATASET_DIR=/path/to/datasets
mkdir -p "${DATASET_DIR}"

# LLM generation benchmark dataset.
python3 examples/accuracy/scripts/prepare_dataset.py \
  --dataset MTBench \
  --output_dir "${DATASET_DIR}/mtbench" \
  --batch_size 1

# LLM multiple-choice accuracy-side dataset.
python3 examples/accuracy/scripts/prepare_dataset.py \
  --dataset MMLU \
  --output_dir "${DATASET_DIR}/mmlu" \
  --batch_size 1

# VLM generation benchmark dataset.
python3 examples/accuracy/scripts/prepare_dataset.py \
  --dataset COCO \
  --output_dir "${DATASET_DIR}/coco" \
  --batch_size 1

# VLM multiple-choice accuracy-side dataset.
python3 examples/accuracy/scripts/prepare_dataset.py \
  --dataset MMMU \
  --output_dir "${DATASET_DIR}/mmmu" \
  --batch_size 1
```

### 2. Export and Build Specs

Follow the linked export/build docs for the selected model family, precision,
and decoding mode. Use these benchmark-specific build parameters:

| Engine | `llm_build` / `visual_build` parameters |
|--------|-----------------------------------------|
| Vanilla LLM | `--max-batch-size <batch>` `--max-input-len 2048` `--max-kv-cache-capacity 2200` |
| Vanilla VLM LLM engine | `--max-batch-size <batch>` `--max-input-len 2048` `--max-kv-cache-capacity 2200` |
| VLM visual engine | `--min-image-tokens 8` `--max-image-tokens 16384` `--max-image-tokens-per-image 2048` |
| Orin NX / Orin Nano VLM visual engine | `--min-image-tokens 8` `--max-image-tokens 2048` `--max-image-tokens-per-image 2048` |
| EAGLE3 base engine | Vanilla LLM parameters plus `--spec-base --max-spec-verify-tokens 60` |
| EAGLE3 draft engine | Vanilla LLM parameters plus `--spec-draft --max-spec-draft-tokens 60` |
| MTP base engine | Vanilla LLM parameters plus `--spec-base --max-spec-verify-tokens 4` |
| MTP draft engine | Vanilla LLM parameters plus `--spec-draft --max-spec-draft-tokens 4` |
| DFlash base engine | Vanilla LLM parameters plus `--spec-base --max-spec-verify-tokens 16` |
| DFlash draft engine | Vanilla LLM parameters plus `--spec-draft --max-spec-draft-tokens 16` |
| JetSpec tree base engine | Vanilla LLM parameters plus `--spec-base --max-spec-verify-tokens 128` |
| JetSpec draft engine | Vanilla LLM parameters plus `--spec-draft --max-spec-draft-tokens 128` |

Use the batch size shown in the benchmark row. Thor and Jetson AGX Orin rows may
use batch `1` or `8`; Jetson Orin NX and Orin Nano rows are generally batch `1`.
For INT4 runs on Orin, follow the export docs but use externalized INT4 weights:
`--externalize-weights int4_ffn` for dense checkpoints and
`--externalize-weights int4_ffn int4_moe` for MoE checkpoints.

For speculative decoding, follow the exact export layouts in
[Speculative Decoding](../examples/speculative-decoding.md): EAGLE3 uses a base
and draft export, MTP uses the MTP base and `mtp_draft` export, and DFlash uses
the paired DFlash base and draft export. One DFlash base artifact supports both
linear (`--spec-draft-top-k 1`) and DDTree (`--spec-draft-top-k > 1`) verification,
within its built draft and verification token capacities. JetSpec uses the paired
JetSpec base and draft export with `--spec-draft-top-k > 1`.

### 3. Runtime Benchmark Specs

Use `llm_inference` with the generated datasets and `--dump-profile` to collect
runtime prefill, generation, visual, memory, and speculative-decoding metrics in
the profile JSON. Use these common runtime settings:

| Workload | `llm_inference` settings |
|----------|--------------------------|
| LLM runtime benchmark | `--input-file ${DATASET_DIR}/mtbench/mtbench_dataset.json` |
| VLM runtime benchmark | `--input-file ${DATASET_DIR}/coco/dataset.json --multimodal-engine-dir <visual_engine_dir>` |
| All runtime benchmarks | `--batch-size <batch>` `--warmup 10` `--dump-profile --profile-output-file <profile.json>` |
| EAGLE3 runtime | Common settings plus `--spec-decode --spec-draft-step 6 --spec-verify-tokens 60` |
| MTP runtime | Common settings plus `--spec-decode --spec-draft-top-k 1 --spec-draft-step 3 --spec-verify-tokens 4` |
| DFlash linear runtime | Common settings plus `--spec-decode --spec-draft-top-k 1 --spec-proposal-tokens 15 --spec-verify-tokens 16` |
| DFlash DDTree runtime | Follow the DFlash guide; use `--spec-draft-top-k > 1` with the same fixed-ABI base artifact |
| JetSpec tree runtime | Common settings plus `--spec-decode --spec-draft-top-k 7 --spec-proposal-tokens 15 --spec-verify-tokens 128` |

For Qwen3.5 DFlash inputs, set `"enable_thinking": true`; for Qwen3 DFlash and
Qwen3 JetSpec inputs, set `"enable_thinking": false`. These settings match the
paired HuggingFace generation behavior used for speculative decoding
validation.

For repeatable runtime benchmarks, `llm_bench` uses the same deployment options
and `handleRequest()` path as `llm_inference`. Supply the engine directory and
checkpoint paths required by that deployment, including `--draftCheckpointDir`
for an independent draft. Configure speculative decoding with the same
`--specDecode`, drafting, and verification options as inference.

```bash
llm_bench --engine-dir <engine-dir> --checkpoint-dir <checkpoint-dir> \
  --mode fixed_round --input-len 2048 --batch-size 1 \
  --warmup 3 --iterations 10 --output-dir <new-report-dir>
llm_bench --engine-dir <engine-dir> --checkpoint-dir <checkpoint-dir> \
  --mode generate --input-len 2048 --osl 128 --batch-size 1 \
  --warmup 3 --iterations 10 --output-dir <another-new-report-dir>
```

`fixed_round` repeats prefill and exactly one complete decode round; `generate`
repeats complete requests up to the output-token budget. Both ignore EOS by
default and disable cross-request reuse, including vision/audio encoder
embedding caches. Each repeated media request executes its encoder; the bench
sets `--encoderCacheBudgetBytes` to 0 and rejects explicit nonzero values.
`llm_inference` retains its normal encoder-cache default.
`--respectEos` enables natural EOS
termination, but a fixed-round request that finishes before its decode round
is rejected as an invalid sample. Use `--inputFile` for actual inference
request JSON, including media, instead of synthetic token IDs. Synthetic input
length is an exact token count, not a repeated-text approximation.

For a supported speculative deployment, `--forceAL N` sets the forced acceptance
length **including one target bonus token**. A complete decode round accepts a
legal prefix of `N - 1` draft tokens and then emits the target token from the
verification position after that prefix. The initial token from base prefill is
separate and does not count toward AL.

| Option | Accepted draft tokens per complete round | Target bonus | Total AL |
|--------|------------------------------------------|--------------|----------|
| Omitted | Determined by natural acceptance | Normal decoder behavior | Variable |
| `--forceAL 1` | 0 | 1 | 1 |
| `--forceAL 2` | 1 | 1 | 2 |
| `--forceAL 4` | 3 | 1 | 4 |

`N` must be a positive integer and must fit the deployment's acceptance capacity
and the actual proposal path. Zero, negative CLI values, and unavailable paths
are rejected. The C++ control is `forcedAcceptanceLength`; its default `-1`
disables forcing. To force K accepted draft tokens, set N to K + 1; for example,
three drafts plus the bonus require `--forceAL 4`.

`fixed_round` derives its output budget from the resolved deployment, including
any normalization of the verification window. It requires enough output and KV
capacity for prefill plus one complete round; diffusion uses its full canvas
without an additional prefill token.
In `generate`, the final output budget can truncate the accepted prefix before
the bonus: with `--forceAL 4` and two output slots remaining, the round emits two
draft tokens and no bonus. `--respectEos` can also stop output early. Reports
retain these actual counts; the configured AL is not a promise that every round
emits exactly N tokens after stopping rules.

Base and draft forwards and natural verification still execute. The
`forceAcceptanceKernels` helpers override the acceptance outputs before the normal
KV, hidden-state and recurrent-state commit, keeping token IDs, accepted indices
and lengths consistent. They run only when forcing is enabled and their cost is
included in the measured runtime stages and request time. They do not implement
a separate model execution path.

These are controlled workload measurements, not natural acceptance rates or
model speedup claims. Omit `--forceAL` to measure natural acceptance. The report's
`forced_acceptance_length` records the requested N (`-1` for natural acceptance);
in forced mode, per-round `accepted_drafts`, `bonus_tokens` and `output_tokens`
describe the actual emitted tokens. Draft-token counters exclude the bonus in
both modes; natural acceptance retains the estimated accounting described below.

The new output directory contains `report.json` (schema version 2) and CSV
views of requests and invocations. `source_revision` and `source_dirty_at_build`
identify the source tree when the benchmark executable was last built, including
incremental builds without a new CMake configure. Runtime timing storage is
preallocated for ordinary requests; longer-lived profiling can grow the pool
without an explicit stream or event synchronization. Any such allocation cost
is part of the instrumented execution. Raw samples distinguish request wall time,
production stage GPU time, and semantic base/draft forward GPU time recorded by
the runtime or decoder; do not add these nested times together. Each forward
covers the caller's `prepare` and `execute` calls; sampling and subsequent cache
bookkeeping remain in the enclosing stage. Forward samples
use `forward/base` or `forward/draft`, retain their parent stage and actual
shapes, and carry a round-local `forward_index`; stage samples use -1.
`query_tokens` counts physical forward rows, including padding. An empty
`past_lengths` means no fresh host-side lengths are available, as in GPU-prepared
speculative steps. Profiling does not add a device readback to obtain them. Both
sample kinds share the `invocation_gpu_ms` summary. The report does not expose
engine filenames as independent timing categories. An observed `graph_capture`
stage marks the request non-steady, preserving its wall time separately.
Low-level CUDA graph replay and fallback are inspected with `nsys`, not inferred
from these samples. `iterations` always means full-request repetitions after
warmup. Request throughput aggregates all batch entries;
component timings are milliseconds per invocation. Acceptance samples mark
`provenance_exact`: forced-K accepted, bonus and output counts are exact, while
natural counts retain the runtime's existing estimate (including its
final-budget/bonus convention). `proposed_drafts` counts the draft tokens
submitted for verification; for tree topologies built by DDTree (MTP, Gemma4
MTP, DFlash, DFlash2, JetSpec, Domino and DSpark trees), that is the round's
valid drafted nodes excluding the root, which can be fewer than the verify-tree
capacity. Forced tokens that a jump-forward round grafts into the tree are not
proposals. `proposed_drafts_exact` is false only in reports that record the
verify-tree capacity instead, as earlier builds did for DDTree rounds.
Input/output FNV-1a64 fingerprints are reproducibility diagnostics, not
cryptographic integrity guarantees. Input-file fingerprints do not cover the
contents of referenced media files.

Use `--noGpuTiming` for wall-time/NVTX measurements and `nsys` for kernel
analysis; acceptance samples are still recorded without CUDA-event timing. TensorRT layer profiling (`--profile`, `--extractLayerInfo`) and old
standalone component modes have been removed. `llm_inference --dumpProfile`
continues to provide the shared runtime profiling information. Historical
results in the explorer describe their original SDK's component benchmark and must not
be compared directly with the new request/stage timing boundaries.

## Collection Method

- Engines were built from exported ONNX artifacts using the build limits in [Export and Build Specs](#2-export-and-build-specs).
- Runtime throughput was collected with `llm_inference --warmup 10 --dump-profile --profile-output-file <profile.json>` using benchmark JSON inputs for each model family.
- Synthetic component timing was collected with `llm_bench --warmup 3 --iterations 10`; prefill uses `--input-len 2048` and decode uses `--past-kv-len 2048`.
- Jetson AGX Thor and DGX Spark runs include the supported NVFP4 and INT4 entries. Jetson AGX Orin, Orin NX, and Orin Nano run the externalized INT4 entries supported by each memory target.

## General Notes

- Benchmarks use default TensorRT Edge-LLM inference settings on the listed device. Production performance may vary with system-level tuning (power mode, memory configuration, thermal management).
