# Checkpoint-Direct TensorRT Builder

`tensorrt-edgellm-build` builds TensorRT engines directly from an Edge-LLM
checkpoint. It does not export, parse, or cache an ONNX graph. This is an
experimental alternative to the supported
`tensorrt-edgellm-export` plus component-builder workflow.

Use the
[ONNX-less engine build user guide](../../docs/source/user_guide/getting_started/direct-engine-builder.md)
for complete build and runtime commands. The
[developer design](../../docs/source/developer_guide/software-design/onnxless-builder.md)
traces model calls to TensorRT APIs and documents how to add an operation or
model family.

The input must be a Hugging Face-style checkpoint supported by the registry in
[`models/registry.py`](models/registry.py). Plain FP16/BF16 and supported
pre-quantized safetensors checkpoints use the same command. Contiguous tensors
in PyTorch ZIP `.bin` checkpoints are also supported.

## Install

For a supported target, use a [base wheel](../../docs/source/user_guide/getting_started/installation.md#minimal-installation-advanced).
It includes the builder and selects its bundled plugin automatically; skip
the source-build steps below. Run commands in the activated wheel environment
outside a source checkout.

### From source

Install the repository package and the TensorRT Python wheel that matches the
TensorRT libraries used to compile Edge-LLM:

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ".[builder]"
python -m pip install \
  /path/to/TensorRT/python/tensorrt-<version>-cp312-none-linux_x86_64.whl
```

Build Edge-LLM before invoking the frontend. The default plugin path is
`build/lib/libNvInfer_edgellm_plugin.so`.

The plugin must include the kernels required by the selected model. In
particular, Qwen3.5 hybrid models require Gated DeltaNet. Configure the needed
groups when those families are used:

```bash
cmake -S . -B build \
  -DTRT_PACKAGE_DIR=/path/to/TensorRT \
  -DENABLE_CUTE_DSL=ALL
cmake --build build -j16
```

## Build Every Component

The following commands work with either installation. A source install defaults
to `build/lib/libNvInfer_edgellm_plugin.so`; use `--plugin-path` only for a different
source-build location. A published wheel resolves its packaged plugin without
that option.

The default component selection is `all`. One command discovers the checkpoint
family and builds each component in runtime order:

```bash
tensorrt-edgellm-build \
  --model-dir /path/to/checkpoint \
  --engine-dir /path/to/engines \
  --max-input-len 2048 \
  --max-kv-cache-capacity 4096 \
  --max-batch-size 1
```

`--components` is only needed for an intentional partial rebuild:

```bash
tensorrt-edgellm-build \
  --model-dir /path/to/checkpoint \
  --engine-dir /path/to/engines \
  --components visual,audio
```

The available components are `llm`, `dllm`, `visual`, `audio`, `talker`,
`code-predictor`, `code2wav`, `speaker-encoder`,
`speech-tokenizer-encoder`, `action`, `und-prefill`, `gen`, `vae-encoder`,
`text-encoder`, `vae-decoder`, and `audio-decoder`. A model can expose any
subset:

| Model kind | Components built by `all` |
|---|---|
| Text LLM | LLM |
| VLM | LLM, visual |
| ASR | LLM, audio |
| Omni | LLM, visual, audio, and model-owned speech components |
| TTS | Talker, code-predictor, Code2Wav, and checkpoint-owned clone encoders |
| Alpamayo | LLM, visual, action |
| DiffusionGemma | Diffusion backbone, visual |
| Cosmos3 policy | Understanding prefill, generation policy, VAE encoder |
| MiniMax-H3 | Text encoder, generation, VAE decoder, audio decoder |

Each component is a separate TensorRT engine because components have different
shape profiles and runtime I/O contracts. The command still builds all of them
in one invocation and writes the layout consumed by the existing C++ runtime:

| Component | Engine path |
|---|---|
| LLM | `llm.engine` |
| Diffusion backbone | `dllm.engine` |
| Visual | `visual/visual.engine` |
| Audio | `audio/audio_encoder.engine` |
| Talker | `talker/llm.engine` |
| Code predictor | `code_predictor/llm.engine` |
| Code2Wav | `code2wav/code2wav.engine` |
| Speaker encoder | `clone_encoders/speaker_encoder.engine` |
| Speech tokenizer encoder | `clone_encoders/speech_tokenizer_encoder.engine` |
| Action | `action/action.engine` |
| Cosmos3 understanding prefill | `und_prefill/und_prefill.engine` |
| Cosmos3 generation policy | `gen/gen.engine` |
| Cosmos3 VAE encoder | `vae_encoder/vae_encoder.engine` |

Runtime configs, tokenizers, chat templates, embeddings, and other model-owned
artifacts are emitted beside those engines.

## The Stage Graph

A build also writes `multistage_config.json` into `--engine-dir`. The file
names the engines and how they connect, and `multistage_inference` runs it:

```bash
tensorrt-edgellm-build --model-dir $CKPT --engine-dir $ENG --components all \
  --max-input-len 1024 --max-kv-cache-capacity 4096
multistage_inference --config $ENG --prompt "Hello"
```

For a model with speech output, such as Qwen3-Omni or Qwen3-TTS, add
`--out-audio hello.wav` to save the speech.

Families with more than one stage, such as Qwen3-Omni and Qwen3-TTS, describe
their stages in a `multistage_topology` hook in their configuration module.
Any other build whose components are an `llm` and its encoders gets one
`llm.backbone` stage. `--max-batch-size` is written as each stage's
`max_batch`.

`--graph-only` writes the graph for engines already in `--engine-dir`, such as
those from `tensorrt-edgellm-export` and the C++ builders, and builds nothing.
Add `--streaming` to a build or to `--graph-only` for a graph that streams
speech. A graph with no backbone, such as a Qwen3-TTS graph, keeps one lane and
only shortens its first vocoder window. A graph whose stages hand each other
device tensors, such as a `minimax_h3` graph, keeps one lane, since only a
`chunk_stream` edge can cross lanes.

No graph is written for tensor parallelism, a `qwen3_omni_moe`
build without the `llm` component, or a build with a component that no stage
runs, such as an action expert; the builder logs the reason. A `--spec-type`
build gets a text-only graph of its backbone; the builder refuses `--spec-type`
for `qwen3_omni_moe`. A build with fewer components
than `--components all` writes a graph only into a directory without one.
Where a graph exists, such a build keeps the graph's stages and lowers any
`max_batch` or `max_seq` that exceeds what the engines in `--engine-dir` were
built for. To widen a stage, or to add or drop `--streaming`, run a full build
or `--graph-only`. See the
[multi-stage graph guide](../../docs/source/developer_guide/software-design/multi-stage-graph.md).

## Weight Placement

Supported checkpoint weights stay in the checkpoint by default and become
TensorRT engine inputs or plugin-owned resources. This includes supported
FP16/BF16 projections, the LM head, and embeddings.
`config.json` records the provider keys and conversion recipe for each external
weight. It also records dtype, shape, and byte count for every provider tensor
plus deterministic content samples from a bounded, model-spanning sentinel
set. The runtime validates that identity before registering checkpoint pages,
so a same-shape checkpoint with a different recorded identity is rejected
rather than silently producing unrelated output. `llm_inference` reads those
weights once at load time and performs layout conversion on the GPU:

```bash
llm_inference --engine-dir /path/to/engines --checkpoint-dir /path/to/checkpoint ...
```

The runtime loads the original checkpoint during initialization. All checkpoint
reads, casts, transposes, and quantized layout conversions finish there, then
the preparation stream is synchronized and every checkpoint mapping and
temporary source tensor is released. Only immutable, final-layout `Tensor`
buffers remain bound to TensorRT; inference performs no weight allocation or
conversion.

When FP16 externalization is requested, checkpoint source pages are
registered in bounded windows and discarded as each final parameter is
written, so the loader does not retain a second model-sized CPU copy beside
the final GPU arena.

When both are externalized and an FP16/BF16 checkpoint ties the output projection to the token embedding,
the runtime materializes that provider tensor once. The LM-head input and
embedding table use separate typed `Tensor` views over the same arena range.
Scaled embeddings and otherwise different conversion recipes remain separate.

PyTorch ZIP `.bin` checkpoints require a separate PyTorch installation. The
`[builder]` extra supports Safetensors checkpoints without PyTorch.

Engines with external weights require `--checkpoint-dir` at inference time. The
builder records original-checkpoint recipes; it does not publish a second,
transformed copy of externalized weights.

Some weights always stay inside the engine, because no checkpoint tensor
describes them:

| Weight | Why it stays |
|---|---|
| FP8 and MXFP8 | Their Q/DQ constants are folded into the graph by design |
| A reduced-vocabulary LM head | The head is rewritten at build time |
| Tensor-parallel model weights outside the fused NVFP4 plugin | Their TensorRT/Myelin layouts are selected at build time |
| The FP8 embedding table (`--fp8-embedding`) | Quantized at build time |
| Padded or fused MoE expert banks | No per-expert checkpoint layout to repack |
| A visual patch embedding | Folded into the graph as a small constant |
| Derived Code2Wav codebooks | Computed from checkpoint statistics at build time |

Visual, audio, action, and Code2Wav components use the same weight-placement
policy. Supported external weights are bound by their component runners; other
weights remain in their engines. One `--checkpoint-dir` serves all components
that need external weights from the same checkpoint.

`--externalize-weights` selects specific kinds instead of the default set (`int4_ffn`,
`int4_moe`, `nvfp4_moe`, `nvfp4_a16`, `nvfp4_tp`, `lm_head`, `fp16`,
`embedding`, `all`) and is repeatable. `nvfp4_tp` covers row-parallel packed weights and block
scales consumed by the fused NVFP4 GEMM/all-reduce plugin; the runtime slices
each rank's persistent plugin resource directly from the checkpoint. Requesting
a kind the build cannot support is an error.

## Speculative Decoding

One invocation builds both `spec_base.engine` and `spec_draft.engine`, plus any
non-LLM components declared by the target checkpoint.

EAGLE3 uses a paired draft checkpoint:

```bash
tensorrt-edgellm-build \
  --model-dir /path/to/target \
  --draft-model-dir /path/to/eagle3-draft \
  --spec-type eagle3 \
  --engine-dir /path/to/engines
```

Qwen3.5 native MTP reads the draft layers from the target checkpoint:

```bash
tensorrt-edgellm-build \
  --model-dir /path/to/qwen3.5-checkpoint \
  --spec-type mtp \
  --engine-dir /path/to/engines
```

Do not pass `--draft-model-dir` for native Qwen MTP. The draft engine prefers
the checkpoint's `mtp.lm_head` when present and otherwise uses its compatible
tied/base projection. The same target artifact supports chain and tree
verification. Select `--spec-draft-top-k 1` for a chain or a greater value for
supported greedy branching, within the built capacities.

At runtime, native Qwen MTP uses the same checkpoint for both engines:

```bash
llm_inference \
  --engine-dir=/path/to/engines \
  --checkpoint-dir=/path/to/qwen3.5-checkpoint \
  --input-file=/path/to/input.json \
  --output-file=/path/to/output.json \
  --spec-decode
```

DFlash uses its paired draft checkpoint and model-owned DFlash cache contract:

```bash
tensorrt-edgellm-build \
  --model-dir /path/to/target \
  --draft-model-dir /path/to/dflash-draft \
  --spec-type dflash \
  --engine-dir /path/to/engines
```

DFlash V2 checkpoints use the same user-visible DFlash mode. Their
checkpoint-owned selector contract supports chain verification only:

```bash
tensorrt-edgellm-build \
  --model-dir /path/to/qwen3.8-target \
  --draft-model-dir /path/to/qwen3.8-dflash2-draft \
  --spec-type dflash \
  --engine-dir /path/to/engines
```

The checkpoint architecture selects V2; its dynamic-convolution and
candidate-selector plugin contracts are built and validated together.

dSpark uses a paired Qwen3 target and draft checkpoint:

```bash
tensorrt-edgellm-build \
  --model-dir /path/to/qwen3-target \
  --draft-model-dir /path/to/dspark-draft \
  --spec-type dspark \
  --engine-dir /path/to/engines
```

Gemma4 MTP uses the matched assistant checkpoint:

```bash
tensorrt-edgellm-build \
  --model-dir /path/to/gemma4-target \
  --draft-model-dir /path/to/gemma4-assistant \
  --spec-type gemma4_mtp \
  --engine-dir /path/to/engines
```

The Gemma assistant owns its model layers and output projection. If a provider
assistant omits a compatible projection, only that projection is resolved from
the target checkpoint; the assistant model is never read as an integrated
target-side MTP layer.

The Gemma4 MTP base engine is a verification engine, so
`disable_spec_decode=true` is not a supported per-request fallback for this
bundle. Build the target checkpoint without `--spec-type` when target-only
inference or an accuracy baseline is required.

Pass both provider checkpoints when running a relocated engine bundle:

```bash
llm_inference \
  --engine-dir=/path/to/engines \
  --checkpoint-dir=/path/to/gemma4-target \
  --draft-checkpoint-dir=/path/to/gemma4-assistant \
  --input-file=/path/to/input.json \
  --output-file=/path/to/output.json \
  --spec-decode
```

The same `--draft-checkpoint-dir` contract applies to paired EAGLE3, DFlash, and
dSpark drafts. It is rejected for native Qwen MTP because those draft layers
belong to `--checkpoint-dir`.

## Loader And Modeling Contract

The builder intentionally owns its model definitions instead of importing the
ONNX exporter:

1. `core/config.py` reads checkpoint metadata and determines the exact model
   variant and component set.
2. `core/weights.py` and model-owned `weights.py` files resolve provider
   tensors and the target shapes needed to define the network. Externalized
   parameters are represented by shape and dtype metadata only and record a
   runtime conversion recipe.
3. `models/<family>/modeling_*.py` constructs a model-specific
   `NetworkModule` for each component.
4. `ops.functional` is the single PyTorch-like operation surface. TensorRT
   native layers and Edge-LLM extension layers are both called as `F.<op>`;
   model code does not select or expose the lowering kind.
5. `core/builder.py` creates one TensorRT `INetwork` and optimization profile
   per component, serializes the engine, and releases checkpoint storage.
6. Model-owned artifact writers emit the runtime contract consumed by the C++
   executables.

`Module` represents a nested layer and never owns network I/O.
`NetworkModule` represents exactly one TensorRT `INetwork` and is the only
module type allowed to declare component inputs and outputs. Model families
share common operations, but they do not reuse another family's model
definition.

Functional operations are grouped by semantic domain under
`ops/functional/`: core tensor operations, attention, distributed, MoE,
recurrent, and speculative. They all accept symbolic tensors and ordinary
Python attributes. TensorRT creator lookup and attribute encoding are private
lowering details in `ops/backend.py`.

For example, an FP16 `Linear` call reaches
`F.linear_from_weights -> Net.linear_from_weights -> Net.linear`, which emits
`add_constant`, `add_matrix_multiply`, and an optional `add_elementwise`.
RMSNorm is decomposed into native cast/reduce/elementwise/unary layers.
Attention and other Edge-LLM operations pass through the same functional API
and are lowered by `Net.operation` to `add_plugin_v3`. Model code never handles
these TensorRT details.

INT4 GEMM qweights/scales, INT4 MoE qweights/scales, NVFP4 MoE packed
weights/scales/alphas, and dense FP16 projections are static TensorRT network
inputs when their model family provides a checkpoint recipe. They remain
module parameters: model `forward()` signatures do not accept weight tensors.
Small generated constants, such as unit input scales, remain in the engine.

`Net.weight_input` records a checkpoint binding and writes no weight payload.
The TensorRT network sees only the final input shape, dtype, and operation, so
the builder does not load the externalized payload. A weight without a
reproducible transform recipe remains a constant rather than becoming an input
the runtime cannot fill.

## Skip-Softmax

The builder has no skip-softmax flags; it reads the calibration that
`kernelSrcs/fmha_cutedsl_blackwell/calibrate_skip_softmax.py` records in the
checkpoint's `config.json` and writes the deployed table into the engine's
`config.json` as `skip_softmax_prefill_scale_table` (rows `[seqlen_bin, S]`; the
runtime uploads it to the `skip_softmax_prefill_scale` input and the kernel derives
`lambda = S / L` per sequence):

| checkpoint `config.json` key | effect |
|------------------------------|--------|
| `skip_softmax_prefill_scale_table` | per-length table from `calibrate --bin-step N`, deployed as is |
| `skip_softmax_prefill_scale_tables` + `skip_softmax_prefill_target_sparsity` | one table per calibrated tier (keys `"50%"`, `"75%"`, …); the target tier's table is deployed |
| `skip_softmax_prefill_target_sparsity` + `skip_softmax_prefill_calibration {a, b}` | flat `S = a * exp(b * target)`, deployed as the one-row table `[[0, S]]` |
| `skip_softmax_decode_scale_table` (or `skip_softmax_decode_scale_tables` + `skip_softmax_decode_target_sparsity`) | decode-phase table, deployed on the `skip_softmax_decode_scale` input |

Spellings without a phase (`skip_softmax_scale_table`, `skip_softmax_scale_tables`, `skip_softmax_target_sparsity`, `skip_softmax_calibration`) are not read.

Without any of these keys the engine is dense.

The builder emits the same `skip_softmax_prefill_input` / `skip_softmax_decode_input` attention attributes and
`skip_softmax_prefill_scale` / `skip_softmax_decode_scale` inputs
on every platform; which prefill kernel honors the table is a runtime choice:
the optimized Blackwell FMHA on SM100 / SM101 / SM110, the FMHA-v2 kernels on
every other supported SM (SM80 through SM121, including DGX Spark). Only
FP16, causal, non-sliding layers skip; the runtime dispatches the dense kernel
for prefills the table cannot skip.

## Supported Families

The explicit registry currently includes Llama, Mistral, Qwen2, Qwen3,
Qwen3-MoE, Qwen2/2.5/3-VL, Qwen3.5 dense and MoE, Qwen3-ASR, Qwen3-Omni,
Qwen3-TTS, InternVL3/3.5, Phi-4 Multimodal,
Nemotron-H/Omni, Gemma4 and Gemma4 Unified, DiffusionGemma, Cosmos3, and
Alpamayo. EAGLE3, EAGLE-4, MTP, DFlash/DFlash2, LiLiCorr, JetSpec, DSpark, and
Gemma4 assistant drafts use model-owned speculative definitions. Unsupported
`model_type` values fail before a TensorRT network is created and report the
registered choices.

The user guide contains an explicit
[implementation, CI, and known-gap matrix](../../docs/source/user_guide/getting_started/direct-engine-builder.md#support-and-validation-status).
This includes features such as FP8 embedding, reduced vocabulary, LoRA,
quantized formats, speculative modes, and current differences from the
supported ToT workflow.

## CI

The standard Edge-LLM L0 jobs remain enabled. Direct-builder coverage adds:

- A30 FP16 dense and EAGLE3 target/draft end-to-end cases
- RTX 5090 FP8 and NVFP4 dense end-to-end cases

Each case builds directly from a checkpoint, executes the matching C++ runtime,
checks the runtime artifact layout, and applies the existing accuracy check.
The RTX 5090 cases are part of the existing 50-series job, so they do not add a
new runner allocation.

See the
[ONNX-less builder user guide](../../docs/source/user_guide/getting_started/direct-engine-builder.md#build-time-comparison)
for the reproducible original-versus-direct build timing comparison.
