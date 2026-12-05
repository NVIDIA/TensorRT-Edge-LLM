# Safety inference example

`llm_inference_safe` demonstrates the public `SafetyRuntime` API for InternVL
inference: loading a request with text and an image, initializing the runtime,
running inference, saving the response, and handling runtime cleanup. The runtime
selects its processing capabilities internally from the model inference definition.

## Build and run

Configure an Edge-LLM build with `ENABLE_SAFETY_RUNTIME=ON` and the appropriate
TensorRT Safety package and platform toolchain, then build:

Follow the [Safety build prerequisites](../../cpp/safety_inference/README.md),
including generation and selection of the matching FMHA artifacts.

```bash
cmake --build BUILD_DIR --target llm_inference_safe --parallel
```

The example supports both proxy development environments (such as QNX Standard)
and QNX Safety. It uses device 0.

On QNX Safety (`IS_QNX_SAFE=ON`), the example additionally owns an explicit CUDA
context and coordinates the VM lifecycle through NvDVMS. Start it in `INIT_DONE`
with the `Nvdvms/ClientCommGetState` and `Nvdvms/ClientCommSetState` abilities.
All VM clients must be ready for the transition to Operational.

In this environment, runtime initialization prepares resources and warms up the
engines before the example requests Operational. Healthy teardown enters Deinit
Preparation, releases the Runtime and CUDA context, and disconnects the NvDVMS
client. The system supervisor controls the VM's subsequent lifecycle.

Create `request.json`. Image paths are absolute or relative to this JSON file:

```json
{
  "max_generate_length": 128,
  "requests": [{
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image", "image": "image.jpg"},
        {"type": "text", "text": "Describe this image."}
      ]
    }]
  }]
}
```

```bash
BUILD_DIR/bin/llm_inference_safe \
    --engineDir /path/to/llm-engines \
    --multimodalEngineDir /path/to/visual-engines \
    --inputFile request.json --outputFile result.json
```

The engine directories contain the Safety builder's engines, companion
libraries, and configuration. The processing implementation also needs the
model's tokenizer, chat template, and embedding assets. Supply artifacts from
the same model/export. Add `--enableCudaGraphCapture` to request capture during
Initialization.

The example prepares the input and output containers before initialization. It
reserves `max_generate_length` output tokens and 64 KiB of output text; adjust
that application-owned text capacity for the workload. Generation uses the
recipe's greedy sampler. Results contain `output_ids` and `output_texts` and
are written only after successful inference and teardown.

After a fatal error, the example queries the retained recorder and skips SDK
cleanup. This one-shot process then returns failure, retaining the runtime and
its CUDA context until process exit. A long-lived application must retain its
Runtime owner for error queries and let its supervisor decide final recovery or
termination.

## Benchmark

Add `--benchmarkReport report.json` to run `--warmup` untimed requests (default
5) followed by `--iterations` measured requests (default 20) through the same
public `SafetyRuntime::handleRequest` path. Latency is the wall-clock time of
each `handleRequest` call. The report records initialization and
deinitialization time, request wall-clock statistics, generated token
counts, tokens per second, engine and input SHA-256 identities, the fixed stage
profiles, the TensorRT Safety version, and the Edge-LLM revision. Pass
`--platform` and `--driveOsVersion` to record what the process cannot query.
Like `llm_bench`, the example prints a JSON statistics summary and report path.
E2E throughput counts all output tokens over the complete request wall time.

```bash
BUILD_DIR/bin/llm_inference_safe \
    --engineDir /path/to/llm-engines \
    --multimodalEngineDir /path/to/visual-engines \
    --inputFile request.json --outputFile result.json \
    --benchmarkReport report.json --warmup 5 --iterations 20
```

The report and console summary include a memory snapshot taken after runtime
initialization and engine warmup, immediately before entering Operational.
CUDA free and total memory are device-wide figures. Host memory is reported as
process RSS on Linux, or process-private and shared SYSRAM mappings on QNX;
unavailable host measurements are `null`. These figures are snapshots, not peak
usage, and must not be added together as a process total on unified-memory systems.
Memory queries run outside the timed request loop.

If execution or teardown fails, the benchmark report has `status: "failed"`,
an error description, and samples from completed measured requests. Failed runs
return a nonzero exit code. Performance baselines require `status: "complete"`.

## InternVL3-1B FP8

The Safety exporter accepts per-tensor E4M3 FP8 linear layers in the HF-native
`internvl` layout, such as `OpenGVLab/InternVL3-1B-hf`. FP8 is not supported for
the original `internvl_chat` layout, such as `OpenGVLab/InternVL3-1B`; use the
HF-native checkpoint for FP8 quantization. Original-layout FP16 export remains
supported. Format support does not guarantee checkpoint accuracy. Attention,
KV, embeddings, normalization, and patch convolution remain FP16 with the options
below. FP8 attention/KV and block-scaled FP8 are not supported by this Safety
export path.

Use the [standalone quantizer](../../tensorrt_edgellm/quantization/README.md)
on a compatible GPU with the quantization extra installed. Set `BASE` to the
source checkpoint, `FP8_CHECKPOINT` to the quantized checkpoint output directory,
and `ONNX_DIR` to a fresh export directory:

```bash
tensorrt-edgellm-quantize llm --model-dir "$BASE" \
  --output-dir "$FP8_CHECKPOINT" \
  --quantization fp8 --visual-quantization fp8 --image-dataset mmmu
tensorrt-edgellm-export --safety "$FP8_CHECKPOINT" "$ONNX_DIR"
```

Omit `--quantization fp8` to keep the LLM FP16, or omit
`--visual-quantization fp8` to keep the visual encoder and projector FP16.
Missing or invalid calibration scales are rejected during export.

Build the exported `llm` and `visual` components using the
[Safety builders](../../cpp/safety_inference/README.md), then run the example
above with their engine directories. FP8 uses the same build and inference
interfaces as FP16; there is no FP8 runtime flag. Keep each engine with its
matching target-specific companion library and model assets. Export success
alone does not establish target compatibility or model accuracy.
