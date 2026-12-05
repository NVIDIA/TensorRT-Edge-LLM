# Alpamayo-R1-10B (Vision-Language-Action)

Complete workflow for running [nvidia/Alpamayo-R1-10B](https://huggingface.co/nvidia/Alpamayo-R1-10B), a Vision-Language-Action (VLA) model that combines a VLM backbone with an action expert.

> **Prerequisites:** Complete the
> [Installation Guide](../../getting_started/installation.md) for both x86
> host and edge device. The checkpoint may require Hugging Face login and
> license access before downloading.

---

## Architecture Overview

Alpamayo-R1-10B runs as a chained VLM + action pipeline:

1. **VLM backbone** — exported through `tensorrt_edgellm` as `onnx/llm` and `onnx/visual`; it processes image, text, and trajectory-history tokens and generates language output.
2. **Action expert** — exported through `tensorrt_edgellm` as `onnx/action`; it consumes the VLM KV cache and produces future action waypoints.

Both stages are run with a single `action_inference` invocation. The engines are built separately and loaded together at runtime.

For ONNX export, `--tp-size` selects the LLM's TP size and the compatible
action model: TP=1 uses paged prefix reuse, and TP>1 uses dense KV inputs.
The action engine runs on one device in both cases.

For the [direct engine builder](../../getting_started/direct-engine-builder.md),
Alpamayo action builds default to `--reuse-llm-kv-cache=true` for an LLM
using TP=1. For an LLM using TP>1, build action separately with
`--components action --reuse-llm-kv-cache=false`.

The current TensorRT Edge-LLM input parser accepts image files, text, and
trajectory history points as `[x, y, z]`. The action output is written as
`output_trajectory`, a list of `(accel, kappa)` acceleration and curvature pairs.

---

## Step 1: Export (x86 Host)

```bash
export WORKSPACE_DIR=$HOME/tensorrt-edgellm-workspace
export MODEL_NAME=Alpamayo-R1-10B
mkdir -p $WORKSPACE_DIR
cd $WORKSPACE_DIR

# Download Alpamayo-R1-10B from HuggingFace
hf auth login
hf download nvidia/Alpamayo-R1-10B --local-dir $MODEL_NAME

# Export language model backbone, visual encoder, and action expert
trtedge export \
  $MODEL_NAME \
  $MODEL_NAME/onnx \
  --max-kv-cache-capacity 4096
```

This creates `onnx/llm`, `onnx/visual`, and `onnx/action`.

> **Note:** The export also reads the public
> [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
> configuration from Hugging Face.
>
> This guide covers the FP16 flow. Quantized export of the LLM is not covered
> in 0.12.0; see [Limitations and Known Issues](../../getting_started/limitations.md).
>
> The action expert uses FP16 weights and action KV. The `--max-kv-cache-capacity`
> value must match the `--max-kv-cache-capacity` used when building the LLM engine
> in Step 3.

## Step 2: Transfer to Device

```bash
scp -r $MODEL_NAME/onnx \
  <device_user>@<device_ip>:~/tensorrt-edgellm-workspace/$MODEL_NAME/
```

## Step 3: Build Engines (Thor Device)

```bash
export WORKSPACE_DIR=$HOME/tensorrt-edgellm-workspace
export MODEL_NAME=Alpamayo-R1-10B
cd /path/to/TensorRT-Edge-LLM

# Build language model engine
./build/bin/llm_build \
  --onnx-dir $WORKSPACE_DIR/$MODEL_NAME/onnx/llm \
  --engine-dir $WORKSPACE_DIR/$MODEL_NAME/engines/llm \
  --max-input-len 3424 \
  --max-kv-cache-capacity 4096 \
  --max-batch-size 1

# Build visual encoder engine
./build/bin/visual_build \
  --onnx-dir $WORKSPACE_DIR/$MODEL_NAME/onnx/visual \
  --engine-dir $WORKSPACE_DIR/$MODEL_NAME/engines \
  --min-image-tokens 160 \
  --max-image-tokens 18432 \
  --max-image-tokens-per-image 192

# Build action expert engine
./build/bin/action_build \
  --onnx-dir $WORKSPACE_DIR/$MODEL_NAME/onnx/action \
  --engine-dir $WORKSPACE_DIR/$MODEL_NAME/engines \
  --max-batch-size 1
```

Use `--max-batch-size 1` for single-scene deployment, and the same value for
the language model and action engines.

`visual_build` writes `$WORKSPACE_DIR/$MODEL_NAME/engines/visual/`, and
`action_build` writes `$WORKSPACE_DIR/$MODEL_NAME/engines/action/`. Both
subdirectories are loaded through `--multimodal-engine-dir` during inference.

## Step 4: Prepare an Input

Alpamayo takes 4 cameras at 4 timesteps (16 images) and 16 egomotion history
points. Build requests from the
[NVIDIA PhysicalAI Autonomous Vehicles](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)
dataset with the dataset preparation script. Accept the dataset license and run
`hf auth login` first. Only the selected clips are downloaded:

```bash
pip install -r examples/accuracy/requirements-physical-ai-av.txt
python examples/accuracy/scripts/prepare_dataset.py \
  --dataset PhysicalAIAV \
  --max_samples 1 \
  --output_dir $WORKSPACE_DIR/physical_ai_av
```

Copy the output directory to the device. Each request has this format, and you
can also write one by hand. The `trajectory` item provides past egomotion
history as `[x, y, z]` positions:

```json
{
    "batch_size": 1,
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 50,
    "max_generate_length": 128,
    "requests": [
        {
            "messages": [
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": "You are a driving assistant that generates safe and accurate actions."
                        }
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": "/path/to/frame_00.png"},
                        {"type": "image", "image": "/path/to/frame_01.png"},
                        {"type": "image", "image": "/path/to/frame_02.png"},
                        {"type": "image", "image": "/path/to/frame_03.png"},
                        {"type": "image", "image": "/path/to/frame_04.png"},
                        {"type": "image", "image": "/path/to/frame_05.png"},
                        {"type": "image", "image": "/path/to/frame_06.png"},
                        {"type": "image", "image": "/path/to/frame_07.png"},
                        {"type": "image", "image": "/path/to/frame_08.png"},
                        {"type": "image", "image": "/path/to/frame_09.png"},
                        {"type": "image", "image": "/path/to/frame_10.png"},
                        {"type": "image", "image": "/path/to/frame_11.png"},
                        {"type": "image", "image": "/path/to/frame_12.png"},
                        {"type": "image", "image": "/path/to/frame_13.png"},
                        {"type": "image", "image": "/path/to/frame_14.png"},
                        {"type": "image", "image": "/path/to/frame_15.png"},
                        {
                            "type": "trajectory",
                            "trajectory": [
                                [-13.570470809936523, 0.06137955188751221, -0.021795138716697693],
                                [-12.617349624633789, 0.05502257123589516, -0.021485785022377968],
                                [-11.672354698181152, 0.04983367770910263, -0.019761288538575172],
                                [-10.733928680419922, 0.04469458386301994, -0.01891801320016384],
                                [-9.802403450012207, 0.03998061269521713, -0.019592544063925743],
                                [-8.87903118133545, 0.034502264112234116, -0.016824787482619286],
                                [-7.963467121124268, 0.03007129393517971, -0.011910118162631989],
                                [-7.054953098297119, 0.02519317716360092, -0.008388019166886806],
                                [-6.15440559387207, 0.020703254267573357, -0.003812047652900219],
                                [-5.261260032653809, 0.016889382153749466, 0.0007052596774883568],
                                [-4.374241828918457, 0.012481293641030788, 0.004680476617068052],
                                [-3.4911155700683594, 0.00914590060710907, 0.0029235705733299255],
                                [-2.611931085586548, 0.005678099580109119, 7.79956899350509e-05],
                                [-1.736931562423706, 0.003552841255441308, -0.0018224255181849003],
                                [-0.8664319515228271, 0.001968142343685031, -0.001738768769428134],
                                [0.0, 0.0, 0.0]
                            ]
                        },
                        {
                            "type": "text",
                            "text": "output the chain-of-thought reasoning of the driving process, then output the future trajectory."
                        }
                    ]
                }
            ]
        }
    ]
}
```

## Step 5: Run Inference (Thor Device)

```bash
cd /path/to/TensorRT-Edge-LLM

./build/bin/action_inference \
  --engine-dir $WORKSPACE_DIR/$MODEL_NAME/engines/llm \
  --multimodal-engine-dir $WORKSPACE_DIR/$MODEL_NAME/engines \
  --input-file $WORKSPACE_DIR/physical_ai_av/physical_ai_av_dataset.json \
  --output-file $WORKSPACE_DIR/output_action.json
```

Check `output_action.json` for the response. Each entry includes `output_text` (VLM language output) and `output_trajectory` (64 predicted (accel, kappa) acceleration and curvature pairs).

## Action CUDA Graph

For TP=1, Action CUDA Graph is enabled by default. Runtime initialization
prepares a graph for each supported action batch size after context memory and
LLM KV pools are ready. Requests update their inputs and replay the graph;
there is no first-request capture or required warmup option.

Initialization adds capture time and graph storage for the configured action
batch range. The cached contexts share the existing activation buffer.

To use eager action execution, add `--disable-action-cuda-graph` to your
`action_inference` command. For C++ integrations, set the deployment option
before constructing the runtime:

```cpp
trt_edgellm::rt::DeploymentOptions options{};
// Set engine paths and other deployment options.
options.enableActionCudaGraph = false;
trt_edgellm::rt::LLMInferenceRuntime runtime(std::move(options), stream);
```

The graph contains the ten-step denoising loop, including timestep transfers
from runner-owned pinned host buffers and device-to-device trajectory updates.
RoPE preparation, request metadata updates, and the final output transfer remain
outside the graph. Prefix page-table contents and KV lengths are copied to
fixed runner-owned device buffers before replay; attention reads prefix pages
from the LLM KV pools.

Recoverable initialization capture failures keep the affected batch on eager
execution. TP configurations outside the supported scope also use eager
execution. Replacing context memory, changing the execution stream, or changing
LLM KV-pool addresses invalidates the graphs. Subsequent requests use eager
execution until graph initialization is explicitly performed again; requests
never capture a new graph. Unknown CUDA errors and replay errors propagate.

Graph preparation adds initialization time and persistent resources. Measure
initialization cost separately from steady-state Action and end-to-end latency.
The action option is independent of LLM decoding CUDA Graph settings.
Environment variables do not control Action CUDA Graph.
