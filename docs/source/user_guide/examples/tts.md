# TTS (Text-to-Speech)

This guide covers the full pipeline for running Qwen3-TTS: export on x86 host, engine build on device, and inference.

The [supported model list](../getting_started/supported-models.md#speech-generation)
contains the validated CustomVoice, VoiceDesign, and Base checkpoints. They
share the Talker, CodePredictor, and Code2Wav pipeline; the runtime selects the
prompt contract from `tts_model_type` in the engine configuration.

## Precision & Quantization

| Component | Precision | Notes |
|---|---|---|
| Talker | FP16 | Quantized Talker checkpoints are not supported for Qwen3-TTS yet |
| CodePredictor | FP16, **FP8**, **NVFP4** | Quantize with `trtedge quantize ... --cp-quantization {fp8,nvfp4}`; `down_proj`, LM heads, codec embeddings, and KV-cache BMM remain FP16. NVFP4 only pays off on bandwidth-limited parts |
| Code2Wav | FP16 | |
| Clone encoders (Base) | FP16 build from FP32 ONNX | x-vector cosine 1.0 / codes 100% vs reference at FP16 |

> **Note:** Unlike Qwen3-Omni, Qwen3-TTS has no Thinker or visual encoder. The text embedding is self-contained in the Talker and exported as `text_embedding.safetensors`.

> **Note:** Export the CodePredictor from the quantize output and every other component from the
> checkpoint — the quantize output has no `speech_tokenizer/`, which Code2Wav export requires:
>
> ```bash
> export QUANT_ROOT=$MODEL_ROOT/cp_fp8
>
> trtedge quantize llm --model-dir "$MODEL_ID" \
>     --output-dir "$QUANT_ROOT" --cp-quantization fp8
> trtedge export "$MODEL_ID" "$MODEL_ROOT/onnx"
> trtedge export "$QUANT_ROOT" "$MODEL_ROOT/onnx" --components code_predictor
> ```

> **Prerequisites:** Complete the [Installation Guide](../getting_started/installation.md) before proceeding.

---

## Part 1: Export on x86 Host

Qwen3-TTS has three components: Talker, CodePredictor, and Code2Wav. Export all of them with `trtedge export`.

```bash
export WORKSPACE_DIR=$HOME/tensorrt-edgellm-workspace
export MODEL_ID=Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice
export MODEL_ROOT=$WORKSPACE_DIR/Qwen3-TTS-12Hz-1.7B-CustomVoice

trtedge export \
    "$MODEL_ID" \
    "$MODEL_ROOT/onnx"
```

### Expected Export Output

```
$MODEL_ROOT/onnx/
├── llm/
│   ├── model.onnx + model.onnx.data       # Talker ONNX
│   ├── config.json                        # model_type: qwen3_tts_talker
│   ├── embedding.safetensors              # codec embedding
│   ├── text_embedding.safetensors         # TTS-only (no Thinker)
│   ├── text_projection.safetensors
│   ├── tokenizer_config.json
│   ├── chat_template.model
│   └── tokenizer files
├── code_predictor/
│   ├── model.onnx + model.onnx.data       # CodePredictor ONNX
│   ├── config.json
│   ├── codec_embeddings.safetensors
│   ├── lm_heads.safetensors
│   └── small_to_mtp_projection.safetensors  # if not Identity
└── code2wav/
    ├── model.onnx + model.onnx.data       # Code2Wav vocoder
    └── config.json
```

### Transfer to Device

```bash
scp -r "$MODEL_ROOT/onnx" \
    <user>@<device>:~/tensorrt-edgellm-workspace/Qwen3-TTS-12Hz-1.7B-CustomVoice/
```

---

## Part 2: Build Engines

Three engine builds are required. Run these on the edge device.

```bash
cd /path/to/TensorRT-Edge-LLM
export WORKSPACE_DIR=$HOME/tensorrt-edgellm-workspace
export MODEL_ROOT=$WORKSPACE_DIR/Qwen3-TTS-12Hz-1.7B-CustomVoice
export ONNX=$MODEL_ROOT/onnx
export ENG=$MODEL_ROOT/engines

# 1. Build Talker LLM engine
./build/bin/llm_build \
    --onnx-dir $ONNX/llm \
    --engine-dir $ENG/talker \
    --max-input-len 4096 \
    --max-kv-cache-capacity 4096 \
    --max-batch-size 1

# 2. Build CodePredictor LLM engine
./build/bin/llm_build \
    --onnx-dir $ONNX/code_predictor \
    --engine-dir $ENG/code_predictor \
    --max-input-len 4096 \
    --max-kv-cache-capacity 4096 \
    --max-batch-size 1

# 3. Build Code2Wav engine
./build/bin/audio_build \
    --onnx-dir $ONNX/code2wav \
    --engine-dir $ENG
```

`audio_build` writes the Code2Wav engine to `$ENG/code2wav`. Use `--engine-dir $ENG`; passing `$ENG/code2wav` would create an extra nested directory.

> **Note:** To run several requests together with `multistage_inference --batch-size`,
> raise `--max-batch-size` on the Talker and CodePredictor builds; the smaller of
> the two caps a batch.

Build time: < 5 minutes

---

## Part 3: Run Inference

> **Note:** Speech output runs only through `multistage_inference`. The
> `qwen3_tts_inference` binary is removed, and `llm_inference` does not output
> speech.

`multistage_inference` runs the engines from Part 2 as one stage graph and
reads the request file that this section describes.

### Input File Format

Each request specifies a `messages` array and an optional per-request `speaker`. If omitted, the top-level `speaker` default is used.

```json
{
    "talker_temperature": 0.9,
    "talker_top_k": 50,
    "repetition_penalty": 1.05,
    "speaker": "ryan",
    "requests": [
        {
            "messages": [{"role": "assistant", "content": "Hello, how can I help you today?"}]
        },
        {
            "speaker": "serena",
            "messages": [{"role": "assistant", "content": "The weather is sunny and warm."}]
        }
    ]
}
```

**Available speakers:** `ryan`, `serena`, `aiden`, `vivian`, `dylan`, `eric`, `uncle_fu`, `ono_anna`, `sohee`

**Sampling parameters:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `talker_temperature` | 0.9 | Sampling temperature |
| `talker_top_k` | 50 | Top-K sampling |
| `talker_top_p` | 1.0 | Top-P sampling |
| `repetition_penalty` | 1.05 | Penalize repeated codec tokens |
| `max_audio_length` | 4096 | Max codec frames per request |
| `speaker` | config default | Top-level speaker fallback |
| `language` | `"auto"` | Top-level language fallback (see below) |

### Language Conditioning (CustomVoice)

CustomVoice checkpoints support explicit language conditioning: pass a `language` key
(top-level default and/or per-request override, same convention as `speaker`) and the
Talker prefill switches to the language-conditioned layout used by the PyTorch reference.

```json
{
    "speaker": "vivian",
    "language": "chinese",
    "requests": [
        {"messages": [{"role": "assistant", "content": "今天天气真不错。"}]},
        {"language": "english", "messages": [{"role": "assistant", "content": "The weather is nice today."}]}
    ]
}
```

**Supported language names** (from the checkpoint's `codec_language_id` map): `chinese`,
`english`, `german`, `italian`, `portuguese`, `spanish`, `japanese`, `korean`, `french`,
`russian`, `beijing_dialect`, `sichuan_dialect`. Names are matched case-insensitively.

Behavior notes:

- Omitting `language` (or setting `"auto"`) keeps the historical no-language prefill —
  output is byte-identical to engines/runtimes without language support.
- Unknown language names log a warning and fall back to `auto`.
- Dialect speakers (`eric` → `sichuan_dialect`, `dylan` → `beijing_dialect`) automatically
  activate their dialect conditioning when `language` is `auto` or `chinese`, matching the
  PyTorch reference behavior.
- Engines exported before language support (config.json without `codec_language_id`) ignore
  the field with a warning. Re-export with a CustomVoice checkpoint to pick up the map.

### Instruction Control

CustomVoice and VoiceDesign checkpoints accept a natural-language style instruction via the
`instruct` key (top-level default and/or per-request override):

```json
{
    "speaker": "ryan",
    "requests": [
        {"instruct": "Speak in a whisper, very softly",
         "messages": [{"role": "assistant", "content": "The weather is sunny and warm."}]}
    ]
}
```

The instruction is wrapped as a user turn, projected through `text_projection`, and prepended
to the Talker prefill, matching the PyTorch reference. Omitting `instruct` keeps the exact
historical prefill.

### VoiceDesign

VoiceDesign checkpoints (`tts_model_type: voice_design`) design the entire voice from the
instruction — there are no preset speakers and the prefill carries no speaker row. Export and
build work the same as CustomVoice; requests use `instruct` (+ optional `language`) and any
`speaker` field is ignored.

### Voice Clone (Base checkpoints)

Base checkpoints (`tts_model_type: base`) clone a voice from reference audio. The reference
encoders (ECAPA speaker encoder and the Mimi speech-tokenizer encoder) run **on device as
TensorRT engines** — export emits them automatically for Base checkpoints under
`clone_encoders/`:

```
onnx/clone_encoders/
├── speaker_encoder.onnx           # 24kHz wav (dynamic) -> x-vector; mel front-end folded in
└── speech_tokenizer_encoder.onnx  # 24kHz wav (static 40s bucket) -> RVQ codes [T, 16]
```

Build them alongside the other engines, before you write the graph in [Run](#run):

```bash
trtexec --onnx=$ONNX/clone_encoders/speaker_encoder.onnx --fp16 \
    --minShapes=wav:1x24000 --optShapes=wav:1x240000 --maxShapes=wav:1x960000 \
    --saveEngine=$ENG/clone_encoders/speaker_encoder.engine
trtexec --onnx=$ONNX/clone_encoders/speech_tokenizer_encoder.onnx --fp16 \
    --saveEngine=$ENG/clone_encoders/speech_tokenizer_encoder.engine
```

The graph includes the clone encoders when it finds them in `$ENG/clone_encoders`. Pass
reference audio directly in requests (`ref_audio` / `ref_text`, top-level default and/or
per-request):

```json
{
    "requests": [
        {"ref_audio": "/path/to/reference.wav",
         "messages": [{"role": "assistant", "content": "Cloned timbre only (x-vector mode)."}]},
        {"ref_audio": "/path/to/reference.wav",
         "ref_text": "exact transcript of the reference audio",
         "messages": [{"role": "assistant", "content": "Cloned timbre and prosody (ICL mode)."}]}
    ]
}
```

Any wav/mp3/flac sample rate is accepted (decoded and resampled to 24kHz internally).
Omitting `ref_text` clones timbre alone from the x-vector; providing it additionally
conditions in-context on the reference (transcript, codec codes) pair for closer prosody
matching. References longer than 40 s are truncated for the codec encoder.

### Sub-talker Sampling

The CodePredictor (sub-talker) sampling is independent from the Talker and can be tuned via
`subtalker_temperature` / `subtalker_top_k` / `subtalker_top_p`. Unset values fall back to
the reference implementation's hardcoded `code_predictor.generate` defaults
(temperature 1.0 / top-k 50 / top-p 0.8); they do not inherit the `talker_*` values.

### Run

1. On the device, write the graph file, `multistage_config.json`, into `$ENG`.
   This step builds nothing and reads the checkpoint's configuration files, not
   its weights; `--model-dir` takes a local copy of the checkpoint that you
   exported in Part 1.

   ```bash
   cd /path/to/TensorRT-Edge-LLM
   export WORKSPACE_DIR=$HOME/tensorrt-edgellm-workspace
   export MODEL_ROOT=$WORKSPACE_DIR/Qwen3-TTS-12Hz-1.7B-CustomVoice
   export ENG=$MODEL_ROOT/engines

   trtedge build --graph-only --model-dir /path/to/checkpoint --engine-dir $ENG
   ```

   Add `--streaming` to this command for a graph that streams speech; see
   [Vocoder Windows and Streaming](#vocoder-windows-and-streaming).

2. Run the request file:

   ```bash
   ./build/bin/multistage_inference --config $ENG \
       --input-file input.json --output-file output.json \
       --output-audio-dir ./audio_output
   ```

The speech for request `<i>`, counting from 0, is written to
`./audio_output/audio_req<i>.wav`, and its RVQ codes to
`./audio_output/rvq_req<i>.safetensors`. `multistage_inference` loads the
tokenizer from beside the Talker engine and the clone encoders from the
directory that the graph names. To speak one line without a request file, pass
`--prompt "Hello" --voice ryan --out-audio hello.wav` instead of the
request-file flags. For batching and the graph file, see
[Multi-Stage Graph](../../developer_guide/software-design/multi-stage-graph.md).

### Output JSON Example

`output.json` records each request's audio file, sample count, duration, and
RVQ code file. Each response also reports host wall-clock timings and
per-stage details in `stages`, which this example omits:

```json
{
  "input_file": "input.json",
  "responses": [
    {
      "request_idx": 0,
      "messages": [{"role": "assistant", "content": "Hello, how can I help you today?"}],
      "audio_file": "./audio_output/audio_req0.wav",
      "audio_samples": 120960,
      "audio_sample_rate": 24000,
      "audio_duration_ms": 5040,
      "rvq_file": "./audio_output/rvq_req0.safetensors",
      "ok": true,
      "error": ""
    }
  ]
}
```

### Vocoder Windows and Streaming

`multistage_inference` vocodes RVQ codes in windows while the Talker runs. Each
window holds `--chunk-frames` codec frames, 25 by default, and is vocoded
together with the preceding left-context frames that the Code2Wav configuration
names, which keeps window seams clean.

- The RVQ codes do not depend on the window size; only the vocoding changes.
- Waveforms can differ slightly from a one-pass vocode at window seams. Add
  `--whole-utterance` to vocode each utterance in one pass when it fits the
  Code2Wav engine, such as for offline comparison against reference audio.
- Time to first playable audio grows with the window: a window must accumulate
  before its first Code2Wav call, about `N / 12.5` s of audio for `N` frames,
  plus vocode time.

A graph written with `--streaming` vocodes a shorter first window, with Code2Wav
on the talker's lane, where the first audio arrives soonest; see
[Stream speech](../../developer_guide/software-design/multi-stage-graph.md#stream-speech).
Windows and streaming work with every checkpoint family and voice-control
feature above (speaker, language, instruct, VoiceDesign, clone). Text input is
consumed whole per request; streaming text input is not supported.

## CodePredictor speculative decoding

The CodePredictor loop dominates audio decode time and can speculate with no draft model and no
retraining, reusing the `lm_head` the checkpoint already carries for each RVQ depth. It is off by
default; add `--cp-spec-verify-size N` (one committed RVQ depth plus `N-1` drafted depths, valid
range 2-8) to the command above:

```bash
./build/bin/multistage_inference --config $ENG \
    --input-file $WORKSPACE_DIR/input.json \
    --output-file $WORKSPACE_DIR/output.json \
    --output-audio-dir $WORKSPACE_DIR/audio \
    --cp-spec-verify-size 3
```

Engines need no special build step, and the sampled output distribution is unchanged. See
[CodePredictor Speculative Decoding](../features/codepredictor-speculative-decoding.md) for the
design, the acceptance behaviour, and the limitations.
