# Multi-Stage Graph

Qwen3-Omni runs several engines for one request: a thinker (the LLM backbone)
that writes the text reply, a talker and its code predictor that turn the reply
into codec tokens, a vocoder (code2wav) that turns codec tokens into audio, and
the audio and visual encoders in front of the thinker. Qwen3-TTS has no thinker;
its talker speaks the text it is given. The multi-stage graph records which
engines a deployment has, and which output feeds which input, in one file,
`multistage_config.json`, that the builder writes next to the engines.
`multistage_inference` loads that file and runs requests through it; it is the
C++ binary that outputs speech.

A build whose only components are an `llm` and its audio or visual encoders gets
a one-stage graph, so LLMs, VLMs, and ASR models also run through
`multistage_inference`. MiniMax-H3 runs its text encoder, denoiser, and audio
and video decoders as a graph too; see [MiniMax-H3](../../user_guide/examples/minimax-h3.md).

```mermaid
graph LR
    R[request] --> T[thinker]
    T -- text --> TO[text output]
    T -- hidden states and text --> K[talker and code predictor]
    K -- codec tokens --> V[code2wav]
    V -- audio --> AO[audio output]
```

## Build the engines

The experimental `tensorrt-edgellm-build` writes `multistage_config.json` into
`--engine-dir` after it builds the components:

```bash
tensorrt-edgellm-build --model-dir $CKPT --engine-dir $ENG \
    --max-input-len 1024 --max-kv-cache-capacity 4096 --max-batch-size 4
```

`--max-batch-size` caps how many requests run together; see
[Batch requests](#batch-requests).

Engines from the supported workflow, `tensorrt-edgellm-export` and the C++
builders, come without a graph. To write one for the engines already in `$ENG`
without building anything, run:

```bash
tensorrt-edgellm-build --graph-only --model-dir $CKPT --engine-dir $ENG
```

It looks for the backbone in `$ENG`, `$ENG/thinker`, or `$ENG/llm`, for the
encoders in `audio/` and `visual/` under `$ENG` or `$ENG/multimodal`, and for
every other engine in its own subdirectory, such as `$ENG/talker`,
`$ENG/code_predictor`, and `$ENG/code2wav`. An engine anywhere else is left out
of the graph, along with every stage that needs it. A warning names each such
component that `--components all` builds, with the paths tried.

Add `--streaming` to either command for a graph that streams speech: the
thinker, the talker, and the vocoder each run on a lane of their own, so the
talker starts on the reply's first tokens and the vocoder on the talker's first
frames, and the vocoder's first window is short. A graph with no thinker, such
as a Qwen3-TTS graph, keeps one lane and gets only the short first window: there
the first window, vocoded beside the talker's next frames, reaches the caller
later than vocoded between them. Only a `chunk_stream` edge can cross lanes, so a
graph whose stages hand each other device tensors, such as a `minimax_h3` graph,
keeps one lane. See [Stream speech](#stream-speech).

The builder writes no graph, and logs why, for a tensor-parallel build, a
`qwen3_omni_moe` build without its `llm` component, or a build
with a component that no stage runs, such as an action expert.

## Run requests

Run one request from the command line:

```bash
# Text in; the reply on stdout and the speech in hello.wav.
./build/bin/multistage_inference --config $ENG --prompt "Hello" --out-audio hello.wav

# Audio in.
./build/bin/multistage_inference --config $ENG --audio question.wav --out-audio answer.wav
```

Without `--out-audio`, or `--output-audio-dir` for a request file, only the stages
that produce text run, so a speech model answers in text and skips the talker
and the vocoder. A graph without a text output, such as Qwen3-TTS, always runs
its speech stages. `--voice SPEAKER` selects one of the checkpoint's speakers.

Run a request file:

```bash
./build/bin/multistage_inference --config $ENG --input-file requests.json \
    --output-file predictions.json --output-audio-dir out --batch-size 4
```

The request file has the format that `llm_inference` reads (see
[Input format](../../user_guide/format/input-format.md)) or, for Qwen3-TTS, the
[TTS input file format](../../user_guide/examples/tts.md#input-file-format).
Talker and code-predictor sampling keys (`talker_*`, `cp_*`, `subtalker_*`)
take effect at the top level and in each request's `sampling` object.
Each entry in `predictions.json` has the fields `llm_inference` writes; for
speech, `audio_file`, `audio_samples`, `audio_sample_rate`, `audio_duration_ms`,
and `rvq_file`; and `ok`, `error`, and per-stage details in `stages`.
`--output-audio-dir` receives `audio_req<i>.wav` and the talker's codes as
`rvq_req<i>.safetensors`, where `<i>` is the request's position in the file.

The following table lists common flags; `multistage_inference --help` lists the
rest.

| Flag | Effect |
|---|---|
| `--whole-utterance` | Vocode each utterance after the talker finishes it, in one pass when it fits the vocoder engine. By default, audio is vocoded in windows while the talker runs. Like `--chunk-frames`, it also drops a streaming graph's shorter first window. |
| `--sampling JSON` | Default sampling settings, such as `{"temperature":0.7,"talker_temperature":0.9}`. Keys in the request file override them. |
| `--style JSON` | Style settings of one request, such as a video's `{"height":768,"width":1344}`. |
| `--out-video`, `--output-video-dir` | Write the frames of a video terminal as raw 8-bit RGB, one file per request. |
| `--dump-profile` | With `--input-file`, print GPU stage timings, peak memory, and wall-clock time. |
| `llm_inference` deployment flags | `--spec-decode`, `--enable-context-reuse`, `--visual-prune`, and the other deployment flags that `--help` lists apply to the backbone stage. |

## Batch requests

`--batch-size N` runs up to N requests from a file as one cohort: the backbone
decodes them as one batch, the talker and code predictor step them together one
codec frame at a time, and the vocoder processes each in turn. A cohort is also
capped by the `max_batch` that the build wrote. Its requests must run the same
stages with the same request fields, such as a voice, and share batch-wide
settings such as sampling. A request that does not fit runs in a later cohort.

A request's text ends as soon as the backbone has written it, and its audio as
soon as all of its own stages are done, while the rest of its cohort keeps
running. The audio of a request that is cancelled or fails before all of its
own stages are done ends when the whole cohort is done.

## Stream speech

In the default graph, speech starts after the thinker finishes every reply in
the cohort. A graph built with `--streaming` differs from the default one in
four settings, which can also be set by hand:

| Setting | Where | Effect |
|---|---|---|
| `stream_lane` | Each stage | Stages on different lanes run on their own host thread and CUDA stream, and overlap on the GPU. An edge between lanes must be a `chunk_stream`. |
| `incremental` | `config` of the thinker and the talker | The thinker decodes one round per step through a runtime session (one token, or every token a speculative round accepts) and publishes the reply as it grows. The talker prefills on the first reply token (`segments` layout) or the first four (`chunked`) and reads one more token for each frame. Behind an `incremental` thinker the talker must be `incremental` too: one that reads the reply whole refuses a reply still being written. |
| `max_lead` | The thinker | Holds the thinker once it is that many tokens ahead of what the talker needs next, so that it does not take the GPU from the talker. The hold lasts as long as the talker reads the reply, so the text streams no faster than the talker reads it, about one token per frame. The check runs before each round, so a speculative thinker can pass it by the tokens one round accepts. `--streaming` sets 2. |
| `first_chunk_frames` | `config` of code2wav | Vocodes a shorter first window, 10 frames under `--streaming`; later windows end where the default ones do. |

Streaming changes when a stage runs, not what it reads: the talker reads the
same reply tokens and the vocoder the same frames. The exception is a cohort
whose longest prompt leaves less room in the KV cache than
`max_generate_length` asks for: the default thinker shortens every reply in
the cohort to that room, while an `incremental` thinker shortens each reply
only to the room its own prompt leaves. Because an `incremental` thinker
budgets, samples, and templates each request on its own, requests that differ
in `max_generate_length`, in their sampling settings, or in their chat-template
settings can also share its cohort. On a speculative thinker, requests whose
sampling settings differ share a cohort only when it drafts for neither of
them, since a speculative decoder takes one set per batch. For each request,
`multistage_inference` reports `time_to_first_token_ms`,
`time_to_first_playable_audio_ms`, `end_to_end_ms`, and `audio_stall_ms`,
wall-clock times on the host from the start of the cohort's run.

## The graph file

An abridged Qwen3-Omni graph; the builder writes the complete file:

```json
{
  "schema_version": 1,
  "terminals": ["thinker:text", "code2wav:audio"],
  "stages": [
    {
      "id": "thinker", "runner": "llm.backbone", "artifact": ".", "kind": "autoregressive",
      "inputs": [
        {"name": "prompt", "from": "request:messages", "on_missing": "fail"},
        {"name": "audio", "from": "request:audio", "on_missing": "skip"}
      ],
      "emits": [
        {"id": "text", "kind": "text", "transport": "chunk_stream", "terminal": true},
        {"id": "accept_hidden", "kind": "hidden", "transport": "chunk_stream"}
      ]
    },
    {
      "id": "talker", "runner": "qwen3_omni.talker", "artifact": "talker", "kind": "autoregressive",
      "inputs": [
        {"name": "hidden", "from": "thinker:accept_hidden", "on_missing": "fail"},
        {"name": "text_ids", "from": "thinker:text", "on_missing": "fail"},
        {"name": "voice", "from": "request:voice", "on_missing": "skip"}
      ],
      "emits": [{"id": "codes", "kind": "codec", "transport": "chunk_stream"}]
    },
    {
      "id": "code2wav", "runner": "qwen3_omni.code2wav", "artifact": "code2wav", "kind": "iterative",
      "inputs": [{"name": "codes", "from": "talker:codes", "on_missing": "fail"}],
      "emits": [{"id": "audio", "kind": "audio", "transport": "chunk_stream", "terminal": true}]
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `id` | Stage name. Other stages read its outputs as `<id>:<port>`. |
| `runner` | Stage implementation: `llm.backbone`, `qwen3_omni.talker`, `qwen3_omni.code2wav`, or one of the `minimax_h3` stages. |
| `artifact` | Engine directory, relative to the directory that holds `multistage_config.json`. |
| `kind` | Shape of the work, such as `autoregressive` or `iterative`; it must match the runner. |
| `inputs[].from` | `request:<field>` for a request field, or `<stage>:<port>` for another stage's output. |
| `inputs[].on_missing` | What happens when the source is missing for a request: `skip` runs the stage without the input; `fail` (the default) and `prune` leave the stage out, and the request fails only if a requested output needs that stage. |
| `emits` | Output ports. `terminal: true` marks an output returned to the caller, text, audio, or image frames, and `terminals` lists those outputs. |
| `max_batch`, `max_seq` | Cohort width and sequence budget, set by the build. |
| `config` | Settings that only the runner reads. |

For each request, only the stages it needs run: a stage runs when the request
supplies its inputs and its output reaches a requested terminal.

To check a graph that you edit by hand, run
`multistage_inference --config $ENG --validate-config`. It checks the structure
of `multistage_config.json` and that the graph matches the runners that
`multistage_inference` links, without loading plugins or engines, and then
exits.

## Add a model

- A model whose encoders feed one decoder needs no work: it gets the one-stage
  graph.
- A new topology adds a `multistage_topology(bundle, components, args)` hook to
  the family's `configuration.py` under `tensorrt_edgellm/builder/models/`. It
  returns the stages and terminals for the components that were built, or
  `None` when the build cannot run as a graph. `args` is `None` under
  `--graph-only`.
- A new kind of stage implements `IStage` and adds its row, a `RunnerDecl` and
  a factory, to the runner table in
  `cpp/runtime/multiStage/stageFactories.cpp`; see
  `cpp/runtime/multiStage/README.md`.

## Limits

- A cohort is fixed when a run starts; there is no in-flight batching.
- No tensor parallelism.
- Speculative decoding of an Omni model is not supported. The builder refuses
  `--spec-type` for `qwen3_omni_moe`, and `--graph-only` refuses engines built
  with one.
- An `incremental` thinker runs on a runtime session: it cannot be a diffusion
  or bounded sliding-window build, or use a context cache without live
  admission. It refuses a request that selects a LoRA adapter or carries a
  trajectory, and runs a request with guided decoding alone.
- Context-cache reuse and visual-token pruning are off for requests that feed
  the talker.
- The Python server loads the graph only for speech output, built with
  `--streaming`; an Omni deployment's backbone stage runs the server's own
  thinker runtime and closes its session after each request, so text requests
  run between speech requests.
