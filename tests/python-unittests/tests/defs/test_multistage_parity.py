# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Contracts of the multistage_inference runs of model cases and their parity check."""

import collections
import copy
import json
import logging
import math
import os
import random
import shlex
import struct
import wave

import pytest
from conftest import EnvironmentConfig
from defs import config as test_config
from defs import model_test_config
from defs import test_builder_pipeline as pipeline
from defs.utils import command_generation, multistage_parity

_EXECUTABLES = {
    name: f"/build/bin/{name}"
    for name in ("llm_inference", "multistage_inference")
}
_ROUGE = dict(accuracy=dict(required=["rouge1"], max_regression=0.30))
_WER = dict(accuracy=dict(required=["wer"], max_regression=0.30))
# binary is what the case runs when it does not speak.
_Kind = collections.namedtuple("_Kind",
                               "model_id inputs outputs fields binary")
_KINDS = {
    "speech":
    _Kind("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", ["text"], ["audio"], {},
          "multistage_inference"),
    "text":
    _Kind("Qwen/Qwen3-0.6B", ["text"], ["text"], dict(checks=_ROUGE),
          "llm_inference"),
    "transcription":
    _Kind("Qwen/Qwen3-ASR-0.6B", ["text", "audio"], ["text"],
          dict(checks=_WER), "llm_inference"),
    "omni":
    _Kind("Qwen/Qwen3-Omni-30B-A3B-Instruct", ["text", "audio", "image"],
          ["text", "audio"], dict(checks=_ROUGE), "llm_inference"),
}
_ENGINE = dict(max_kv_cache_capacity=4096,
               max_input_len=4096,
               max_batch_size=1)
# RVQ codes of two requests: three and two frames of four codes.
_CODES = [[[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],
          [[13, 14, 15, 16], [17, 18, 19, 20]]]
_STRUCT_FORMATS = {"I32": "i", "U32": "I", "I64": "q"}


def _tone(length, period):
    return [
        round(8000 * math.sin(2 * math.pi * sample / period))
        for sample in range(length)
    ]


_WAVES = [_tone(480, 40), _tone(320, 64)]
# What the stand-in runtimes speak: codec frames of 1920 samples, a few more
# than one 25-frame vocoder window.
_SPOKEN_CODES = [[[request, frame, 0, 0] for frame in range(27 - request)]
                 for request in range(2)]
_SPOKEN_WAVES = [
    _tone(1920 * len(codes), period)
    for codes, period in zip(_SPOKEN_CODES, (40, 64))
]


def _document(kind, input_file, inference=None, **case):
    run = dict(name="run",
               scenario="generate",
               input_file=str(input_file),
               multistage_parity=True,
               **_KINDS[kind].fields)
    run.update(inference or {})
    engine = dict(_ENGINE)
    if "audio" in _KINDS[kind].inputs:
        engine.update(min_time_steps=100, max_time_steps=3000)
    if "image" in _KINDS[kind].inputs:
        engine.update(min_image_tokens=4, max_image_tokens=1024)
    direct = dict(name="direct",
                  mode="direct_builder",
                  platform="l0_e2e_a30",
                  quantized_model_id_or_dir="/models/checkpoint",
                  requirements=dict(min_sm=80, min_gpu_memory_gb=6),
                  engine=engine,
                  inference=[run])
    direct.update(case)
    # A case may only narrow the model's modalities, so an override is the model's too.
    return dict(schema_version=1,
                model_id=_KINDS[kind].model_id,
                inputs=case.get("inputs", _KINDS[kind].inputs),
                outputs=case.get("outputs", _KINDS[kind].outputs),
                cases=[direct])


def _direct_test(kind, input_file, inference=None):
    tests = model_test_config._parse_model_document(
        _document(kind, input_file, inference), "case")
    return next(test for test in tests
                if test.node == model_test_config._DIRECT_NODE)


def _environment(tmp_path):
    return EnvironmentConfig(llm_sdk_dir=".",
                             llm_models_dir=None,
                             edgellm_data_dir=None,
                             onnx_dir=None,
                             engine_dir=str(tmp_path / "engines"),
                             build_dir="/build",
                             test_log_dir=str(tmp_path / "logs"),
                             trt_package_dir=None)


def _write_rvq(path, frames, dtype="I32", shape=None):
    values = [code for frame in frames for code in frame]
    data = struct.pack(f"<{len(values)}{_STRUCT_FORMATS[dtype]}", *values)
    tensor = dict(dtype=dtype,
                  shape=shape or [len(frames), len(frames[0])],
                  data_offsets=[0, len(data)])
    header = json.dumps({"rvq_codes": tensor}).encode()
    with open(path, "wb") as stream:
        stream.write(struct.pack("<Q", len(header)) + header + data)


def _write_wav(path, samples, channels=1, width=2, rate=24000):
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(channels)
        stream.setsampwidth(width)
        stream.setframerate(rate)
        stream.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def _said(text, **fields):
    return dict(messages=[dict(role="assistant", content=text)], **fields)


def _input_file(tmp_path, requests=None):
    path = tmp_path / "requests.json"
    requests = requests or [_said("Hello."), _said("Goodbye.")]
    path.write_text(json.dumps({"requests": requests}))
    return path


def _lanes(engine_dir):
    """The lanes of the streaming graph in *engine_dir*, or 0 for any other graph."""
    graph = os.path.join(engine_dir, "multistage_config.json")
    if not os.path.isfile(graph):
        return 0
    with open(graph, encoding="utf-8") as stream:
        stages = json.load(stream)["stages"]
    if not any("stream_lane" in stage for stage in stages):
        return 0
    return len({stage["stream_lane"] for stage in stages})


class _Binaries:
    """Stand-ins for the builder and both runtimes; each writes what its command names.

    The parity runs are the multistage_inference runs without --wholeUtterance:
    one on the build's graph, and for a spoken case the runs on the graph that
    --graph-only --streaming writes. That graph has a backbone with its stages
    on *lanes* lanes when *talker* is set, and is otherwise a speech-only graph
    on one lane whose vocoder has a short first window if *first_window*.
    *differ* ("codes" or "text") is what the first gets wrong for request 1,
    *streamed* what each streaming run gets wrong for it, and *windowed* ("tail")
    what the first gets wrong for request 0: the last codec frame of the WAV.
    *skip_dump* and *skip_wav* leave request 1's
    RVQ dump or WAV out of the first. *talker* builds an Omni talker engine, so
    the runs speak. *alike* speaks every request as request 0, as a runtime that
    ignored what set them apart would. *gains* scales request 0's samples in
    the first and in each streaming run. *graphs* records the lanes of the
    streaming graph each multistage_inference run found, 0 for none.
    """

    def __init__(self,
                 differ=None,
                 skip_dump=False,
                 talker=False,
                 skip_wav=False,
                 windowed=None,
                 streamed=None,
                 lanes=3,
                 first_window=True,
                 alike=False,
                 gains=(1.0, 1.0)):
        self.differ = differ
        self.skip_dump = skip_dump
        self.talker = talker
        self.skip_wav = skip_wav
        self.windowed = windowed
        self.streamed = streamed
        self.lanes = lanes
        self.first_window = first_window
        self.alike = alike
        self.gains = gains
        self.commands = []
        self.graphs = []

    def _streaming_stages(self):
        if self.talker:
            return [
                dict(id=f"stage{index}",
                     runner=runner,
                     stream_lane=index % self.lanes)
                for index, runner in enumerate(("llm.backbone",
                                                "qwen3_omni.talker",
                                                "qwen3_omni.code2wav"))
            ]
        window = dict(first_chunk_frames=10) if self.first_window else {}
        return [
            dict(id="talker", runner="qwen3_omni.talker", stream_lane=0),
            dict(id="code2wav",
                 runner="qwen3_omni.code2wav",
                 stream_lane=0,
                 config=window),
        ]

    def __call__(self, command, name, timeout, env_config, test_logger):
        self.commands.append(command)
        binary = os.path.basename(command[0])
        if binary not in _EXECUTABLES:
            engine_dir = command[command.index("--engine-dir") + 1]
            os.makedirs(engine_dir, exist_ok=True)
            if "--graph-only" in command:
                stages = (self._streaming_stages()
                          if "--streaming" in command else
                          [dict(id=f"stage{index}") for index in range(3)])
                with open(os.path.join(engine_dir, "multistage_config.json"),
                          "w",
                          encoding="utf-8") as stream:
                    json.dump(dict(stages=stages), stream)
            elif self.talker:
                talker = os.path.join(engine_dir, "talker")
                os.makedirs(talker, exist_ok=True)
                open(os.path.join(talker, "llm.engine"), "wb").close()
            return {"success": True, "output": ""}
        flags = dict(
            argument.split("=", 1) for argument in command[1:]
            if "=" in argument)
        with open(flags["--inputFile"], encoding="utf-8") as stream:
            count = len(json.load(stream)["requests"])
        lanes = _lanes(flags["--config"]) if "--config" in flags else 0
        streams = lanes > 0
        if binary == "multistage_inference":
            self.graphs.append(lanes)
        parity = (binary == "multistage_inference"
                  and "--wholeUtterance" not in command and not streams)
        error = self.streamed if streams else self.differ if parity else None
        audio_dir = flags.get("--outputAudioDir")
        responses = []
        for index in range(count):
            spoken = 0 if self.alike else index
            frames = copy.deepcopy(_SPOKEN_CODES[spoken])
            text = f"answer {index}"
            if index == 1 and error == "codes":
                frames[1][2] += 1
            if index == 1 and error == "text":
                text += "!"
            if audio_dir:
                os.makedirs(audio_dir, exist_ok=True)
                samples = list(_SPOKEN_WAVES[spoken])
                if index == 0 and (parity or streams):
                    gain = self.gains[1 if streams else 0]
                    samples = [round(sample * gain) for sample in samples]
                if parity and index == 0 and self.windowed == "tail":
                    del samples[-1920:]
                if not (parity and self.skip_wav and index == 1):
                    _write_wav(
                        os.path.join(audio_dir, f"audio_req{index}.wav"),
                        samples)
                if not (parity and self.skip_dump and index == 1):
                    _write_rvq(
                        os.path.join(audio_dir, f"rvq_req{index}.safetensors"),
                        frames)
            responses.append(
                dict(request_idx=index,
                     output_text=text,
                     generated_token_count=3,
                     audio_samples=1920 * len(frames),
                     ok=True,
                     stages=dict(talker=dict(exit_reason="eos"))))
        with open(flags["--outputFile"], "w", encoding="utf-8") as stream:
            json.dump({"responses": responses}, stream)
        return {"success": True, "output": ""}


def _run_case(tmp_path,
              monkeypatch,
              kind,
              binaries,
              inference=None,
              requests=None):
    monkeypatch.setattr(pipeline, "_run", binaries)
    monkeypatch.setattr(pipeline, "_assert_component_engines",
                        lambda *args: None)
    monkeypatch.setattr(pipeline, "check_accuracy_with_dataset",
                        lambda *args: {})
    monkeypatch.setattr(pipeline, "check_declared_metrics", lambda *args: None)
    test_param = _direct_test(kind, _input_file(tmp_path, requests), inference)
    pipeline._build_and_run(test_param,
                            _EXECUTABLES,
                            logging.getLogger(__name__),
                            _environment(tmp_path),
                            weightless_engine=False)


@pytest.mark.parametrize("kind, talker", [
    pytest.param("speech", False, id="speech"),
    pytest.param("text", False, id="text"),
    pytest.param("transcription", False, id="transcription"),
    pytest.param("omni", True, id="omni"),
    pytest.param("omni", False, id="omni-without-talker"),
])
def test_a_parity_case_runs_multistage_inference_on_its_engines(
        kind, talker, tmp_path, monkeypatch):
    """A spoken case runs multistage_inference whole-utterance, then windowed, then on the streaming graph of its engines and, when that graph keeps one lane, with its vocoder on a lane of its own, each into its own directory; any other case runs it once after its binary."""
    binaries = _Binaries(talker=talker)
    _run_case(tmp_path, monkeypatch, kind, binaries)
    build = binaries.commands[0]
    existing, *runs = [
        command for command in binaries.commands
        if os.path.basename(command[0]) in _EXECUTABLES
    ]
    speaks = kind == "speech" or talker
    assert os.path.basename(existing[0]) == ("multistage_inference" if speaks
                                             else _KINDS[kind].binary)
    engines = f"--config={build[build.index('--engine-dir') + 1]}"
    # The lanes of the streaming graph each multistage_inference run found, 0 for none: a
    # speech-only graph keeps one lane, which the last run moves the vocoder off.
    graphs = {
        "speech": [0, 0, 1, 2],
        "omni": [0, 0, 3]
    }.get(kind) if speaks else [0]
    assert binaries.graphs == graphs
    assert len(runs) == (len(graphs) - 1 if speaks else 1)
    assert all(run[0] == _EXECUTABLES["multistage_inference"] for run in runs)
    assert all(engines in run for run in runs)
    assert (engines in existing) == speaks
    audio_dirs = [
        next((argument
              for argument in run if argument.startswith("--outputAudioDir=")),
             None) for run in (existing, *runs)
    ]
    whole = ["--wholeUtterance" in run for run in (existing, *runs)]
    if speaks:
        assert whole == [True] + [False] * len(runs)
        assert None not in audio_dirs and len(set(audio_dirs)) == len(whole)
    else:
        assert (whole, audio_dirs) == ([False, False], [None, None])


def test_a_case_without_parity_runs_only_the_existing_binary(
        tmp_path, monkeypatch):
    """A case that sets multistage_parity to false runs only the existing binary."""
    binaries = _Binaries()
    _run_case(tmp_path,
              monkeypatch,
              "text",
              binaries,
              inference={"multistage_parity": False})
    assert [os.path.basename(command[0])
            for command in binaries.commands[1:]] == ["llm_inference"]


@pytest.mark.parametrize("kind, differ, windowed", [
    ("speech", "codes", None),
    ("text", "text", None),
    ("speech", None, "tail"),
    ("omni", None, "tail"),
    ("speech", "codes", "tail"),
])
def test_a_parity_case_fails_when_multistage_inference_differs(
        kind, differ, windowed, tmp_path, monkeypatch):
    """A request the parity run answers or speaks differently fails the case, which lists every such request and names the output files of both runs."""
    binaries = _Binaries(differ=differ,
                         windowed=windowed,
                         talker=kind == "omni")
    with pytest.raises(pytest.fail.Exception) as failure:
        _run_case(tmp_path, monkeypatch, kind, binaries)
    message = str(failure.value)
    # differ breaks request 1, windowed request 0.
    assert ("\nrequest 1: " in message) == (differ is not None)
    assert ("\nrequest 0: " in message) == (windowed is not None)
    for command in binaries.commands[1:]:
        if os.path.basename(command[0]) in _EXECUTABLES:
            output = next(argument for argument in command
                          if argument.startswith("--outputFile="))
            assert output.split("=", 1)[1] in message


@pytest.mark.parametrize("kind, streamed, problems", [
    pytest.param("speech",
                 "codes", [
                     "request 1: RVQ codes differ at frame 1, code 2: the "
                     f"whole-utterance run 0, {run} 1"
                     for run in ("the streaming run", "the two-lane run")
                 ],
                 id="codes"),
    pytest.param("omni",
                 "text", [
                     "request 1: output text differs from character 8: the "
                     "whole-utterance run '', the streaming run '!'"
                 ],
                 id="text"),
])
def test_a_spoken_case_fails_when_its_streaming_run_differs(
        kind, streamed, problems, tmp_path, monkeypatch):
    """A request a streaming graph answers or speaks differently from the whole-utterance run fails the case, which names each run and its output: the streaming graph's, and for a speech-only one the run with its vocoder on a lane of its own."""
    binaries = _Binaries(streamed=streamed, talker=kind == "omni")
    with pytest.raises(pytest.fail.Exception) as failure:
        _run_case(tmp_path, monkeypatch, kind, binaries)
    message = str(failure.value)
    assert message.splitlines()[1:] == problems
    assert "-multistage-streaming.json" in message.splitlines()[0]
    assert ("-multistage-two-lane.json"
            in message.splitlines()[0]) == (kind == "speech")


def test_the_streaming_run_is_held_to_the_whole_utterance_run(
        tmp_path, monkeypatch):
    """Each streaming run's waveform is held to the whole-utterance run's, not to the windowed run's, whose own drift would widen its bounds."""
    binaries = _Binaries(gains=(1.9, 1.9 * 1.9))
    with pytest.raises(pytest.fail.Exception) as failure:
        _run_case(tmp_path, monkeypatch, "speech", binaries)
    assert str(failure.value).splitlines()[1:] == [
        f"request 0: {run}'s audio_req0.wav at {span} s has 3.61 "
        "times the RMS of the whole-utterance run's, outside [0.5, 2]"
        for run in ("the streaming run", "the two-lane run")
        for span in ("0.00-2.00", "2.00-2.16")
    ]


def test_a_spoken_case_needs_requests_set_apart_to_speak_differently(
        tmp_path, monkeypatch):
    """A spoken case fails when two of its requests say the same messages with different fields and speak the same codes."""
    with pytest.raises(pytest.fail.Exception) as failure:
        _run_case(
            tmp_path,
            monkeypatch,
            "speech",
            _Binaries(alike=True),
            requests=[_said("Hello."),
                      _said("Hello.", speaker="serena")])
    assert str(failure.value).splitlines()[1:] == [
        "requests 0 and 1 speak the same RVQ codes although they set speaker "
        "differently"
    ]


@pytest.mark.parametrize("requests, dumped, expected", [
    pytest.param([_said("Hi."), _said("Hi.", speaker="serena")], [0, 1], [],
                 id="another-voice-speaks-differently"),
    pytest.param(
        [_said("Hi."),
         _said("Hi.", language="english", instruct="Whisper.")], [0, 0], [
             "requests 0 and 1 speak the same RVQ codes although they set "
             "instruct, language differently"
         ],
        id="every-field-named"),
    pytest.param(
        [_said("Hi.", language="english"),
         _said("Hi.", language="english")], [0, 0], [],
        id="same-fields"),
    pytest.param([_said("Hi."), _said("Bye.", speaker="serena")], [0, 0], [],
                 id="other-messages"),
    pytest.param([_said("Hi."), _said("Hi.", speaker="serena")], [0], [],
                 id="dump-missing"),
])
def test_requests_set_apart_must_speak_different_codes(requests, dumped,
                                                       expected, tmp_path):
    """Two requests with the same messages that set some field differently must speak different RVQ codes; requests with other messages or the same fields are not compared, and a missing dump is left to the checks that read it."""
    for index, spoken in enumerate(dumped):
        _write_rvq(tmp_path / f"rvq_req{index}.safetensors", _CODES[spoken])
    assert multistage_parity.setting_mismatches(requests,
                                                str(tmp_path)) == expected


def test_a_streaming_graph_on_one_lane_fails_the_case(tmp_path, monkeypatch):
    """A spoken case with a backbone whose --graph-only --streaming graph keeps every stage on one lane fails instead of comparing a run that cannot stream."""
    binaries = _Binaries(talker=True, lanes=1)
    with pytest.raises(pytest.fail.Exception, match="graph on one lane"):
        _run_case(tmp_path, monkeypatch, "omni", binaries)


def test_a_speech_only_streaming_graph_without_a_first_window_fails_the_case(
        tmp_path, monkeypatch):
    """A speech-only case whose --graph-only --streaming graph gives its vocoder no short first window fails, since that window is what the streaming form changes."""
    binaries = _Binaries(first_window=False)
    with pytest.raises(pytest.fail.Exception,
                       match="without a short first vocoder window"):
        _run_case(tmp_path, monkeypatch, "speech", binaries)


@pytest.mark.parametrize("kind, binaries, problem", [
    pytest.param("speech",
                 dict(skip_dump=True),
                 "request 1: the windowed run wrote no rvq_req1.safetensors",
                 id="dump"),
    pytest.param("omni",
                 dict(talker=True, skip_wav=True),
                 "request 1: the windowed run wrote no audio_req1.wav",
                 id="omni-waveform"),
])
def test_a_stale_file_cannot_stand_in_for_a_missing_one(
        kind, binaries, problem, tmp_path, monkeypatch):
    """A dump or WAV of an earlier run cannot stand in for one the windowed run did not write."""
    test_param = _direct_test(kind, _input_file(tmp_path))
    stale = tmp_path / "logs" / f"{test_param.runtime_id}-multistage-windowed"
    stale.mkdir(parents=True)
    for index, frames in enumerate(_SPOKEN_CODES):
        _write_rvq(stale / f"rvq_req{index}.safetensors", frames)
        _write_wav(stale / f"audio_req{index}.wav", _SPOKEN_WAVES[index])
    with pytest.raises(pytest.fail.Exception, match=problem):
        _run_case(tmp_path, monkeypatch, kind, _Binaries(**binaries))


_MIRRORED = {
    "speech": ["--inputFile=/inputs/case.json", "--checkpointDir=/checkpoint"],
    "text": [
        "--inputFile=/inputs/case.json", "--checkpointDir=/checkpoint",
        "--batchSize=2", "--maxGenerateLength=64", "--warmup=1"
    ],
}
_MIRRORED["transcription"] = _MIRRORED["text"]
_MIRRORED["omni"] = _MIRRORED["text"]
# Flags the stage graph or the parity run supplies, or that only the existing run needs.
_NOT_MIRRORED = {
    "--config", "--engineDir", "--multimodalEngineDir", "--outputFile",
    "--outputAudioDir", "--dumpProfile", "--wholeUtterance"
}


@pytest.mark.parametrize("kind", ["speech", "text", "transcription", "omni"])
def test_the_parity_run_repeats_the_flags_of_the_existing_run(kind, tmp_path):
    """The parity run repeats the existing run's input, checkpoint, batch size, generation cap and warmup flags, adds none, and every other flag is one it supplies or does not need."""
    test_param = _direct_test(kind, _input_file(tmp_path))
    config = test_config.TestConfig.from_param_string(
        test_param,
        test_config.infer_checkpoint_export_model_type(test_param),
        test_config.TaskType.CHECKPOINT_BUILD,
        _environment(tmp_path),
        validate_environment=False)
    config.batch_size, config.output_seq_len, config.warmup = 2, 64, 1
    engines = tmp_path / "built"
    if kind == "omni":
        (engines / "talker").mkdir(parents=True)
        (engines / "talker" / "llm.engine").touch()
    existing = pipeline._runtime_command(config, "/checkpoint", str(engines),
                                         _EXECUTABLES, "/inputs/case.json")
    audio_dir = "/logs/case" if kind in ("speech", "omni") else None
    parity = multistage_parity.command(_EXECUTABLES["multistage_inference"],
                                       existing, str(engines),
                                       "/logs/case.json", audio_dir)
    expected = [f"--config={engines}", "--outputFile=/logs/case.json"]
    if audio_dir:
        expected.append(f"--outputAudioDir={audio_dir}")
    assert parity[0] == _EXECUTABLES["multistage_inference"]
    assert sorted(parity[1:]) == sorted(expected + _MIRRORED[kind])
    names = {argument.split("=", 1)[0] for argument in existing[1:]}
    mirrored = {flag.rstrip("=") for flag in multistage_parity._MIRRORED_FLAGS}
    assert names <= mirrored | _NOT_MIRRORED


@pytest.mark.parametrize("inference, case", [
    pytest.param({"multistage_parity": "yes"}, {}, id="not-a-boolean"),
    pytest.param({}, {
        "mode": "onnx",
        "platform": "l0_e2e_b100"
    }, id="onnx"),
    pytest.param({"scenario": "few_layer"}, {}, id="few-layer"),
    pytest.param({}, {"outputs": ["action"]}, id="vla"),
    pytest.param({}, {"spec_decode_config": "mtp"}, id="speculative"),
    pytest.param({}, {"engine": dict(_ENGINE, tp_size=2)},
                 id="tensor-parallel"),
])
def test_parity_is_refused_where_it_cannot_run(inference, case, tmp_path):
    """multistage_parity must be a boolean, on a case whose run it can repeat and compare."""
    document = _document("speech", tmp_path / "requests.json", inference,
                         **case)
    with pytest.raises(ValueError, match="multistage_parity"):
        model_test_config._parse_model_document(document, "case")


def test_an_onnx_tts_case_writes_the_graph_of_its_engines_then_runs_it(
        tmp_path, monkeypatch):
    """An ONNX TTS case writes the stage graph into its engine directory, then runs multistage_inference on it whole-utterance with the exported tokenizer."""
    config = test_config.TestConfig.from_param_string(
        "Qwen3-TTS-12Hz-0.6B-CustomVoice-fp16-mxsl4096-mxbs1-mxil4096-"
        "tts_basic",
        test_config.ModelType.TTS,
        test_config.TaskType.INFERENCE,
        _environment(tmp_path),
        validate_environment=False)
    for name, path in (("get_torch_model_dir", "/checkpoint"),
                       ("get_tts_tokenizer_dir", "/tokenizer"),
                       ("get_test_case_file", "/inputs/case.json")):
        monkeypatch.setattr(config, name, lambda path=path: path)
    commands = command_generation.generate_inference_commands(
        config, _EXECUTABLES)
    assert command_generation.generate_e2e_bench_commands(
        config, _EXECUTABLES) == commands
    (graph, _), (run, _) = commands
    engines = config.get_llm_engine_dir()
    assert graph[:2] == ["bash", "-c"]
    assert shlex.split(graph[2])[-5:] == [
        "-m", "tensorrt_edgellm.builder", "--model-dir=/checkpoint",
        f"--engine-dir={engines}", "--graph-only"
    ]
    assert run[0] == _EXECUTABLES["multistage_inference"]
    assert {
        f"--config={engines}", "--tokenizerDir=/tokenizer",
        "--inputFile=/inputs/case.json",
        f"--outputAudioDir={config.get_output_audio_dir()}", "--wholeUtterance"
    } <= set(run)


# A WAV rate other than the vocoder's 24 kHz, so 2 s is read from the file.
_RATE = 8000
_WINDOW = 2 * _RATE


def _square(length, half_period, amplitude=8000):
    """A square wave; two of different power-of-2 half periods do not correlate."""
    return [
        amplitude if sample // half_period % 2 == 0 else -amplitude
        for sample in range(length)
    ]


def _utterance():
    """3.5 windows of sound, each 2 s span uncorrelated with the others."""
    return [
        _square(_WINDOW, 1),
        _square(_WINDOW, 2),
        _square(_WINDOW, 4),
        _square(_WINDOW // 2, 8)
    ]


def _noise(span):
    """Noise at *span*'s level, of its sign at exactly half the samples, so uncorrelated."""
    signs = [1, -1] * (len(span) // 2)
    random.Random(0).shuffle(signs)
    return [sample * sign for sample, sign in zip(span, signs)]


def _distorted(span):
    """*span* at 0.86 of its level plus 0.54 of another: 56% RMS off, correlation 0.85."""
    return [
        round(0.86 * sample) + other
        for sample, other in zip(span, _square(len(span), 16, 4320))
    ]


def _windowed_mismatches(tmp_path, whole, windowed, damage=None):
    """windowed_mismatches of runs that speak request 0 as *whole* and *windowed*.

    Both speak request 1 the same, half a window long; *damage* gets the
    windowed run's directory and responses.
    """
    runs = []
    for name, spans in (("whole", whole), ("windowed", windowed)):
        (tmp_path / name).mkdir()
        waveforms = [[sample for span in spans for sample in span],
                     _square(_WINDOW // 2, 16)]
        for index, samples in enumerate(waveforms):
            _write_wav(tmp_path / name / f"audio_req{index}.wav",
                       samples,
                       rate=_RATE)
            _write_rvq(tmp_path / name / f"rvq_req{index}.safetensors",
                       _CODES[index])
        runs.append({
            "responses": [
                dict(request_idx=index,
                     ok=True,
                     stages=dict(talker=dict(exit_reason="eos")))
                for index in range(len(waveforms))
            ]
        })
    if damage:
        damage(tmp_path / "windowed", runs[1]["responses"])
    return multistage_parity.windowed_mismatches(runs[0],
                                                 str(tmp_path / "whole"),
                                                 runs[1],
                                                 str(tmp_path / "windowed"))


_AT = "request 0: the windowed run's audio_req0.wav at {} s "
_UNCORRELATED = _AT + "correlates {} with the whole-utterance run's, below 0.5"
_LEVEL = (_AT + "has {} times the RMS of the whole-utterance run's, "
          "outside [0.5, 2]")


@pytest.mark.parametrize("edit_whole, edit_windowed, expected", [
    pytest.param(None, None, [], id="identical"),
    pytest.param(None,
                 lambda spans: [_distorted(span) for span in spans], [],
                 id="off-by-56-percent-in-shape"),
    pytest.param(None,
                 lambda spans: spans[:3], [
                     "request 0: the windowed run's audio_req0.wav holds "
                     "48000 samples, the whole-utterance run's 56000"
                 ],
                 id="tail-dropped"),
    pytest.param(None,
                 lambda spans: spans[:2] + spans[1:], [
                     "request 0: the windowed run's audio_req0.wav holds "
                     "72000 samples, the whole-utterance run's 56000"
                 ],
                 id="window-repeated"),
    pytest.param(None,
                 lambda spans: [spans[0], [0] * _WINDOW] + spans[2:],
                 [_UNCORRELATED.format("2.00-4.00", "0.00")],
                 id="zeroed"),
    pytest.param(None,
                 lambda spans: [spans[0], spans[2], spans[1], spans[3]], [
                     _UNCORRELATED.format("2.00-4.00", "0.00"),
                     _UNCORRELATED.format("4.00-6.00", "0.00")
                 ],
                 id="swapped-with-the-next"),
    pytest.param(None,
                 lambda spans: spans[:3] + [_noise(spans[3])],
                 [_UNCORRELATED.format("6.00-7.00", "0.00")],
                 id="noise-in-the-tail"),
    pytest.param(None,
                 lambda spans: [[-sample for sample in spans[0]]] + spans[1:],
                 [_UNCORRELATED.format("0.00-2.00", "-1.00")],
                 id="negated"),
    pytest.param(lambda spans: [spans[0], _square(_WINDOW, 2, 90)] + spans[2:],
                 lambda spans: [spans[0], _square(_WINDOW, 4, 90)] + spans[2:],
                 [],
                 id="quiet-in-both-runs"),
    pytest.param(
        lambda spans: spans[:3] + [_square(_WINDOW // 8, 8, 400)],
        lambda spans: spans[:3] + [_noise(_square(_WINDOW // 8, 8, 400))], [],
        id="breath-under-a-tenth-of-the-utterance"),
    pytest.param(lambda spans: [spans[0], [0] * _WINDOW] + spans[2:],
                 None, [_UNCORRELATED.format("2.00-4.00", "0.00")],
                 id="silent-in-the-whole-run-only"),
    pytest.param(
        None,
        lambda spans: [spans[0], _square(_WINDOW, 2, 2400)] + spans[2:],
        [_LEVEL.format("2.00-4.00", "0.30")],
        id="quieter"),
    pytest.param(
        None,
        lambda spans: [spans[0], _square(_WINDOW, 2, 24000)] + spans[2:],
        [_LEVEL.format("2.00-4.00", "3.00")],
        id="louder"),
    pytest.param(
        lambda spans: spans[:1],
        lambda spans: spans[:1], [
            "no request is longer than one 2 s vocoder window, so no window "
            "seam was compared"
        ],
        id="one-window-long"),
])
def test_a_windowed_waveform_keeps_the_shape_and_level_of_the_whole_one(
        edit_whole, edit_windowed, expected, tmp_path):
    """A windowed waveform needs the whole one's length and, in every 2 s span either run makes audible, its shape and level.

    A failing span is named by its time and its correlation or RMS ratio. A
    span quiet in both runs, by an RMS of 100 or a tenth of the utterance's, is
    skipped, and a distortion that keeps the shape,
    56% of the RMS like the worst measured window, passes. Some request must
    be longer than one window.
    """
    whole = (edit_whole or list)(_utterance())
    windowed = (edit_windowed or list)(_utterance())
    assert _windowed_mismatches(tmp_path, whole, windowed) == expected


def _remove_request_1(directory, responses):
    for name in ("rvq_req1.safetensors", "audio_req1.wav"):
        (directory / name).unlink()


@pytest.mark.parametrize("damage, expected", [
    pytest.param(lambda directory, responses: _write_rvq(
        directory / "rvq_req1.safetensors", [_CODES[1][0], [17, 18, 99, 20]]),
                 [
                     "request 1: RVQ codes differ at frame 1, code 2: "
                     "the whole-utterance run 19, the windowed run 99"
                 ],
                 id="codes"),
    pytest.param(lambda directory, responses: responses[1].update(stages=dict(
        talker=dict(exit_reason="max_length"))), [
            "request 1: the windowed run's talker stopped with 'max_length', "
            "not at EOS"
        ],
                 id="talker-ran-on"),
    pytest.param(
        lambda directory, responses: responses[1].update(
            ok=False, error="stage 'vocoder': no memory"),
        ["request 1: the windowed run failed: stage 'vocoder': "
         "no memory"],
        id="failed"),
    pytest.param(lambda directory, responses: responses.pop(), [
        "the windowed run answered requests [0], the whole-utterance run "
        "[0, 1]"
    ],
                 id="unanswered"),
    pytest.param(_remove_request_1, [
        "request 1: the windowed run wrote no rvq_req1.safetensors",
        "request 1: the windowed run wrote no audio_req1.wav"
    ],
                 id="no-files"),
])
def test_a_windowed_run_needs_the_codes_and_eos_stop_of_the_whole_one(
        damage, expected, tmp_path):
    """The windowed run answers every request, with the whole run's RVQ codes, both files and a talker stopped at EOS."""
    assert _windowed_mismatches(tmp_path, _utterance(), _utterance(),
                                damage) == expected


def _truncate(path):
    with open(path, "r+b") as stream:
        stream.truncate(os.path.getsize(path) - 4)


def _write_float_wav(path, samples):
    data = struct.pack(f"<{len(samples)}f", *samples)
    # IEEE float format, mono, 24 kHz, 32 bits per sample.
    fmt = struct.pack("<HHIIHH", 3, 1, 24000, 96000, 4, 32)
    path.write_bytes(b"RIFF" + struct.pack("<I", 20 + len(fmt) + len(data)) +
                     b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt +
                     b"data" + struct.pack("<I", len(data)) + data)


def _damaged_windowed_run(tmp_path, damage):
    """windowed_mismatches of two identical runs once *damage* has the windowed run's directory."""
    return _windowed_mismatches(tmp_path, _utterance(), _utterance(),
                                lambda directory, responses: damage(directory))


@pytest.mark.parametrize("frames, shape", [
    pytest.param(_CODES[0] + [[0, 0, 0, 0]], [4, 4], id="extra-frame"),
    pytest.param([frame[:3] for frame in _CODES[0]], [3, 3],
                 id="fewer-codes-per-frame"),
])
def test_codes_that_agree_as_far_as_they_go_still_need_the_same_shape(
        frames, shape, tmp_path):
    """A windowed dump of another shape fails even when every code the two dumps share agrees."""
    assert _damaged_windowed_run(
        tmp_path, lambda directory: _write_rvq(
            directory / "rvq_req0.safetensors", frames)) == [
                f"request 0: RVQ codes of shape {shape}, the whole-utterance "
                "run [3, 4]"
            ]


@pytest.mark.parametrize("dtype", ["U32", "I64"])
def test_codes_of_another_type_are_a_mismatch(dtype, tmp_path):
    """Windowed RVQ codes stored as another type fail and name that type, also when their bytes are the same."""

    def retype(directory):
        for index, frames in enumerate(_CODES):
            _write_rvq(directory / f"rvq_req{index}.safetensors", frames,
                       dtype)

    mismatches = _damaged_windowed_run(tmp_path, retype)
    assert [mismatch.split(": ")[0]
            for mismatch in mismatches] == ["request 0", "request 1"]
    assert all(
        mismatch.endswith(f"holds {dtype} rvq_codes, not I32")
        for mismatch in mismatches)


@pytest.mark.parametrize("corrupt", [
    pytest.param(_truncate, id="truncated"),
    pytest.param(lambda path: _write_rvq(path, _CODES[0], shape=[1, 3, 4]),
                 id="three-dimensional"),
])
def test_an_unreadable_dump_is_a_mismatch(corrupt, tmp_path):
    """A windowed RVQ dump that is truncated or not 2-D fails its request instead of raising."""
    dump = tmp_path / "windowed" / "rvq_req0.safetensors"
    mismatches = _damaged_windowed_run(tmp_path,
                                       lambda directory: corrupt(dump))
    assert len(mismatches) == 1
    assert mismatches[0].startswith(
        f"request 0: {dump} holds no readable 2-D rvq_codes tensor: ")


def test_a_dump_the_existing_run_did_not_write_is_a_mismatch(tmp_path):
    """A request whose whole-utterance run wrote no RVQ dump fails instead of raising."""
    assert _damaged_windowed_run(
        tmp_path, lambda directory:
        (directory.parent / "whole" / "rvq_req1.safetensors").unlink()) == [
            "request 1: the whole-utterance run wrote no rvq_req1.safetensors"
        ]


@pytest.mark.parametrize("corrupt, problem", [
    pytest.param(lambda wav: wav.write_bytes(b""),
                 "{wav} ends inside its WAV header",
                 id="empty"),
    pytest.param(lambda wav: _write_float_wav(
        wav, [sample / 32768 for sample in _WAVES[0]]),
                 "{wav} is not a PCM WAV: unknown format: 3",
                 id="float-samples"),
    pytest.param(lambda wav: _write_wav(wav, _WAVES[0], channels=2),
                 "{wav} holds 2-channel 16-bit samples, not 16-bit mono",
                 id="stereo"),
    pytest.param(lambda wav: _write_wav(wav, _WAVES[0], width=1),
                 "{wav} holds 1-channel 8-bit samples, not 16-bit mono",
                 id="eight-bit"),
])
def test_an_unreadable_waveform_is_a_mismatch(corrupt, problem, tmp_path):
    """A windowed WAV that is unreadable or not 16-bit mono fails its request instead of raising."""
    # Request 1 crosses no seam, so request 0 still does.
    wav = tmp_path / "windowed" / "audio_req1.wav"
    mismatches = _damaged_windowed_run(tmp_path,
                                       lambda directory: corrupt(wav))
    assert mismatches == [f"request 1: {problem.format(wav=wav)}"]


def _text_run(texts):
    return {
        "responses": [
            dict(request_idx=index,
                 output_text=text,
                 generated_token_count=5,
                 ok=True) for index, text in enumerate(texts)
        ]
    }


def test_a_failed_request_reports_its_error_instead_of_a_comparison():
    """A request multistage_inference failed is reported with its error, not compared."""
    reference, candidate = _text_run(["a", "b"]), _text_run(["", "b"])
    candidate["responses"][0].update(ok=False, error="stage 'llm': no memory")
    mismatches = multistage_parity.text_mismatches(reference, candidate,
                                                   "llm_inference")
    assert mismatches == [
        "request 0: multistage_inference failed: stage 'llm': no memory"
    ]


def test_every_request_must_be_answered():
    """multistage_inference must answer exactly the requests the existing binary answered."""
    reference, candidate = _text_run(["a", "b", "c"]), _text_run(["a", "b"])
    mismatches = multistage_parity.text_mismatches(reference, candidate,
                                                   "llm_inference")
    assert mismatches == [
        "multistage_inference answered requests [0, 1], "
        "llm_inference [0, 1, 2]"
    ]


@pytest.mark.parametrize("actual, start", [
    pytest.param("The answer is 42. ", 17, id="trailing-space"),
    pytest.param("The answer is", 13, id="truncated"),
    pytest.param("The answer is 43.", 15, id="changed-character"),
])
def test_output_text_must_match_character_for_character(actual, start):
    """Text that differs anywhere, whitespace and truncation included, fails and names where."""
    expected = "The answer is 42."
    mismatches = multistage_parity.text_mismatches(_text_run([expected]),
                                                   _text_run([actual]),
                                                   "llm_inference")
    assert mismatches == [
        f"request 0: output text differs from character {start}: "
        f"llm_inference {expected[start:]!r}, "
        f"multistage_inference {actual[start:]!r}"
    ]


def test_token_counts_are_compared_where_both_binaries_report_them():
    """Token counts are compared only when both binaries report one."""
    reference, candidate = _text_run(["a", "b"]), _text_run(["a", "b"])
    candidate["responses"][0]["generated_token_count"] = 6
    del reference["responses"][1]["generated_token_count"]
    mismatches = multistage_parity.text_mismatches(reference, candidate,
                                                   "llm_inference")
    assert mismatches == ["request 0: 6 generated tokens, llm_inference 5"]
