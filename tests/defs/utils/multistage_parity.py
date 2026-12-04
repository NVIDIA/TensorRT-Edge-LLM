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
"""Parity of multistage_inference with the run a model case already makes.

A text case runs llm_inference, and multistage_inference must give each request
of the same input file on the same engines the same text.

A spoken case runs multistage_inference itself, vocoding each utterance in one
pass. By default it vocodes in windows while the talker runs, so a run in those
windows is compared with the whole-utterance one: the same text, codes and
length, and in every 2 s that either run makes audible, a waveform of the same
shape and level. A run on the streaming graph of the same engines is compared
the same way; a speech-only streaming graph keeps one lane, so a run with its
vocoder on a lane of its own is compared too. Requests of the input file
that say the same messages with different fields, such as another voice,
language or talker sampling, must speak different codes.
"""

import itertools
import json
import math
import operator
import os
import struct
import wave
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

MULTISTAGE_INFERENCE = "multistage_inference"

# Flags of the existing run that multistage_inference reads the same way.
_MIRRORED_FLAGS = ("--inputFile=", "--checkpointDir=", "--batchSize=",
                   "--maxGenerateLength=", "--warmup=")
_EXCERPT_CHARACTERS = 60

_WHOLE_RUN = "the whole-utterance run"
_WINDOWED_RUN = "the windowed run"
_STREAMING_RUN = "the streaming run"
TWO_LANE_RUN = "the two-lane run"
# The default vocoder window: 25 codec frames of 1920 samples at 24 kHz.
_WINDOW_SECONDS = 2
# A 16-bit RMS of about -50 dBFS.
_SILENT_RMS = 100
# A span under a tenth of its utterance's RMS (-20 dB) is silence or breath, whose waveform another
# vocoder window may legitimately reshape.
_QUIET_SHARE = 0.1
# Measured windowed vs whole: correlation >= 0.857, RMS ratio 0.881-1.124.
_MIN_CORRELATION = 0.5
_RMS_RATIO = (0.5, 2)


def command(executable: str,
            existing_command: Sequence[str],
            engine_dir: str,
            output_file: str,
            audio_dir: Optional[str] = None,
            whole_utterance: bool = False) -> List[str]:
    """Run the stage graph in *engine_dir* as *existing_command* ran its engines.

    The input file, checkpoint, batch size, generation cap and warmup are the
    existing run's. The graph names every engine, and a talker finds its own
    tokenizer, so no engine or tokenizer directory is passed. Speech is
    vocoded in the graph's default windows, or in one pass per utterance once
    it is complete when whole_utterance is set -- mirrors multistage_inference's
    own --whole-utterance.
    """
    arguments = [
        executable, f"--config={engine_dir}", f"--outputFile={output_file}"
    ]
    if audio_dir is not None:
        arguments.append(f"--outputAudioDir={audio_dir}")
    if whole_utterance:
        arguments.append("--whole-utterance")
    arguments.extend(argument for argument in existing_command[1:]
                     if argument.startswith(_MIRRORED_FLAGS))
    return arguments


def read_rvq_codes(path: str) -> Tuple[Tuple[int, int], List[int]]:
    """Shape and row-major values of the ``rvq_codes`` tensor of an RVQ dump.

    Raises:
        ValueError: The dump has no readable 2-D ``rvq_codes`` tensor, or it
            is not int32, the type multistage_inference writes.
    """
    try:
        with open(path, "rb") as stream:
            (header_size, ) = struct.unpack("<Q", stream.read(8))
            entry = json.loads(stream.read(header_size))["rvq_codes"]
            data = stream.read()
        dtype, (frames, codes) = entry["dtype"], entry["shape"]
        begin, end = entry["data_offsets"]
        if dtype == "I32":
            values = struct.unpack(f"<{frames * codes}i", data[begin:end])
    except (KeyError, TypeError, ValueError, struct.error) as error:
        raise ValueError(
            f"{path} holds no readable 2-D rvq_codes tensor: {error}"
        ) from error
    if dtype != "I32":
        raise ValueError(f"{path} holds {dtype} rvq_codes, not I32")
    return (frames, codes), list(values)


def read_pcm16(path: str) -> Tuple[int, Tuple[int, ...]]:
    """Sample rate and samples of a 16-bit mono PCM WAV, the form multistage_inference writes.

    Raises:
        ValueError: The file is not a 16-bit mono PCM WAV.
    """
    try:
        with wave.open(path, "rb") as stream:
            channels, width = stream.getnchannels(), stream.getsampwidth()
            rate = stream.getframerate()
            data = stream.readframes(stream.getnframes())
    except EOFError as error:
        raise ValueError(f"{path} ends inside its WAV header") from error
    except wave.Error as error:
        raise ValueError(f"{path} is not a PCM WAV: {error}") from error
    if (channels, width) != (1, 2):
        raise ValueError(f"{path} holds {channels}-channel {8 * width}-bit "
                         "samples, not 16-bit mono")
    return rate, struct.unpack_from(f"<{len(data) // 2}h", data)


def _pair(
    reference: Dict[str, Any],
    candidate: Dict[str, Any],
    reference_name: str,
    candidate_name: str = MULTISTAGE_INFERENCE
) -> Tuple[List[tuple], List[str]]:
    """Responses to the same request, and why the others cannot be compared."""
    expected = {
        response["request_idx"]: response
        for response in reference["responses"]
    }
    expected_order = sorted(response["request_idx"]
                            for response in reference["responses"])
    actual_order = sorted(response["request_idx"]
                          for response in candidate["responses"])
    mismatches = []
    if actual_order != expected_order:
        mismatches.append(f"{candidate_name} answered requests "
                          f"{actual_order}, {reference_name} {expected_order}")
    pairs = []
    for actual in candidate["responses"]:
        index = actual["request_idx"]
        if actual.get("ok") is not True:
            mismatches.append(f"request {index}: {candidate_name} "
                              f"failed: {actual.get('error')}")
        elif index in expected:
            pairs.append((index, expected[index], actual))
    return pairs, mismatches


def _read_both(name: str, read: Callable[[str], Any], reference_dir: str,
               candidate_dir: str, reference_name: str,
               candidate_name: str) -> List[Any]:
    """*read* of file *name* of the reference run, then of the candidate run.

    Raises:
        ValueError: A run wrote no such file, or *read* rejects it.
    """
    contents = []
    for binary, directory in ((reference_name, reference_dir),
                              (candidate_name, candidate_dir)):
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            raise ValueError(f"{binary} wrote no {name}")
        contents.append(read(path))
    return contents


def _rvq_mismatch(index: int, reference_audio_dir: str,
                  candidate_audio_dir: str, reference_name: str,
                  candidate_name: str) -> Optional[str]:
    try:
        (expected_shape, expected), (actual_shape, actual) = _read_both(
            f"rvq_req{index}.safetensors", read_rvq_codes, reference_audio_dir,
            candidate_audio_dir, reference_name, candidate_name)
    except ValueError as error:
        return str(error)
    if expected_shape[1] == actual_shape[1]:
        for position, (left, right) in enumerate(zip(expected, actual)):
            if left != right:
                frame, code = divmod(position, expected_shape[1])
                return (f"RVQ codes differ at frame {frame}, code {code}: "
                        f"{reference_name} {left}, {candidate_name} {right}")
    if actual_shape != expected_shape:
        return (f"RVQ codes of shape {list(actual_shape)}, {reference_name} "
                f"{list(expected_shape)}")
    return None


def _dot(left: Sequence[int], right: Sequence[int]) -> int:
    return sum(map(operator.mul, left, right))


def _rms(samples: Sequence[int]) -> float:
    return math.sqrt(_dot(samples, samples) / len(samples))


def _correlation(left: Sequence[int], right: Sequence[int]) -> float:
    """Pearson correlation of two spans of one length, 0 when either is constant."""
    count = len(left)
    left_sum, right_sum = sum(left), sum(right)
    # Integer sums, scaled by count squared, give a constant span exactly 0.
    covariance = count * _dot(left, right) - left_sum * right_sum
    left_variance = count * _dot(left, left) - left_sum**2
    right_variance = count * _dot(right, right) - right_sum**2
    if not left_variance or not right_variance:
        return 0.0
    return covariance / (math.sqrt(left_variance) * math.sqrt(right_variance))


def _span_mismatches(name: str, rate: int, whole: Sequence[int],
                     samples: Sequence[int], run: str) -> List[str]:
    """2 s spans in which *run*'s *samples* depart from *whole*, a waveform as long."""
    mismatches = []
    span = _WINDOW_SECONDS * rate
    quiet = max(_SILENT_RMS, _QUIET_SHARE * _rms(whole)) if whole else 0
    for start in range(0, len(whole), span):
        expected = whole[start:start + span]
        actual = samples[start:start + span]
        loudness = _rms(expected), _rms(actual)
        if max(loudness) < quiet:
            continue
        where = (f"{run}'s {name} at {start / rate:.2f}-"
                 f"{(start + len(expected)) / rate:.2f} s")
        correlation = _correlation(expected, actual)
        if correlation < _MIN_CORRELATION:
            mismatches.append(
                f"{where} correlates {correlation:.2f} with {_WHOLE_RUN}'s, "
                f"below {_MIN_CORRELATION}")
        # A correlated span varies on both sides, so neither RMS is 0.
        elif not _RMS_RATIO[0] <= loudness[1] / loudness[0] <= _RMS_RATIO[1]:
            mismatches.append(
                f"{where} has {loudness[1] / loudness[0]:.2f} times the RMS "
                f"of {_WHOLE_RUN}'s, outside {list(_RMS_RATIO)}")
    return mismatches


_Response = Dict[str, Any]


def _reply_mismatches(expected: _Response, actual: _Response, index: int,
                      reference_name: str, candidate_name: str) -> List[str]:
    """How *actual* answers request *index* differently from *expected*.

    The text must match character for character, and the generated token count
    where both runs report one.
    """
    mismatches = []
    expected_text = expected.get("output_text", "")
    actual_text = actual.get("output_text", "")
    if actual_text != expected_text:
        # commonprefix compares characters, not path components.
        start = len(os.path.commonprefix([expected_text, actual_text]))
        end = start + _EXCERPT_CHARACTERS
        mismatches.append(
            f"request {index}: output text differs from character "
            f"{start}: {reference_name} {expected_text[start:end]!r}, "
            f"{candidate_name} {actual_text[start:end]!r}")
    count = "generated_token_count"
    if (count in expected and count in actual
            and actual[count] != expected[count]):
        mismatches.append(f"request {index}: {actual[count]} generated "
                          f"tokens, {reference_name} {expected[count]}")
    return mismatches


def _speech_mismatches(whole: Dict[str, Any], whole_audio_dir: str,
                       spoken: Dict[str, Any], audio_dir: str,
                       run: str) -> List[str]:
    """Requests that *run* answers or speaks differently from *whole*."""
    pairs, mismatches = _pair(whole, spoken, _WHOLE_RUN, run)
    crossed_a_seam = False
    for index, reply, actual in pairs:
        mismatches.extend(
            _reply_mismatches(reply, actual, index, _WHOLE_RUN, run))
        problems = [
            _rvq_mismatch(index, whole_audio_dir, audio_dir, _WHOLE_RUN, run)
        ]
        name = f"audio_req{index}.wav"
        try:
            waveforms = _read_both(name, read_pcm16, whole_audio_dir,
                                   audio_dir, _WHOLE_RUN, run)
        except ValueError as error:
            problems.append(str(error))
        else:
            (rate, expected), (_, samples) = waveforms
            crossed_a_seam |= len(expected) > _WINDOW_SECONDS * rate
            if len(samples) != len(expected):
                problems.append(f"{run}'s {name} holds {len(samples)} "
                                f"samples, {_WHOLE_RUN}'s {len(expected)}")
            else:
                problems.extend(
                    _span_mismatches(name, rate, expected, samples, run))
        talker = actual.get("stages", {}).get("talker", {})
        if talker.get("exit_reason") != "eos":
            problems.append(f"{run}'s talker stopped with "
                            f"{talker.get('exit_reason')!r}, not at EOS")
        mismatches.extend(f"request {index}: {problem}" for problem in problems
                          if problem)
    if not crossed_a_seam:
        mismatches.append(
            f"no request is longer than one {_WINDOW_SECONDS} s vocoder "
            "window, so no window seam was compared")
    return mismatches


def windowed_mismatches(whole: Dict[str, Any], whole_audio_dir: str,
                        windowed: Dict[str, Any],
                        windowed_audio_dir: str) -> List[str]:
    """Requests that multistage_inference speaks differently in its default vocoder windows.

    *whole* is the same binary's whole-utterance run of the same input. Each
    request needs its text, RVQ codes and WAV sample count, and a windowed
    talker that stopped at EOS. Both waveforms are cut into 2 s spans, the
    length of a default window, at the WAV's sample rate. A span where both
    runs are quieter than an RMS of 100, or than a tenth of the whole
    utterance's RMS, is skipped as silence or breath; any other needs a
    correlation of at least 0.5, which a constant span never has, and a
    windowed RMS of 0.5 to 2 times the whole one. Some request must be longer
    than one window, or no seam was compared. A missing or unreadable dump or
    WAV is a mismatch.
    """
    return _speech_mismatches(whole, whole_audio_dir, windowed,
                              windowed_audio_dir, _WINDOWED_RUN)


def streaming_mismatches(whole: Dict[str, Any],
                         whole_audio_dir: str,
                         streamed: Dict[str, Any],
                         streamed_audio_dir: str,
                         run_name: str = _STREAMING_RUN) -> List[str]:
    """Requests that multistage_inference answers or speaks differently on a streaming graph.

    *whole* is the whole-utterance run of the same input on the one-shot graph
    of the same engines. The streamed run, named *run_name* in each mismatch,
    is held to what windowed_mismatches holds a windowed run to; its first
    vocoder window is shorter, so its seams fall elsewhere.
    """
    return _speech_mismatches(whole, whole_audio_dir, streamed,
                              streamed_audio_dir, run_name)


def setting_mismatches(requests: Sequence[Dict[str, Any]],
                       audio_dir: str) -> List[str]:
    """Pairs of *requests* that set some field differently yet speak the same codes.

    *requests* are an input file's, spoken into *audio_dir*. Only requests with
    the same messages are compared, so a field each of them sets alike, or one
    neither sets, cannot explain the difference. A missing or unreadable dump is
    left to the comparisons that read it.
    """
    mismatches = []
    for (first,
         left), (second,
                 right) in itertools.combinations(enumerate(requests), 2):
        if left.get("messages") != right.get("messages"):
            continue
        fields = sorted(name for name in set(left) | set(right)
                        if left.get(name) != right.get(name))
        if not fields:
            continue
        try:
            codes = [
                read_rvq_codes(
                    os.path.join(audio_dir, f"rvq_req{index}.safetensors"))
                for index in (first, second)
            ]
        except (OSError, ValueError):
            continue
        if codes[0] == codes[1]:
            mismatches.append(
                f"requests {first} and {second} speak the same RVQ codes "
                f"although they set {', '.join(fields)} differently")
    return mismatches


def text_mismatches(reference: Dict[str, Any], candidate: Dict[str, Any],
                    reference_name: str) -> List[str]:
    """Requests that *candidate* (multistage_inference) answers differently.

    Each request needs the reference's output text, character for character,
    and its generated token count when both binaries report one.
    """
    pairs, mismatches = _pair(reference, candidate, reference_name)
    for index, expected, actual in pairs:
        mismatches.extend(
            _reply_mismatches(expected, actual, index, reference_name,
                              MULTISTAGE_INFERENCE))
    return mismatches
