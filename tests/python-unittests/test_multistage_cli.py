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
"""Settings llm_inference and multistage_inference refuse rather than run without."""

import json
import os
import subprocess
from types import SimpleNamespace

import pytest

from tensorrt_edgellm.builder.core import contracts
from tensorrt_edgellm.builder.core.artifacts import multistage


def _built(executable_files, name):
    """A built binary; without one, a local run skips and CI fails."""
    binary = executable_files[name]
    if not os.path.isfile(binary):
        reason = f"{binary} is not built"
        if os.environ.get("CI"):
            pytest.fail(reason)
        pytest.skip(reason)
    return binary


def _run(*command):
    return subprocess.run(command,
                          capture_output=True,
                          text=True,
                          timeout=120,
                          check=False)


@pytest.mark.parametrize("flag", [
    "--enable-audio-output", "--talker-engine-dir=talker",
    "--code2wav-engine-dir=code2wav", "--output-audio-dir=audio",
    "--enable-thinker-talker-streaming", "--cp-spec-verify-size=3"
])
def test_llm_inference_sends_each_speech_flag_to_multistage_inference(
        executable_files, tmp_path, flag):
    """llm_inference refuses each speech flag and names multistage_inference, which runs speech."""
    binary = _built(executable_files, "llm_inference")
    result = _run(binary, flag, f"--engineDir={tmp_path}",
                  f"--inputFile={tmp_path / 'requests.json'}",
                  f"--outputFile={tmp_path / 'predictions.json'}")
    assert result.returncode != 0
    assert "multistage_inference" in result.stdout + result.stderr


@pytest.mark.parametrize("flag", [
    "--engine-dir=engines", "--talker-engine-dir=talker",
    "--code2wav-engine-dir=code2wav", "--clone-encoder-dir=clone",
    "--enable-thinker-talker-streaming", "--tp-size=2"
])
def test_multistage_inference_refuses_what_its_graph_decides(
        executable_files, tmp_path, flag):
    """multistage_inference refuses an engine directory, --enable-thinker-talker-streaming or tensor parallelism, naming the flag: the graph decides them."""
    result = _run(_built(executable_files, "multistage_inference"),
                  f"--config={tmp_path}", flag)
    assert result.returncode != 0
    assert flag.split("=")[0] in result.stdout + result.stderr


def _write_speech_graph(directory):
    """The graph a Qwen3-TTS build writes, without its engines."""
    directory.mkdir()
    bundle = SimpleNamespace(
        root_model_type="qwen3_tts",
        root={},
        components=contracts.available_components("qwen3_tts"))
    args = SimpleNamespace(engine_dir=str(directory),
                           tp_size=1,
                           spec_type="none",
                           max_kv_cache_capacity=4096,
                           max_batch_size=1,
                           streaming=False)
    assert multistage.write_multistage_config(bundle, bundle.components,
                                              args) is not None


@pytest.mark.parametrize("document,request_fields,flags,named", [
    pytest.param(
        {"logit_bias": {
            "1": 2.0
        }}, {}, [], "logit_bias", id="file-key"),
    pytest.param(
        {}, {"stop": ["."]}, [], "'stop' in request 0", id="request-key"),
    pytest.param({}, {}, ["--num-logprobs=1"], "--num-logprobs", id="flag"),
])
def test_a_speech_graph_refuses_what_only_llm_inference_reads(
        executable_files, tmp_path, document, request_fields, flags, named):
    """A request field or flag that only llm_inference's request parser reads fails a speech graph before it loads, named, instead of being dropped."""
    graph = tmp_path / "graph"
    _write_speech_graph(graph)
    requests = tmp_path / "requests.json"
    requests.write_text(
        json.dumps({
            **document, "requests": [{
                "messages": [{
                    "role": "assistant",
                    "content": "Hello."
                }],
                **request_fields
            }]
        }))
    result = _run(_built(executable_files, "multistage_inference"),
                  f"--config={graph}", f"--inputFile={requests}",
                  f"--outputFile={tmp_path / 'predictions.json'}", *flags)
    assert result.returncode == 1
    assert named in result.stderr
