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
"""Requests the server lifecycle model test sends for a case's input files."""

import json

import pytest
from defs import test_server_pipeline


def _inferences(tmp_path, document):
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(document))
    return [dict(name="speech", scenario="openai", input_file=str(path))]


def _spoken(*texts):
    return dict(
        messages=[dict(role="assistant", content=text) for text in texts])


def test_each_tts_request_is_spoken_in_its_voice_with_its_sampling(tmp_path):
    """Each TTS request becomes a speech request for its assistant text, with the talker sampling of its sampling object, else of its file, and the voice the request, else its file, names."""
    document = dict(talker_temperature=0.9,
                    talker_top_k=50,
                    speaker="ryan",
                    requests=[
                        _spoken("Hello."),
                        dict(_spoken("Goodbye."),
                             speaker="serena",
                             sampling=dict(talker_top_k=1)),
                    ])
    assert test_server_pipeline._speech_requests_from_inputs(
        _inferences(tmp_path, document), str(tmp_path)) == [
            dict(input="Hello.",
                 voice="ryan",
                 talker_temperature=0.9,
                 talker_top_k=50),
            dict(input="Goodbye.",
                 voice="serena",
                 talker_temperature=0.9,
                 talker_top_k=1),
        ]


@pytest.mark.parametrize("document, problem", [
    pytest.param(dict(language="Chinese", requests=[_spoken("你好。")]),
                 "cannot carry language",
                 id="file-sets-a-language"),
    pytest.param(dict(requests=[dict(_spoken("Hello."), instruct="Whisper.")]),
                 "cannot carry instruct",
                 id="request-sets-an-instruction"),
    pytest.param(dict(requests=[dict(_spoken("Hello."), talker_top_k=1)]),
                 "cannot carry talker_top_k",
                 id="request-sampling-outside-its-sampling-object"),
    pytest.param(
        dict(requests=[dict(_spoken("Hello."), sampling=dict(cp_top_k=1))]),
        "cannot carry cp_top_k",
        id="sampling-the-endpoint-lacks"),
    pytest.param(dict(
        requests=[dict(messages=[dict(role="user", content="Say hello.")])]),
                 "must hold one assistant text",
                 id="nothing-to-speak"),
    pytest.param(dict(requests=[_spoken("Hello.", "Goodbye.")]),
                 "must hold one assistant text",
                 id="two-texts-to-speak"),
])
def test_a_tts_request_the_speech_endpoint_cannot_express_is_refused(
        document, problem, tmp_path):
    """A TTS request that names a language or instruction, sets talker sampling where multistage_inference ignores it or that the endpoint lacks, or does not hold exactly one assistant text, is refused rather than spoken without it."""
    with pytest.raises(ValueError, match=problem):
        test_server_pipeline._speech_requests_from_inputs(
            _inferences(tmp_path, document), str(tmp_path))
