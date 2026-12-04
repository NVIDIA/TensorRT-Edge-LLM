# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from __future__ import annotations

import pytest

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Source resolution (pure python, no runtime): OpenAI audio content -> local
# path / bounded bytes.
# ---------------------------------------------------------------------------


def _resolve(item):
    from tensorrt_edgellm.server.media import audio_preprocess
    return audio_preprocess.resolve_audio_message(item)


def test_resolve_input_audio_base64():
    import base64
    raw = b"RIFF0000WAVEfmt "
    out = _resolve({
        "type": "input_audio",
        "input_audio": {
            "data": base64.b64encode(raw).decode(),
            "format": "wav"
        },
    })
    assert out == raw


def test_resolve_input_audio_missing_data():
    with pytest.raises(ValueError):
        _resolve({"type": "input_audio", "input_audio": {}})


@pytest.mark.parametrize("url", ["http://h/a.wav", "https://h/a.wav"])
def test_resolve_audio_url_fetches_remote(url, monkeypatch):
    from tensorrt_edgellm.server.media import audio_preprocess

    calls = []
    monkeypatch.setattr(
        audio_preprocess, "fetch_remote_media",
        lambda source, kind, limit: calls.append(
            (source, kind, limit)) or b"wav")
    assert audio_preprocess.resolve_audio_message({
        "type": "audio_url",
        "audio_url": {
            "url": url
        }
    }) == b"wav"
    assert calls == [(url, "audio", audio_preprocess.MAX_AUDIO_UPLOAD_BYTES)]


def test_resolve_audio_url_data_and_file(tmp_path):
    import base64
    raw = b"ID3\x03"
    out = _resolve({
        "type": "audio_url",
        "audio_url": {
            "url": "data:audio/mpeg;base64," + base64.b64encode(raw).decode()
        },
    })
    assert out == raw
    f = tmp_path / "a.wav"
    f.write_bytes(b"x")
    assert _resolve({
        "type": "audio_url",
        "audio_url": {
            "url": f"file://{f}"
        }
    }) == str(f)


def test_resolve_audio_url_rejects_non_base64_data():
    with pytest.raises(ValueError):
        _resolve({
            "type": "audio_url",
            "audio_url": {
                "url": "data:audio/wav,notb64"
            }
        })


def test_resolve_unknown_type_raises():
    with pytest.raises(ValueError):
        _resolve({"type": "image"})
