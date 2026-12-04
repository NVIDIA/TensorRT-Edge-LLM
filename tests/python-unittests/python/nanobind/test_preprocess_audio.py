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

import importlib
import os
from typing import Tuple

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def runtime():
    # The nanobind module may be built by test_build_project_with_nanobind earlier in the same
    # pytest process; refresh the import caches so a path entry that was empty
    # at startup is rescanned.
    importlib.invalidate_caches()
    try:
        import _edgellm_runtime  # type: ignore
    except ImportError:
        pytest.skip("_edgellm_runtime nanobind extension is not importable; "
                    "build with -DBUILD_PYTHON_BINDINGS=ON")
    return _edgellm_runtime


@pytest.fixture(scope="module")
def audio_pair(repo_root) -> Tuple[bytes, np.ndarray]:
    """Return (raw flac bytes, decoded float32 mono samples at 16 kHz)."""
    fixture_flac = repo_root / "examples/multimodal/audio/6930-75918-0000.flac"
    sf = pytest.importorskip("soundfile")
    if not os.path.isfile(fixture_flac):
        pytest.skip(f"audio fixture missing: {fixture_flac}")
    with open(fixture_flac, "rb") as f:
        flac_bytes = f.read()
    samples, sr = sf.read(fixture_flac, dtype="float32", always_2d=False)
    if samples.ndim == 2:
        samples = samples.mean(axis=1).astype(np.float32)
    assert sr == 16000, f"fixture must be 16 kHz; got {sr}"
    return flac_bytes, samples


def _diff_stats(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float]:
    """Return (max_abs, mean_abs, cos_sim) of a vs b. Assumes equal shape."""
    assert a.shape == b.shape, f"shape mismatch: {a.shape} vs {b.shape}"
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    a_flat, b_flat = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    denom = np.linalg.norm(a_flat) * np.linalg.norm(b_flat) + 1e-12
    cos = float(np.dot(a_flat, b_flat) / denom)
    return float(diff.max()), float(diff.mean()), cos


# ---------------------------------------------------------------------------
# Accuracy: C++ nanobind vs HuggingFace transformers feature extractors
# ---------------------------------------------------------------------------


def test_mel_accuracy_whisper(runtime, audio_pair):
    transformers = pytest.importorskip("transformers")
    flac_bytes, samples = audio_pair

    fe = transformers.WhisperFeatureExtractor(feature_size=128,
                                              sampling_rate=16000)
    # padding=False -> no time-pad to 30s, output T matches natural frame count
    # so we can compare directly to our extractor without truncation noise.
    out = fe(samples, sampling_rate=16000, return_tensors="np", padding=False)
    ref = np.asarray(out["input_features"][0], dtype=np.float32)  # [n_mel, T]

    ours = runtime.extract_mel_to_numpy(flac_bytes, "whisper")
    assert ours.shape == ref.shape, (
        f"whisper shape mismatch: ours {ours.shape} vs ref {ref.shape}")

    max_abs, mean_abs, cos = _diff_stats(ref, ours)
    print(
        f"[whisper]  max_abs={max_abs:.3e}  mean_abs={mean_abs:.3e}  cos={cos:.6f}"
    )
    # C++ FFT vs HF torch.stft: diff is in FP32 ULP territory.
    assert max_abs < 1e-3, f"whisper max_abs {max_abs:.3e} above threshold"
    assert cos > 0.9999, f"whisper cos {cos:.6f} below threshold"


def test_mel_accuracy_parakeet(runtime, audio_pair):
    transformers = pytest.importorskip("transformers")
    # ParakeetFeatureExtractor declares a torch backend requirement
    # (requires_backends), unlike WhisperFeatureExtractor's numpy path.
    pytest.importorskip("torch")
    flac_bytes, samples = audio_pair

    # NVIDIA Nemotron-Omni uses num_mel_bins=128 (NOT the HF library default 80).
    fe = transformers.ParakeetFeatureExtractor(feature_size=128,
                                               sampling_rate=16000)
    out = fe(samples, sampling_rate=16000, return_tensors="np", padding=False)
    ref = np.asarray(out["input_features"][0], dtype=np.float32)  # [T, n_mel]

    ours = runtime.extract_mel_to_numpy(flac_bytes, "parakeet")
    # HF Parakeet emits T_natural frames but zeros the trailing frames past
    # ``features_lengths = audio_len // hop`` (mask multiply). Our extractor
    # drops them entirely. Trim ref to ours' shape so we compare the active
    # frames only -- the trimmed ref frames are the masked zeros.
    if ref.shape[0] == ours.shape[0] + 1:
        ref = ref[:ours.shape[0]]

    max_abs, mean_abs, cos = _diff_stats(ref, ours)
    print(
        f"[parakeet] max_abs={max_abs:.3e}  mean_abs={mean_abs:.3e}  cos={cos:.6f}"
    )
    # C++ FFT + additive log floor vs HF Parakeet: diff at the ~1e-3 scale.
    assert max_abs < 1e-2, f"parakeet max_abs {max_abs:.3e} above threshold"
    assert cos > 0.9999, f"parakeet cos {cos:.6f} below threshold"


# ---------------------------------------------------------------------------
# End-to-end smoke: full nanobind path (decode + extract + GPU upload)
# ---------------------------------------------------------------------------


def test_load_audio_buffer_from_bytes_smoke(runtime, audio_pair):
    flac_bytes, _ = audio_pair
    audio = runtime.load_audio_buffer_from_bytes(flac_bytes)
    assert audio.sample_rate == 16000


def test_load_audio_buffer_from_bytes_rejects_garbage(runtime):
    with pytest.raises(Exception):
        runtime.load_audio_buffer_from_bytes(b"not-a-real-audio-file")


def test_extract_mel_to_numpy_unknown_fe(runtime, audio_pair):
    flac_bytes, _ = audio_pair
    with pytest.raises(Exception):
        runtime.extract_mel_to_numpy(flac_bytes, "this_fe_does_not_exist")


# ---------------------------------------------------------------------------
# Basic sanity: shape + dtype contract per FE. No HF dep -- fast smoke for
# the host pipeline that runs even without ``transformers`` available.
# ---------------------------------------------------------------------------


def test_extract_mel_to_numpy_whisper_shape(runtime, audio_pair):
    flac_bytes, _ = audio_pair
    mel = runtime.extract_mel_to_numpy(flac_bytes, "whisper")
    assert mel.ndim == 2
    assert mel.shape[0] == 128
    assert mel.shape[1] > 0
    assert mel.dtype == np.float32
    assert np.isfinite(mel).all()


def test_extract_mel_to_numpy_parakeet_shape(runtime, audio_pair):
    flac_bytes, _ = audio_pair
    mel = runtime.extract_mel_to_numpy(flac_bytes, "parakeet")
    assert mel.ndim == 2
    assert mel.shape[1] == 128
    assert mel.shape[0] > 0
    assert mel.dtype == np.float32
    assert np.isfinite(mel).all()


@pytest.mark.parametrize("container,subtype", [
    ("WAV", "PCM_16"),
    ("FLAC", "PCM_16"),
    ("MP3", None),
])
@pytest.mark.parametrize("fe_type", ["whisper", "parakeet"])
def test_extract_mel_round_trip_synthetic(runtime, fe_type, container,
                                          subtype):
    """Round-trip: synthetic sine -> container bytes -> C++ mel for each FE.

    Exercises the miniaudio decode path × every FE × every supported
    container, without depending on bundled audio fixtures.
    """
    sf = pytest.importorskip("soundfile")
    if container not in sf.available_formats():
        pytest.skip(f"soundfile build lacks {container} support")
    import io
    sr = 16000
    n = sr  # 1 second
    audio = (0.5 * np.sin(2 * np.pi * 440.0 * np.arange(n) / sr)).astype(
        np.float32)
    buf = io.BytesIO()
    if subtype is not None:
        sf.write(buf, audio, sr, format=container, subtype=subtype)
    else:
        sf.write(buf, audio, sr, format=container)
    encoded = buf.getvalue()
    assert len(encoded) > 0, f"{container} encode produced no bytes"

    mel = runtime.extract_mel_to_numpy(encoded, fe_type)
    assert mel.ndim == 2
    assert mel.dtype == np.float32
    assert np.isfinite(mel).all()
    # Per-FE shape contract.
    if fe_type == "whisper":
        assert mel.shape[0] == 128  # [n_mel=128, T]
    elif fe_type == "parakeet":
        assert mel.shape[1] == 128  # [T, n_mel=128]
