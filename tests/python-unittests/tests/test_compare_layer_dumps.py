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
"""Regression checks for retained sliding-window golden cache positions."""

import subprocess
import sys

import pytest
import torch
from safetensors.torch import save_file


def _ragged_dumps():
    generator = torch.Generator().manual_seed(7)
    lengths = torch.tensor([3, 8])
    mask = torch.arange(8).unsqueeze(0) >= 8 - lengths.unsqueeze(1)
    logits = torch.randn(2, 1, 6, generator=generator)
    golden = {
        "input_ids": torch.zeros(2, 8, dtype=torch.int64),
        "attention_mask": mask,
        "generated_ids": torch.zeros(2, 1, dtype=torch.int64),
        "round_0.logits": logits,
    }
    engine = {
        "round_0.context_lengths": lengths,
        "round_0.logits": logits[:, 0].clone(),
    }
    for layer in range(2):
        prefix = f"round_0.layer_{layer}."
        kv = torch.randn(2, 2, 1, 8, 4, generator=generator)
        engine[prefix + "kv"] = kv
        for index, name in enumerate(("key", "value")):
            padded = torch.zeros(2, 1, 8, 4)
            for row, length in enumerate(lengths.tolist()):
                padded[row, :, -length:] = kv[row, index, :, :length]
            golden[prefix +
                   name] = (padded[:, :,
                                   -4:].contiguous() if layer == 1 else padded)
    golden["round_0.layer_1.cache_retained_tokens"] = torch.tensor(4)
    conv = torch.randn(2, 4, 7, generator=generator)
    golden["round_0.layer_2.conv_state"] = conv
    engine["round_0.layer_2.conv_state"] = conv.clone()
    return golden, engine


@pytest.mark.parametrize("corruption", [None, "shifted_sliding", "short_full"])
def test_ragged_cache_alignment(tmp_path, repo_root, corruption):
    """Retained ragged KV positions match; shifted or truncated full caches fail."""
    # Given ragged full and sliding caches alongside independent convolution state.
    golden, engine = _ragged_dumps()
    if corruption == "shifted_sliding":
        engine["round_0.layer_1.kv"] = engine["round_0.layer_1.kv"].roll(
            1, dims=3)
    elif corruption == "short_full":
        golden["round_0.layer_0.key"] = golden[
            "round_0.layer_0.key"][:, :, -4:].contiguous()
    golden_path, engine_path = tmp_path / "golden.safetensors", tmp_path / "engine.safetensors"
    save_file(golden, golden_path)
    save_file(engine, engine_path)
    # When the real comparison reads both safetensors dumps.
    result = subprocess.run([
        sys.executable,
        str(repo_root / "tests/compare_layer_dumps.py"),
        "--golden",
        str(golden_path),
        "--edgellm",
        str(engine_path),
    ],
                            capture_output=True,
                            text=True,
                            check=False)
    expected = "FAIL" if corruption else "PASS"
    # Then only correctly aligned and complete caches pass the numeric gate.
    assert (result.returncode, f"[compare] {expected}:"
            in result.stdout) == (int(corruption is not None),
                                  True), result.stdout + result.stderr
