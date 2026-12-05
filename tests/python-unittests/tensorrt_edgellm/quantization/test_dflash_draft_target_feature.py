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
"""Target feature a DFlash draft is calibrated on."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from tensorrt_edgellm.quantization.models.dflash_draft import (
    _next_mix_target_capture, _target_layer_feature)

HIDDEN = 8


def _base(hc_count):
    text = SimpleNamespace(hidden_size=HIDDEN, hc_count=hc_count)
    return SimpleNamespace(config=SimpleNamespace(
        get_text_config=lambda: text))


def test_hyper_connected_layer_output_is_averaged_over_streams():
    """Given a hyper-connected target, when calibration reads a layer output,
    then the draft sees the mean over the hc_count streams."""
    streams = torch.stack(
        [torch.full((2, 3, HIDDEN), 4.0 * i) for i in range(4)],
        dim=-2).flatten(-2)

    feature = _target_layer_feature(_base(4))(streams)

    assert torch.equal(feature, torch.full((2, 3, HIDDEN), 6.0))


def test_hyper_connected_layer_output_of_unexpected_width_fails():
    """Given a hyper-connected target, when a layer output is neither the
    multi-stream residual nor the allowed single-stream fallback, then
    calibration fails instead of feeding the draft another feature."""
    single_stream = torch.zeros(1, 2, HIDDEN)

    with pytest.raises(ValueError, match="hc_count"):
        _target_layer_feature(_base(4))(single_stream)


def test_single_stream_target_is_unchanged():
    """Given a target without hyper-connections, when calibration reads a layer
    output, then it is used as is."""
    hidden = torch.randn(1, 2, HIDDEN)

    assert _target_layer_feature(_base(1))(hidden) is hidden


def test_next_mix_target_capture_reads_next_layer_attn_hc_and_exit_mixer():
    """Given a hyper-connected base, when next_mix capture wraps a forward pass,
    then intermediate target layers record layer[lid + 1].attn_hyper_connection's
    mixed output, the final layer records hyper_connection_mixer, and hooks are
    removed on exit."""
    nn = torch.nn

    class _FakeGate(nn.Module):

        def __init__(self, offset, return_tuple=True):
            super().__init__()
            self.offset = offset
            self.return_tuple = return_tuple

        def forward(self, x):
            mixed = x + self.offset
            return (mixed, x * 0.0) if self.return_tuple else mixed

    class _FakeLayer(nn.Module):

        def __init__(self, offset):
            super().__init__()
            self.attn_hyper_connection = _FakeGate(offset, return_tuple=True)

        def forward(self, x):
            mixed, _ = self.attn_hyper_connection(x)
            return mixed

    class _FakeBase(nn.Module):

        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_FakeLayer(1.0), _FakeLayer(10.0)])
            self.hyper_connection_mixer = _FakeGate(100.0, return_tuple=False)

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return self.hyper_connection_mixer(x)

    base = _FakeBase()
    x = torch.zeros(1, 2, HIDDEN)

    with _next_mix_target_capture(base, [0, 1]) as captured:
        base(x)
        assert torch.equal(captured[0], torch.full((1, 2, HIDDEN), 11.0))
        assert torch.equal(captured[1], torch.full((1, 2, HIDDEN), 111.0))

    assert len(base.layers[1].attn_hyper_connection._forward_hooks) == 0
    assert len(base.hyper_connection_mixer._forward_hooks) == 0


def test_load_base_for_calib_rejects_modelopt_nvfp4_and_allows_hf_fp8(
        tmp_path, monkeypatch):
    """Given a pre-quantized base checkpoint, when _load_base_for_calib validates
    it, then ModelOpt NVFP4 checkpoints are rejected while HF-native FP8 bases
    pass the pre-check."""
    import json

    from tensorrt_edgellm.quantization.models import dflash_draft

    nvfp4_dir = tmp_path / "nvfp4"
    nvfp4_dir.mkdir()
    (nvfp4_dir / "config.json").write_text(
        json.dumps({
            "model_type": "qwen4_moe",
            "quantization_config": {
                "quantized_layers": {
                    "model.layers.0.mlp.experts": {
                        "quant_algo": "NVFP4"
                    }
                }
            }
        }))
    with pytest.raises(ValueError, match="calibration"):
        dflash_draft._load_base_for_calib(str(nvfp4_dir), "bf16", "cpu")

    fp8_dir = tmp_path / "fp8"
    fp8_dir.mkdir()
    (fp8_dir / "config.json").write_text(
        json.dumps({
            "model_type": "qwen4_moe",
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
            }
        }))

    sentinel = RuntimeError("reached_tokenizer")
    monkeypatch.setattr(
        dflash_draft.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *a, **kw: (_ for _ in ()).throw(sentinel)),
    )
    with pytest.raises(RuntimeError, match="reached_tokenizer"):
        dflash_draft._load_base_for_calib(str(fp8_dir), "bf16", "cpu")
