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
"""Quantization smoke tests: actually quantize small models with the configs
built by :func:`build_quant_config`, and assert the resulting quantizers.

Coverage spans the module families the builder reasons about:

* dense LLM (FP8 / NVFP4 / INT4-AWQ / MXFP8 / INT8-SQ), LM-head, KV cache;
* MoE (real Qwen3-MoE) — experts quantized, router left in high precision;
* VLM visual towers under every supported prefix, with mixed precision;
* ASR audio tower;
* Omni Talker (CodePredictor per-channel + excludes, Code2Wav off);
* a full quantize -> ``export_hf_checkpoint`` round-trip.

Everything runs on CPU in a few seconds. Skips when ModelOpt is unavailable.
``quantization_configs`` only imports ``modelopt.torch.quantization``, so it is
loaded directly (bypassing the ``tensorrt_edgellm.quantization`` package
``__init__``, which pulls in torch/transformers/datasets).
"""

import glob
import importlib
import importlib.util
import json
import os
import tempfile
from types import SimpleNamespace

import pytest

pytest.importorskip("modelopt.torch.quantization")
pytest.importorskip("transformers")

import modelopt.torch.quantization as mtq  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402


@pytest.fixture(scope="module")
def build_quant_config(repo_root):
    module_path = repo_root / "tensorrt_edgellm/quantization/quantization_configs.py"
    spec = importlib.util.spec_from_file_location("_qc_under_test",
                                                  module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_quant_config


_DIM = 16
_GEMMA4_E2B_TEXT_GEOMETRY = {"hidden_size": 1536, "num_hidden_layers": 35}
_GEMMA4_E4B_TEXT_GEOMETRY = {"hidden_size": 2560, "num_hidden_layers": 42}


@pytest.mark.parametrize("method, input_enabled", [
    ("fp8", True),
    ("nvfp4", True),
    ("int4_awq", False),
    ("nvfp4_a16_gptq", False),
    ("mxfp8", True),
    ("int8_sq", True),
])
@pytest.mark.parametrize("opt_in", [False, True])
@pytest.mark.parametrize("prefix", ["", "decoder"])
def test_gemma4_e2b_ple_projection_quantization_is_opt_in(
        build_quant_config, method, input_enabled, opt_in, prefix):
    """E2B's shared PLE stays in FP16 at the root or under a wrapper."""
    from tensorrt_edgellm.quantization.quantize import (
        _gemma4_fp16_ple_projection_name, _validate_gemma4_ple_projection_fp16)

    model = nn.Module()
    model.config = SimpleNamespace(get_text_config=lambda: SimpleNamespace(
        hidden_size_per_layer_input=_DIM, **_GEMMA4_E2B_TEXT_GEOMETRY))
    if prefix:
        model.add_module(prefix, nn.Module())
    decoder = model.get_submodule(prefix)
    decoder.per_layer_model_projection = nn.Linear(_DIM, _DIM, bias=False)
    decoder.q_proj = nn.Linear(_DIM, _DIM, bias=False)
    projection_name = _gemma4_fp16_ple_projection_name(model, opt_in)
    config = build_quant_config(method, fp16_ple_projection=projection_name)
    config["algorithm"] = None
    mtq.quantize(model, config)

    projection = decoder.per_layer_model_projection
    assert projection.weight_quantizer.is_enabled is opt_in
    assert projection.input_quantizer.is_enabled is (opt_in and input_enabled)
    assert decoder.q_proj.weight_quantizer.is_enabled
    assert decoder.q_proj.input_quantizer.is_enabled is input_enabled
    if opt_in:
        projection_name = _gemma4_fp16_ple_projection_name(model, False)
        with pytest.raises(RuntimeError, match="weight_quantizer"):
            _validate_gemma4_ple_projection_fp16(model, projection_name)
    else:
        _validate_gemma4_ple_projection_fp16(model, projection_name)


@pytest.mark.parametrize("method", ["nvfp4", "fp8"])
def test_gemma4_e4b_ple_projection_follows_backbone_recipe(
        build_quant_config, method):
    """E4B's shared projection uses the selected backbone precision."""
    from tensorrt_edgellm.quantization.quantize import \
        _gemma4_fp16_ple_projection_name

    model = nn.Module()
    model.config = SimpleNamespace(get_text_config=lambda: SimpleNamespace(
        hidden_size_per_layer_input=_DIM, **_GEMMA4_E4B_TEXT_GEOMETRY))
    model.decoder = nn.Module()
    projection = nn.Linear(_DIM, _DIM, bias=False)
    model.decoder.per_layer_model_projection = projection
    projection_name = _gemma4_fp16_ple_projection_name(model, False)
    config = build_quant_config(method, fp16_ple_projection=projection_name)
    config["algorithm"] = None
    mtq.quantize(model, config)

    assert projection.weight_quantizer.is_enabled
    assert projection.input_quantizer.is_enabled


def test_gemma4_e2b_ple_projection_required_when_ple_enabled():
    """A missing E2B projection fails when the text config enables PLE."""
    from tensorrt_edgellm.quantization.quantize import \
        _gemma4_fp16_ple_projection_name

    model = nn.Module()
    text_config = SimpleNamespace(hidden_size_per_layer_input=0,
                                  **_GEMMA4_E2B_TEXT_GEOMETRY)
    model.config = SimpleNamespace(get_text_config=lambda: text_config)
    assert _gemma4_fp16_ple_projection_name(model, False) is None

    text_config.hidden_size_per_layer_input = _DIM
    with pytest.raises(ValueError, match="shared projection"):
        _gemma4_fp16_ple_projection_name(model, False)


def test_fp8_embedding_selection_keeps_tied_head_unquantized():
    """Token and PLE selection leave an independent FP16 head."""
    from tensorrt_edgellm.quantization.quantize import _embedding_quant_cfg

    class TiedModel(nn.Module):

        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                tie_word_embeddings=True,
                text_config=SimpleNamespace(tie_word_embeddings=True))
            self.embed_tokens = nn.Embedding(128, 128)
            self.embed_tokens_per_layer = nn.Embedding(128, 128)
            self.lm_head = nn.Linear(128, 128, bias=False)
            self.lm_head.weight = self.embed_tokens.weight

        def get_input_embeddings(self):
            return self.embed_tokens

        def get_output_embeddings(self):
            return self.lm_head

        def get_per_layer_input_embeddings(self):
            return self.embed_tokens_per_layer

    model = TiedModel()
    name, ple_names, entries = _embedding_quant_cfg(model, "fp8", "fp8")

    assert name == "embed_tokens"
    assert ple_names == ["embed_tokens_per_layer"]
    assert not model.config.tie_word_embeddings
    assert not model.config.text_config.tie_word_embeddings
    assert model.lm_head.weight is not model.embed_tokens.weight
    assert torch.equal(model.lm_head.weight, model.embed_tokens.weight)
    assert {entry["quantizer_name"]
            for entry in entries if entry["enable"]} == {
                "embed_tokens.weight_quantizer",
                "embed_tokens_per_layer.weight_quantizer"
            }


class _NGramPle(nn.Module):
    """Qwen4-Exp PLE layer: one table plus the three hash-constant buffers."""

    def __init__(self, rows, width, heads):
        super().__init__()
        self.ngram_embedding = nn.Embedding(rows, width)
        self.register_buffer("layer_multipliers",
                             torch.ones(3, dtype=torch.long))
        self.register_buffer("ngram_heads_vocab_sizes",
                             torch.ones(heads, dtype=torch.long))
        self.register_buffer("ngram_heads_offsets",
                             torch.zeros(heads, dtype=torch.long))


def test_ple_fp8_selects_every_ngram_table_only():
    """Without a Gemma4 getter the n-gram tables are the PLE selection."""
    from tensorrt_edgellm.quantization.quantize import _embedding_quant_cfg

    model = nn.Module()
    model.embed_tokens = nn.Embedding(8, 4)
    model.layers = nn.ModuleList([nn.Module(), nn.Module()])
    model.layers[1].ple = nn.Module()
    model.layers[1].ple.ple_embedding = _NGramPle(6, 4, 2)

    token_name, ple_names, entries = _embedding_quant_cfg(model, None, "fp8")

    assert token_name is None
    assert ple_names == ["layers.1.ple.ple_embedding.ngram_embedding"]
    assert {entry["quantizer_name"]
            for entry in entries if entry["enable"]} == {
                "layers.1.ple.ple_embedding.ngram_embedding.weight_quantizer"
            }
    with pytest.raises(ValueError, match="no per-layer input embedding"):
        _embedding_quant_cfg(nn.Module(), None, "fp8")


def test_ngram_table_exports_as_fp8_shards_under_one_scale(tmp_path):
    """The exported state dict is the released layout and the pool accepts it."""
    from safetensors.torch import save_file

    from tensorrt_edgellm.checkpoint.ple_source import make_ngram_pool_metadata
    from tensorrt_edgellm.quantization.quantize import _export_ngram_table

    torch.manual_seed(0)
    model = nn.Module()
    model.ple = nn.Module()
    model.ple.ple_embedding = _NGramPle(6, 4, 2).bfloat16()
    table = model.ple.ple_embedding.ngram_embedding
    source = table.weight.detach().float()
    prefix = "ple.ple_embedding.ngram_embedding."

    _export_ngram_table(table, 2)
    state = model.state_dict()

    assert prefix + "weight" not in state
    scale = state[prefix + "weight_scale"]
    assert scale.dtype == torch.float32 and scale.shape == (1, )
    shards = [state[f"{prefix}shard_{index}.weight"] for index in range(2)]
    assert all(shard.dtype == torch.float8_e4m3fn and shard.shape == (3, 4)
               for shard in shards)
    restored = torch.cat(shards).float() * scale.float()
    assert torch.allclose(restored,
                          source,
                          rtol=2**-4,
                          atol=scale.item() * 2**-8)

    save_file(state, str(tmp_path / "model.safetensors"))
    pool = make_ngram_pool_metadata(str(tmp_path), embed_dim=8, heads=2)
    assert pool["row_count"] == 6
    assert pool["scale"] == scale.item()


def _visual_model():
    model = nn.Module()
    model.vision_tower = nn.Linear(4, 4)
    model.language_model = nn.Linear(4, 4)
    return model


@pytest.mark.parametrize("model_type,algorithm,quantization,expected", [
    pytest.param("gemma4_unified", "max", "fp8", True, id="unified-fp8"),
    pytest.param("gemma4_unified", "max", "nvfp4", True, id="unified-nvfp4"),
    pytest.param(
        "gemma4_unified", "awq_lite", "int4_awq", True, id="unified-int4_awq"),
    pytest.param("gemma4_unified", "max", None, False, id="unified-kv-only"),
    pytest.param("gemma4_unified", None, "mxfp8", False, id="unified-mxfp8"),
    pytest.param("gemma4", "max", "nvfp4", False, id="gemma4-nvfp4"),
    pytest.param("qwen3_vl", "max", "fp8", False, id="qwen3_vl-fp8"),
    pytest.param(
        "qwen3_vl", "awq_lite", "int4_awq", True, id="qwen3_vl-int4_awq"),
])
def test_image_calibration_for_gemma4_unified_max(tmp_path, model_type,
                                                  algorithm, quantization,
                                                  expected):
    """FP8/NVFP4 (``max``) calibrate Gemma4 Unified on images.

    Text- or audio-only ranges clip its image-token activations and the model
    merges adjacent images. KV-, embedding- or MXFP8-only runs and other VLMs
    keep the range-only rule.
    """
    from tensorrt_edgellm.quantization.quantize import \
        _is_image_blind_calibration
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": model_type}))
    assert _is_image_blind_calibration(_visual_model(),
                                       {"algorithm": algorithm}, str(tmp_path),
                                       quantization) is expected


def test_image_calibration_needs_a_visual_tower(tmp_path):
    from tensorrt_edgellm.quantization.quantize import \
        _is_image_blind_calibration
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "gemma4_unified"}))
    text_only = nn.Module()
    text_only.language_model = nn.Linear(4, 4)
    assert not _is_image_blind_calibration(text_only, {"algorithm": "max"},
                                           str(tmp_path), "fp8")


def test_gemma4_export_preserves_untied_text_config(tmp_path):
    """An explicit head must not be re-tied by the nested exported config."""
    from tensorrt_edgellm.quantization.quantize import \
        _restore_gemma4_attention_geometry

    source = tmp_path / "source"
    exported = tmp_path / "exported"
    source.mkdir()
    exported.mkdir()
    (source / "config.json").write_text(
        json.dumps({
            "model_type": "gemma4",
            "text_config": {
                "global_head_dim": 512,
                "tie_word_embeddings": True,
            },
        }))
    (exported / "config.json").write_text(
        json.dumps({
            "model_type": "gemma4",
            "tie_word_embeddings": False,
            "text_config": {
                "tie_word_embeddings": True,
            },
        }))

    _restore_gemma4_attention_geometry(str(source), str(exported))

    result = json.loads((exported / "config.json").read_text())
    assert result["text_config"]["global_head_dim"] == 512
    assert result["text_config"]["tie_word_embeddings"] is False


# --------------------------------------------------------------------------- #
# Introspection helpers
# --------------------------------------------------------------------------- #
def _wq(module):
    """(enabled, num_bits, calibrated) for a Linear's weight quantizer."""
    q = module.weight_quantizer
    bits = tuple(q.num_bits) if hasattr(q.num_bits, "__iter__") else q.num_bits
    return q.is_enabled, bits, q.amax is not None


def _enabled_weight_quantizer_names(model):
    """Names of every enabled + calibrated weight quantizer in ``model``.

    Handles both the standard ``*.weight_quantizer`` and the fused-MoE
    ``*.<name>_weight_quantizers.<expert>`` layouts ModelOpt produces.
    """
    names = set()
    for name, module in model.named_modules():
        if name.endswith("weight_quantizer") or "_weight_quantizers." in name:
            if getattr(module, "is_enabled", False) and getattr(
                    module, "amax", None) is not None:
                names.add(name)
    return names


def _quantized(names, needle):
    return any(needle in n for n in names)


# --------------------------------------------------------------------------- #
# Model builders
# --------------------------------------------------------------------------- #
def _tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(hidden_size=_DIM,
                      intermediate_size=2 * _DIM,
                      num_hidden_layers=2,
                      num_attention_heads=4,
                      num_key_value_heads=4,
                      vocab_size=64,
                      max_position_embeddings=32)
    cfg.architectures = ["LlamaForCausalLM"]
    return LlamaForCausalLM(cfg).eval()


def _tiny_qwen3_moe():
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    cfg = Qwen3MoeConfig(hidden_size=_DIM,
                         intermediate_size=2 * _DIM,
                         moe_intermediate_size=_DIM,
                         num_hidden_layers=2,
                         num_attention_heads=4,
                         num_key_value_heads=2,
                         num_experts=4,
                         num_experts_per_tok=2,
                         decoder_sparse_step=1,
                         vocab_size=64,
                         max_position_embeddings=32)
    cfg.architectures = ["Qwen3MoeForCausalLM"]
    return Qwen3MoeForCausalLM(cfg).eval()


def _tiny_draft_config():
    return SimpleNamespace(hidden_size=_DIM,
                           intermediate_size=2 * _DIM,
                           num_hidden_layers=1,
                           num_attention_heads=4,
                           num_key_value_heads=2,
                           head_dim=4,
                           rms_norm_eps=1e-6,
                           attention_bias=False,
                           bias=False,
                           target_hidden_size=_DIM,
                           vocab_size=64,
                           draft_vocab_size=64,
                           pad_token_id=0,
                           rope_theta=10000.0,
                           model_type="qwen3")


def _calib_ids(model):
    for _ in range(2):
        model(torch.randint(0, 64, (2, 8)))


class _Tower(nn.Module):
    """Stand-in for a visual / audio encoder tower: a couple of Linears."""

    def __init__(self, dim=_DIM):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim, bias=False)
        self.fc2 = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        return self.fc2(self.fc1(x))


class _CodePredictor(nn.Module):

    def __init__(self, dim=_DIM):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.down_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        return self.down_proj(self.q_proj(x))


class _MultiModalModel(nn.Module):
    """Body Linears + optional towers named exactly as the builder targets:
    a visual tower under ``visual_prefix``, an ``audio_tower``, and an Omni
    ``talker`` with ``code_predictor`` + ``code2wav``, or a VLA action
    policy using the official Alpamayo module names."""

    def __init__(self,
                 visual_prefix=None,
                 with_audio=False,
                 with_talker=False,
                 with_action=False):
        super().__init__()
        self._visual_prefix = visual_prefix
        if visual_prefix:
            setattr(self, visual_prefix, _Tower())
        if with_audio:
            self.audio_tower = _Tower()
        self.q_proj = nn.Linear(_DIM, _DIM, bias=False)
        self.o_proj = nn.Linear(_DIM, _DIM, bias=False)
        self.lm_head = nn.Linear(_DIM, _DIM, bias=False)
        if with_talker:
            self.talker = nn.Module()
            self.talker.add_module("code_predictor", _CodePredictor())
            self.talker.add_module("code2wav", _Tower())
        if with_action:
            self.expert = _Tower()
            self.action_in_proj = _Tower()
            self.action_out_proj = _Tower()
            self.action_expert = _Tower()

    def forward(self, x):
        if self._visual_prefix:
            x = getattr(self, self._visual_prefix)(x)
        if hasattr(self, "audio_tower"):
            x = self.audio_tower(x)
        x = self.o_proj(self.q_proj(x))
        if hasattr(self, "talker"):
            x = self.talker.code_predictor(x)
            x = self.talker.code2wav(x)
        if hasattr(self, "action_expert"):
            x = self.expert(x)
            x = self.action_in_proj(x)
            x = self.action_out_proj(x)
            x = self.action_expert(x)
        return self.lm_head(x)


class _TinyTokenizer:

    eos_token = "<eos>"
    pad_token = "<pad>"

    def __call__(self, texts, **_):
        rows = []
        for text in texts:
            ids = [(ord(ch) % 61) + 1 for ch in text[:8]]
            ids = ids or [1]
            rows.append(ids)
        width = max(len(row) for row in rows)
        padded = [row + [0] * (width - len(row)) for row in rows]
        return {"input_ids": torch.tensor(padded, dtype=torch.long)}

    def save_pretrained(self, output_dir):
        with open(os.path.join(output_dir, "tokenizer_config.json"), "w") as f:
            json.dump({"model_max_length": 8}, f)


class _TinyBaseWithHidden(nn.Module):

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen3_5",
                                      mtp_num_hidden_layers=1)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(64, _DIM)
        self.proj = nn.Linear(_DIM, _DIM, bias=False)
        self.lm_head = nn.Linear(_DIM, 64, bias=False)

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, input_ids, output_hidden_states=False, **_):
        embeds = self.model.embed_tokens(input_ids)
        hidden = self.proj(embeds)
        logits = self.lm_head(hidden)
        if output_hidden_states:
            return {"hidden_states": (embeds, hidden)}
        return logits


def _tiny_text_dataset():
    yield "edge llm quantization"
    yield "qwen3.5 mtp draft"


def _calib_hidden(model):
    for _ in range(3):
        model(torch.randn(2, _DIM))


# --------------------------------------------------------------------------- #
# Dense LLM
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("method,bits", [
    ("fp8", (4, 3)),
    ("nvfp4", (2, 1)),
    ("mxfp8", (4, 3)),
    ("int8_sq", 8),
])
def test_llm_backbone_precision(build_quant_config, method, bits):
    # mxfp8 uses dynamic block scales (no per-tensor amax), so calibration is
    # asserted in the fp8/nvfp4 paths rather than here.
    model = _tiny_llama()
    mtq.quantize(model, build_quant_config(method), forward_loop=_calib_ids)
    en, got, _ = _wq(model.model.layers[0].self_attn.q_proj)
    assert en and got == bits
    assert not _wq(model.lm_head)[0], "lm_head stays high precision by default"


def test_llm_int4_awq_weight_only(build_quant_config):
    model = _tiny_llama()
    mtq.quantize(model,
                 build_quant_config("int4_awq"),
                 forward_loop=_calib_ids)
    en, bits, cal = _wq(model.model.layers[0].self_attn.q_proj)
    assert en and cal and bits == 4
    assert not model.model.layers[0].self_attn.q_proj.input_quantizer.is_enabled


class _Int4Shapes(nn.Module):
    """Linears at the INT4 limits: a supported one, K=320 (64-aligned but not a
    multiple of the 128 weight block) and N=4 (not 64-aligned)."""

    def __init__(self):
        super().__init__()
        self.up = nn.Linear(128, 320, bias=False)
        self.down = nn.Linear(320, 128, bias=False)
        self.inject = nn.Linear(128, 4, bias=False)

    def forward(self, x):
        hidden = x + self.down(self.up(x))
        return hidden, self.inject(hidden)


def test_int4_awq_keeps_unpackable_linears_fp16(build_quant_config):
    """INT4 AWQ keeps FP16 the Linears its export cannot pack (K not a multiple
    of the weight block, N not 64-aligned), and every Linear it quantizes
    exports."""
    from modelopt.torch.export.unified_export_hf import \
        _export_quantized_weight
    quantize_mod = importlib.import_module(
        "tensorrt_edgellm.quantization.quantize")
    model = _Int4Shapes().eval()
    cfg = build_quant_config("int4_awq")
    excludes = quantize_mod._int4_awq_excludes(model, cfg)
    assert {e["quantizer_name"]
            for e in excludes
            } == {"*down.weight_quantizer", "*inject.weight_quantizer"}
    quantize_mod.append_quant_cfg_entries(cfg, excludes)
    mtq.quantize(
        model,
        cfg,
        forward_loop=lambda m: [m(torch.randn(2, 8, 128)) for _ in range(2)])
    assert _wq(model.up)[0]
    assert not _wq(model.down)[0] and not _wq(model.inject)[0]
    with torch.inference_mode():
        for module in (model.up, model.down, model.inject):
            if module.weight_quantizer.is_enabled:
                _export_quantized_weight(module, torch.float16)
    assert model.up.weight.dtype == torch.uint8


def test_int4_mtp_draft_uses_base_int4_excludes(monkeypatch):
    """``quantize_mtp_from_base`` applies the base INT4 excludes to the draft,
    so an INT4 draft with K=320 / N=4 projections calibrates and exports."""
    mtp_mod = importlib.import_module(
        "tensorrt_edgellm.quantization.models.mtp_draft")

    class _Draft(mtp_mod.MtpDraftBase):

        def __init__(self):
            super().__init__()
            self.shapes = _Int4Shapes()
            self.lm_head = nn.Linear(128, 64, bias=False)
            self.embed_tokens = None

        @classmethod
        def from_pretrained(cls, model_dir, config, device="cuda"):
            return cls().to(device)

        @property
        def is_moe(self):
            return False

        def calibration_forward(self, base_model, input_ids):
            hidden, _ = self.shapes(self.embed_tokens(input_ids))
            return self.lm_head(hidden)

    base = nn.Module()
    base.config = SimpleNamespace(model_type="int4_shapes")
    base.model = nn.Module()
    base.model.embed_tokens = nn.Embedding(64, 128).to(torch.bfloat16)
    monkeypatch.setattr(mtp_mod, "_draft_classes",
                        lambda: {"int4_shapes": _Draft})

    draft = mtp_mod.quantize_mtp_from_base(base,
                                           _TinyTokenizer(),
                                           "unused",
                                           "int4_awq",
                                           dtype="bf16",
                                           device="cpu",
                                           text_dataset=_tiny_text_dataset,
                                           num_samples=2)
    assert _wq(draft.shapes.up)[0]
    assert not _wq(draft.shapes.down)[0] and not _wq(draft.shapes.inject)[0]
    tensors = mtp_mod.export_quantized_mtp_state_dict(draft, "bf16")
    assert tensors["mtp.shapes.up.weight"].dtype == torch.uint8
    assert tensors["mtp.shapes.down.weight"].dtype == torch.bfloat16


def test_llm_lm_head_override(build_quant_config):
    model = _tiny_llama()
    mtq.quantize(model,
                 build_quant_config("nvfp4", lm_head_quantization="fp8"),
                 forward_loop=_calib_ids)
    assert _wq(model.model.layers[0].self_attn.q_proj)[1] == (2, 1)
    lm_en, lm_bits, lm_cal = _wq(model.lm_head)
    assert lm_en and lm_cal and lm_bits == (4, 3)


def test_llm_kv_cache_quantized(build_quant_config):
    model = _tiny_llama()
    mtq.quantize(model,
                 build_quant_config("fp8", kv_cache_quantization="fp8"),
                 forward_loop=_calib_ids)
    attn = model.model.layers[0].self_attn
    assert attn.k_bmm_quantizer.is_enabled and attn.v_bmm_quantizer.is_enabled
    assert attn.q_bmm_quantizer.is_enabled, "q_bmm kept for attention parity"
    assert attn.q_bmm_quantizer.amax is not None


# --------------------------------------------------------------------------- #
# MoE (Qwen3-MoE family; the Qwen3.5 / A3B models share this structure)
# --------------------------------------------------------------------------- #
def test_moe_experts_quantized_router_preserved(build_quant_config):
    model = _tiny_qwen3_moe()
    mtq.quantize(model, build_quant_config("fp8"), forward_loop=_calib_ids)
    names = _enabled_weight_quantizer_names(model)
    assert _quantized(names, "experts"), "expert Linears are quantized"
    assert _quantized(names, "self_attn"), "attention is quantized"
    assert not _quantized(names, "mlp.gate"), "the MoE router stays FP16"


# --------------------------------------------------------------------------- #
# VLM visual towers (every supported family prefix) + mixed precision
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("visual_prefix", [
    "visual",
    "vision_tower",
    "vision_model",
    "multi_modal_projector",
    "mlp1",
    "image_embed",
    "embed_vision",
])
def test_visual_tower_quantized_per_prefix(build_quant_config, visual_prefix):
    model = _MultiModalModel(visual_prefix=visual_prefix)
    mtq.quantize(model,
                 build_quant_config("fp8", visual_quantization="fp8"),
                 forward_loop=_calib_hidden)
    assert _wq(getattr(model, visual_prefix).fc1)[0], visual_prefix


def test_vlm_mixed_precision(build_quant_config):
    """NVFP4 backbone + FP8 visual tower, on one model."""
    model = _MultiModalModel(visual_prefix="visual")
    mtq.quantize(model,
                 build_quant_config("nvfp4", visual_quantization="fp8"),
                 forward_loop=_calib_hidden)
    assert _wq(model.q_proj)[1] == (2, 1)
    assert _wq(model.visual.fc1)[1] == (4, 3)


def test_visual_off_unless_requested(build_quant_config):
    model = _MultiModalModel(visual_prefix="visual")
    mtq.quantize(model, build_quant_config("fp8"), forward_loop=_calib_hidden)
    assert _wq(model.q_proj)[0] and not _wq(model.visual.fc1)[0]


def test_action_expert_stays_unquantized(build_quant_config):
    """Keep Alpamayo action modules in FP16 under LLM NVFP4 quantization."""
    model = _MultiModalModel(with_action=True)

    mtq.quantize(model,
                 build_quant_config("nvfp4", exclude_action=True),
                 forward_loop=_calib_hidden)

    assert _wq(model.q_proj)[0]
    assert not _wq(model.expert.fc1)[0]
    assert not _wq(model.action_in_proj.fc1)[0]
    assert not _wq(model.action_out_proj.fc1)[0]
    assert not _wq(model.action_expert.fc1)[0]


def test_alpamayo_tokenizer_is_built_from_base_vlm(monkeypatch):
    """Extend the base VLM tokenizer with Alpamayo trajectory tokens and drop
    its chat template, so the exported checkpoint selects the native renderer."""
    quantize_mod = importlib.import_module(
        "tensorrt_edgellm.quantization.quantize")
    loaded = {}

    class _Tokenizer:

        def __init__(self):
            self.tokens = {f"base-{index}": index for index in range(10)}

        def __len__(self):
            return len(self.tokens)

        def add_tokens(self, tokens, special_tokens=False):
            del special_tokens
            for token in tokens:
                self.tokens.setdefault(token, len(self.tokens))

        def convert_tokens_to_ids(self, token):
            return self.tokens[token]

    tokenizer = _Tokenizer()
    tokenizer.chat_template = "base chat template"

    def _from_pretrained(reference, **kwargs):
        loaded["reference"] = reference
        loaded["kwargs"] = kwargs
        return tokenizer

    monkeypatch.setattr(quantize_mod, "AutoTokenizer",
                        SimpleNamespace(from_pretrained=_from_pretrained))
    config = {
        "model_type": "alpamayo_r1",
        "vlm_name_or_path": "base-vlm",
        "traj_token_start_idx": 10,
        "traj_vocab_size": 2,
        "vocab_size": 41,
    }

    assert quantize_mod._load_alpamayo_tokenizer(config) is tokenizer

    assert loaded == {
        "reference": "base-vlm",
        "kwargs": {
            "trust_remote_code": True
        },
    }
    assert tokenizer.chat_template is None
    assert len(tokenizer) == 41
    assert tokenizer.convert_tokens_to_ids("<i0>") == 10
    assert tokenizer.convert_tokens_to_ids("<|traj_history_start|>") == 17


def test_alpamayo_forward_bridge_delegates_to_vlm():
    """Calibrate Alpamayo through its VLM forward path."""
    quantize_mod = importlib.import_module(
        "tensorrt_edgellm.quantization.quantize")

    class _VLM:

        def __call__(self, *args, **kwargs):
            return args, kwargs

    class _Alpamayo:
        vlm = _VLM()

    output = quantize_mod._forward_alpamayo_vlm(_Alpamayo(),
                                                "tokens",
                                                use_cache=False)

    assert output == (("tokens", ), {"use_cache": False})


def test_alpamayo_calibration_images_load_from_pil_and_path(tmp_path):
    """Return the same uint8 CHW tensor for a PIL image and an image path."""
    from PIL import Image

    quantize_mod = importlib.import_module(
        "tensorrt_edgellm.quantization.quantize")
    image = Image.new("RGB", (4, 2), (10, 20, 30))
    path = tmp_path / "frame.png"
    image.save(path)

    from_pil = quantize_mod._image_to_chw_tensor(image)
    from_path = quantize_mod._image_to_chw_tensor(str(path))

    assert from_pil.dtype == torch.uint8
    assert from_pil.shape == (3, 2, 4)
    assert torch.equal(from_pil, from_path)
    assert from_pil[:, 0, 0].tolist() == [10, 20, 30]


# --------------------------------------------------------------------------- #
# ASR audio tower
# --------------------------------------------------------------------------- #
def test_asr_audio_tower(build_quant_config):
    model = _MultiModalModel(with_audio=True)
    mtq.quantize(model,
                 build_quant_config("fp8", audio_quantization="fp8"),
                 forward_loop=_calib_hidden)
    assert _wq(
        model.audio_tower.fc1)[0], "audio tower quantized when requested"

    model_off = _MultiModalModel(with_audio=True)
    mtq.quantize(model_off,
                 build_quant_config("fp8"),
                 forward_loop=_calib_hidden)
    assert not _wq(model_off.audio_tower.fc1)[0], "audio off by default"


# --------------------------------------------------------------------------- #
# Omni: visual + audio + Talker CodePredictor, Code2Wav always off
# --------------------------------------------------------------------------- #
def test_omni_mixed_all_modalities(build_quant_config):
    model = _MultiModalModel(visual_prefix="visual",
                             with_audio=True,
                             with_talker=True)
    cfg = build_quant_config("fp8",
                             visual_quantization="fp8",
                             audio_quantization="fp8",
                             cp_quantization="fp8")
    mtq.quantize(model, cfg, forward_loop=_calib_hidden)

    cp = model.talker.code_predictor
    assert _wq(model.visual.fc1)[0], "visual quantized"
    assert _wq(model.audio_tower.fc1)[0], "audio quantized"
    cp_en, _, cp_cal = _wq(cp.q_proj)
    assert cp_en and cp_cal and cp.q_proj.weight_quantizer.axis == 0, \
        "CodePredictor weight is per-channel (axis=0)"
    assert not _wq(cp.down_proj)[0], "CodePredictor down_proj excluded"
    assert not _wq(model.talker.code2wav.fc1)[0], "Code2Wav always off"


def test_code_predictor_nvfp4(build_quant_config):
    """``cp_quantization=nvfp4``: block-quantized CP body, with down_proj and
    the codec embedding tables left alone."""
    model = _MultiModalModel(with_talker=True)
    mtq.quantize(model,
                 build_quant_config("fp8", cp_quantization="nvfp4"),
                 forward_loop=_calib_hidden)
    cp = model.talker.code_predictor
    assert _wq(cp.q_proj)[0], "CodePredictor body quantized"
    assert cp.q_proj.weight_quantizer.block_sizes[-1] == 16, \
        "CodePredictor weight is block-quantized (block size 16)"
    assert not _wq(cp.down_proj)[0], "CodePredictor down_proj excluded"
    assert not _wq(model.talker.code2wav.fc1)[0], "Code2Wav always off"


def test_code_predictor_quantization(build_quant_config):
    """cp_quantization on its own: the CodePredictor is quantized per-channel
    (down_proj excluded, Code2Wav off), and stays untouched when not requested."""
    model = _MultiModalModel(with_talker=True)
    mtq.quantize(model,
                 build_quant_config("fp8", cp_quantization="fp8"),
                 forward_loop=_calib_hidden)
    cp = model.talker.code_predictor
    assert _wq(cp.q_proj)[0] and cp.q_proj.weight_quantizer.axis == 0
    assert not _wq(cp.down_proj)[0]
    assert not _wq(model.talker.code2wav.fc1)[0]

    off = _MultiModalModel(with_talker=True)
    mtq.quantize(off, build_quant_config("fp8"), forward_loop=_calib_hidden)
    assert not _wq(off.talker.code_predictor.q_proj)[0], "cp off by default"


# --------------------------------------------------------------------------- #
# CP calibration loop: text and codec token domains must stay separate
# --------------------------------------------------------------------------- #
_TTS_TEXT_VOCAB = 64
_TTS_CODEC_VOCAB = 32
_TTS_CP_VOCAB = 8
_TTS_CODE_GROUPS = 4
_TTS_TEXT_HIDDEN = 32


class _TTSCodePredictorStub(nn.Module):
    """Records the ids handed to the per-codebook embeddings."""

    def __init__(self):
        super().__init__()
        self.codec_embedding = nn.ModuleList([
            nn.Embedding(_TTS_CP_VOCAB, _DIM)
            for _ in range(_TTS_CODE_GROUPS - 1)
        ])
        self.generate_calls = 0

    def get_input_embeddings(self):
        return self.codec_embedding

    def generate(self, **kwargs):
        self.generate_calls += 1


class _TTSTalkerStub(nn.Module):
    """Qwen3-TTS Talker shape: codec and text tokens live in different tables
    of different sizes, and text must be resized by ``text_projection``."""

    def __init__(self):
        super().__init__()
        self.codec_embedding = nn.Embedding(_TTS_CODEC_VOCAB, _DIM)
        self.text_embedding = nn.Embedding(_TTS_TEXT_VOCAB, _TTS_TEXT_HIDDEN)
        self.text_projection = nn.Linear(_TTS_TEXT_HIDDEN, _DIM)
        self.code_predictor = _TTSCodePredictorStub()
        self.codec_ids_seen = []
        self.codec_embedding.register_forward_pre_hook(
            lambda _m, args: self.codec_ids_seen.append(args[0]))

    @property
    def dtype(self):
        return self.codec_embedding.weight.dtype

    def get_input_embeddings(self):
        return self.codec_embedding

    def get_text_embeddings(self):
        return self.text_embedding

    def forward(self, inputs_embeds=None, **kwargs):
        return SimpleNamespace(hidden_states=((inputs_embeds, ), None))


class _TTSModelStub(nn.Module):
    """Qwen3-TTS has no Thinker, and its talker config has no ``text_config``
    sub-config -- only a flat codec ``vocab_size``."""

    def __init__(self):
        super().__init__()
        self.talker = _TTSTalkerStub()
        self.config = SimpleNamespace(talker_config=SimpleNamespace(
            vocab_size=_TTS_CODEC_VOCAB,
            text_vocab_size=_TTS_TEXT_VOCAB,
            text_hidden_size=_TTS_TEXT_HIDDEN,
            num_code_groups=_TTS_CODE_GROUPS,
            code_predictor_config=SimpleNamespace(
                vocab_size=_TTS_CP_VOCAB, num_code_groups=_TTS_CODE_GROUPS)))


def test_cp_embeddings_stay_unquantized(build_quant_config):
    """The per-codebook lookup tables must never get a weight quantizer.

    ModelOpt >= 0.45 attaches one to ``nn.Embedding`` too, and the exporter
    copies those rows into ``codec_embeddings.safetensors`` verbatim, so an FP8
    table ships at half size and the runtime reads it as fp16 garbage.
    """

    class _CPWithEmbeddings(nn.Module):

        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(_DIM, _DIM, bias=False)
            self.codec_embedding = nn.ModuleList([nn.Embedding(32, _DIM)])

        def forward(self, x):
            index = torch.zeros(1, dtype=torch.long)
            return self.q_proj(x) + self.codec_embedding[0](index)

    model = nn.Module()
    model.talker = nn.Module()
    model.talker.add_module("code_predictor", _CPWithEmbeddings())
    model.forward = model.talker.code_predictor.forward

    mtq.quantize(model,
                 build_quant_config("fp8", cp_quantization="fp8"),
                 forward_loop=lambda m: m(torch.randn(2, _DIM)))

    cp = model.talker.code_predictor
    assert _wq(cp.q_proj)[0], "CP Linear should still be quantized"
    quantizer = getattr(cp.codec_embedding[0], "weight_quantizer", None)
    assert quantizer is None or not quantizer.is_enabled, (
        "CP codec embeddings must stay unquantized -- the exporter copies "
        "them out verbatim")


def test_cp_calibration_keeps_text_and_codec_domains_separate(repo_root):
    """Qwen3-TTS text ids must go through the text table + ``text_projection``,
    never the codec table, and the CP seed token must stay inside codebook 0.

    Text ids above the codec vocab would index out of bounds if the loop
    reused ``get_input_embeddings()`` (the codec table) for text.
    """
    module_path = str(repo_root /
                      'tensorrt_edgellm/quantization/qwen3_cp_loader.py')
    spec = importlib.util.spec_from_file_location("_cp_loader_under_test",
                                                  module_path)
    cp_loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cp_loader)

    model = _TTSModelStub().eval()
    text_ids = torch.tensor([[_TTS_CODEC_VOCAB + 1, _TTS_TEXT_VOCAB - 1]])
    cp_loader.qwen3_cp_calibration_loop(model, [text_ids], num_cp_samples=1)

    assert model.talker.code_predictor.generate_calls == 1
    seen = torch.cat([ids.flatten() for ids in model.talker.codec_ids_seen])
    assert seen.numel() > 0, "codec table never used for the CP seed token"
    assert int(seen.max()) < _TTS_CODEC_VOCAB, (
        "CP seed token must be bounded by the Talker codec table it indexes, "
        "not by a text vocabulary")


# --------------------------------------------------------------------------- #
# Speculative draft models: standalone draft and Qwen3.5-style base+MTP
# --------------------------------------------------------------------------- #
def test_eagle3_draft_model_quantized(build_quant_config):
    draft_mod = importlib.import_module(
        "tensorrt_edgellm.quantization.models.eagle3_draft")
    model = draft_mod.Eagle3DraftModel(_tiny_draft_config()).eval()

    def _calib_draft(draft):
        for _ in range(2):
            input_ids = torch.randint(0, 64, (2, 6))
            target_hidden = torch.randn(2, 6, 3 * _DIM)
            draft_hidden = torch.zeros(2, 6, _DIM)
            draft(input_ids, target_hidden, draft_hidden)

    mtq.quantize(model,
                 build_quant_config("fp8", lm_head_quantization="fp8"),
                 forward_loop=_calib_draft)

    assert _wq(model.layers[0].self_attn.q_proj)[0], "draft attention"
    assert _wq(model.layers[0].mlp.gate_proj)[0], "draft MLP"
    assert _wq(model.lm_head)[0], "draft LM head override"


def test_base_and_mtp_quantized_together(build_quant_config, monkeypatch):
    quantize_mod = importlib.import_module(
        "tensorrt_edgellm.quantization.quantize")
    mtp_mod = importlib.import_module(
        "tensorrt_edgellm.quantization.models.mtp_draft")
    base = _TinyBaseWithHidden().eval()
    tokenizer = _TinyTokenizer()
    seen = {}

    def _load_model(_model_dir, _dtype, device):
        base.to(device)
        return base, tokenizer, None

    def _quantize_mtp_from_base(base_model,
                                tokenizer,
                                model_dir,
                                quantization,
                                lm_head_quantization=None,
                                kv_cache_quantization=None,
                                **_):
        assert not hasattr(base_model.proj, "weight_quantizer"), \
            "MTP must calibrate before base quantization mutates the model"
        draft = mtp_mod.Qwen3_5MtpDraftModel(_tiny_draft_config()).eval().to(
            base_model.device)
        mtp_mod._share_embed_tokens(base_model, draft)

        def _calib_mtp(mtp_draft):
            ids = tokenizer(["qwen3.5 mtp draft"
                             ])["input_ids"].to(base_model.device)
            with torch.no_grad():
                outputs = base_model(ids, output_hidden_states=True)
            mtp_draft(ids, outputs["hidden_states"][-1])

        mtq.quantize(draft,
                     build_quant_config(quantization, lm_head_quantization,
                                        kv_cache_quantization),
                     forward_loop=_calib_mtp)
        seen["mtp_quantized"] = _wq(draft.layers[0].self_attn.q_proj)[0]
        return draft

    def _export_hf_checkpoint(model, export_dir, extra_state_dict=None):
        os.makedirs(export_dir, exist_ok=True)
        seen["extra_keys"] = set(extra_state_dict or {})
        with open(os.path.join(export_dir, "hf_quant_config.json"), "w") as f:
            json.dump({"quantization": {"quant_algo": "FP8"}}, f)

    monkeypatch.setattr(quantize_mod, "_load_model", _load_model)
    monkeypatch.setattr(mtp_mod, "quantize_mtp_from_base",
                        _quantize_mtp_from_base)
    monkeypatch.setattr(quantize_mod, "export_hf_checkpoint",
                        _export_hf_checkpoint)

    with tempfile.TemporaryDirectory() as model_dir, \
            tempfile.TemporaryDirectory() as output_dir:
        with open(os.path.join(model_dir, "config.json"), "w") as f:
            json.dump({"model_type": "qwen3_5"}, f)
        quantize_mod.quantize_and_export(
            model_dir,
            output_dir,
            quantization="fp8",
            lm_head_quantization="fp8",
            dtype="fp16",
            device="cuda" if torch.cuda.is_available() else "cpu",
            text_dataset=_tiny_text_dataset,
            num_samples=2,
        )

    assert seen["mtp_quantized"], "MTP draft was quantized"
    assert _wq(base.proj)[0], "base model was quantized"
    assert any(key.startswith("mtp.") for key in seen["extra_keys"])


def test_quantized_mtp_modules_are_listed_under_mixed_precision():
    """A mixed-precision export lists the quantized draft modules; a uniform one is untouched."""
    mtp_mod = importlib.import_module(
        "tensorrt_edgellm.quantization.models.mtp_draft")
    nvfp4 = {
        "weight": torch.zeros(4, 8, dtype=torch.uint8),
        "weight_scale": torch.zeros(4, 1, dtype=torch.float8_e4m3fn),
        "weight_scale_2": torch.ones(()),
    }
    tensors = {f"mtp.fc.{k}": v for k, v in nvfp4.items()}
    for expert in range(2):
        tensors.update({
            f"mtp.layers.0.mlp.experts.{expert}.up_proj.{k}": v
            for k, v in nvfp4.items()
        })
    tensors["mtp.lm_head.weight"] = torch.zeros(4, 16).to(torch.float8_e4m3fn)
    tensors["mtp.lm_head.weight_scale"] = torch.ones(())
    tensors["mtp.layers.0.mlp.down_proj.weight"] = torch.zeros(
        2, 256, dtype=torch.uint8)
    tensors["mtp.layers.0.mlp.down_proj.weight_scale"] = torch.ones(
        4, 2, dtype=torch.float32)
    tensors["mtp.layers.0.mlp.down_proj.pre_quant_scale"] = torch.ones(
        256, dtype=torch.float16)
    tensors["mtp.norm.weight"] = torch.ones(16)
    tensors["mtp.layers.0.mlp.gate.weight"] = torch.ones(2, 16)
    mixed = {
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.a": {
                    "quant_algo": "FP8"
                }
            }
        }
    }
    uniform = {"quantization": {"quant_algo": "NVFP4"}}
    with tempfile.TemporaryDirectory() as output_dir:
        with open(os.path.join(output_dir, "hf_quant_config.json"), "w") as f:
            json.dump(mixed, f)
        with open(os.path.join(output_dir, "config.json"), "w") as f:
            json.dump({"quantization_config": dict(uniform["quantization"])},
                      f)
        mtp_mod.list_quantized_mtp_layers(output_dir, tensors)
        with open(os.path.join(output_dir, "hf_quant_config.json")) as f:
            layers = json.load(f)["quantization"]["quantized_layers"]
        with open(os.path.join(output_dir, "config.json")) as f:
            config = json.load(f)
    assert layers == {
        "model.a": {
            "quant_algo": "FP8"
        },
        "mtp.fc": {
            "quant_algo": "NVFP4",
            "group_size": 16
        },
        "mtp.layers.0.mlp.experts": {
            "quant_algo": "NVFP4",
            "group_size": 16
        },
        "mtp.layers.0.mlp.down_proj": {
            "quant_algo": "W4A16_AWQ",
            "group_size": 128,
            "has_zero_point": False,
            "pre_quant_scale": True
        },
        "mtp.lm_head": {
            "quant_algo": "FP8"
        },
    }
    assert config == {"quantization_config": uniform["quantization"]}


def _write_index(model_dir, keys):
    with open(os.path.join(model_dir, "model.safetensors.index.json"),
              "w") as f:
        json.dump({"weight_map": {k: "model.safetensors" for k in keys}}, f)


def test_resolve_mtp_dir_distinguishes_absent_from_unreadable():
    """Absence of ``mtp.*`` only counts when the tensor names were readable.

    A directory with no safetensors at all is unknowable, not empty — callers
    that patch loading never write one, so skipping there would silently drop
    MTP quantization for them.
    """
    quantize_mod = importlib.import_module(
        "tensorrt_edgellm.quantization.quantize")
    with tempfile.TemporaryDirectory() as with_mtp, \
            tempfile.TemporaryDirectory() as without_mtp, \
            tempfile.TemporaryDirectory() as unreadable:
        _write_index(with_mtp, ["thinker.mtp.layers.0.fc.weight", "a.weight"])
        _write_index(without_mtp, ["thinker.model.layers.0.fc.weight"])

        assert quantize_mod._has_mtp_weights(with_mtp) is True
        assert quantize_mod._has_mtp_weights(without_mtp) is False
        assert quantize_mod._has_mtp_weights(unreadable) is None

        # Implicit: skip only on confirmed absence; proceed when unknowable.
        assert quantize_mod._resolve_mtp_dir(None, with_mtp) == with_mtp
        assert quantize_mod._resolve_mtp_dir(None, without_mtp) is None
        assert quantize_mod._resolve_mtp_dir(None, unreadable) == unreadable

        # Explicit --mtp_draft_dir asserts the weights are there.
        assert quantize_mod._resolve_mtp_dir(with_mtp, without_mtp) == with_mtp
        for bad in (without_mtp, unreadable, "/nonexistent"):
            with pytest.raises(ValueError, match="mtp_draft_dir"):
                quantize_mod._resolve_mtp_dir(bad, with_mtp)


def test_mtp_moe_detected_under_either_expert_key():
    """``num_experts`` is an attribute_map alias for ``num_local_experts`` on
    some HF configs and absent on others, so both spellings must select the
    sparse-MoE block — otherwise a MoE MTP head is silently built as dense.
    """
    mtp_mod = importlib.import_module(
        "tensorrt_edgellm.quantization.models.mtp_draft")
    base = dict(hidden_size=32,
                intermediate_size=64,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                rms_norm_eps=1e-6,
                vocab_size=64,
                attention_bias=False,
                moe_intermediate_size=16,
                shared_expert_intermediate_size=8,
                num_experts_per_tok=2,
                norm_topk_prob=True,
                rope_theta=10000.0,
                max_position_embeddings=128)
    for key in ("num_experts", "num_local_experts"):
        cfg = SimpleNamespace(**{**base, key: 4})
        mlp = mtp_mod.Qwen3_5MtpDraftModel(cfg).layers[0].mlp
        assert isinstance(mlp, mtp_mod.MtpSparseMoeBlock), key
        assert mlp.num_experts == 4, key
    dense = mtp_mod.Qwen3_5MtpDraftModel(SimpleNamespace(**base)).layers[0].mlp
    assert not isinstance(dense, mtp_mod.MtpSparseMoeBlock)


def test_sub_llm_quantized_detection_covers_awq_gptq():
    """AWQ/GPTQ pack the weight as ``qweight`` and ship no ``weight_scale``.

    Keying only on ``weight_scale`` reads those sub-LLMs as fully FP16 and
    silently drops their quantization on export.
    """
    export_mod = importlib.import_module("tensorrt_edgellm.onnx.cli")
    cases = {
        "nvfp4": (["talker.mlp.down_proj.weight_scale"], True),
        "awq": (["talker.mlp.down_proj.qweight"], True),
        "fp16": (["talker.mlp.down_proj.weight"], False),
        "other_submodel": (["thinker.mlp.down_proj.qweight"], False),
    }
    for name, (keys, expected) in cases.items():
        with tempfile.TemporaryDirectory() as d:
            _write_index(d, keys)
            got = export_mod._sub_llm_has_quantized_weights(d, "talker.")
            assert got is expected, f"{name}: expected {expected}, got {got}"


# --------------------------------------------------------------------------- #
# Full quantize -> export round-trip on a real HF model
# --------------------------------------------------------------------------- #
def test_quantize_and_export_hf_checkpoint(build_quant_config):
    export_hf_checkpoint = pytest.importorskip(
        "modelopt.torch.export").export_hf_checkpoint
    model = _tiny_llama()
    mtq.quantize(model, build_quant_config("fp8"), forward_loop=_calib_ids)
    with tempfile.TemporaryDirectory() as export_dir:
        with torch.inference_mode():
            export_hf_checkpoint(model, export_dir=export_dir)
        files = {os.path.basename(p) for p in glob.glob(export_dir + "/*")}
        assert "hf_quant_config.json" in files
        assert any(f.endswith(".safetensors") for f in files)
        with open(os.path.join(export_dir, "hf_quant_config.json")) as f:
            meta = json.load(f)
        assert meta["quantization"]["quant_algo"] == "FP8"
        assert "lm_head" in meta["quantization"]["exclude_modules"]


# --------------------------------------------------------------------------- #
# Contract guards
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kwargs", [
    {
        "quantization": "bogus"
    },
    {
        "quantization": "fp8",
        "lm_head_quantization": "bogus"
    },
    {
        "quantization": "fp8",
        "kv_cache_quantization": "int4_awq"
    },
    {
        "quantization": "fp8",
        "visual_quantization": "nvfp4"
    },
    {
        "quantization": "fp8",
        "cp_quantization": "bogus"
    },
])
def test_unsupported_methods_raise(build_quant_config, kwargs):
    with pytest.raises(ValueError):
        build_quant_config(**kwargs)


# --------------------------------------------------------------------------- #
# GDN qkvzba scale sharing (hybrid NVFP4)
# --------------------------------------------------------------------------- #
class _TinyGdnMixer(nn.Module):

    def __init__(self):
        super().__init__()
        self.in_proj_qkv = nn.Linear(_DIM, 3 * _DIM, bias=False)
        self.in_proj_z = nn.Linear(_DIM, _DIM, bias=False)
        self.in_proj_b = nn.Linear(_DIM, _DIM, bias=False)
        self.in_proj_a = nn.Linear(_DIM, _DIM, bias=False)

    def forward(self, x):
        return (self.in_proj_qkv(x).sum() + self.in_proj_z(x).sum() +
                self.in_proj_b(x).sum() + self.in_proj_a(x).sum())


class _TinyGdnModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.linear_attn = _TinyGdnMixer()

    def forward(self, x):
        return self.linear_attn(x)


def test_fuse_gdn_qkvzba_scales_unifies_group_amax(build_quant_config):
    from tensorrt_edgellm.quantization.quantize import _share_gdn_qkvzba_scales
    model = _TinyGdnModel().eval()
    cfg = build_quant_config("nvfp4", fuse_gdn_qkvzba_scales=True)
    mtq.quantize(model, cfg, forward_loop=_calib_hidden)
    mixer = model.linear_attn
    projs = (mixer.in_proj_qkv, mixer.in_proj_z, mixer.in_proj_b,
             mixer.in_proj_a)
    for proj in (mixer.in_proj_b, mixer.in_proj_a):
        en, bits, cal = _wq(proj)
        assert en and cal and bits == (2, 1)
    group_wmax = torch.max(
        torch.stack([p.weight_quantizer.amax for p in projs]))
    assert _share_gdn_qkvzba_scales(model) == 1
    for proj in projs:
        assert torch.equal(proj.weight_quantizer.amax, group_wmax)
        assert torch.equal(proj.input_quantizer.amax,
                           mixer.in_proj_qkv.input_quantizer.amax)


def test_fuse_gdn_qkvzba_scales_requires_nvfp4(build_quant_config):
    with pytest.raises(ValueError, match="requires --quantization nvfp4"):
        build_quant_config("fp8", fuse_gdn_qkvzba_scales=True)


def _write_vocoder(parent, name, payload="w", config=True):
    """Create ``<parent>/<name>/`` with a Code2Wav payload."""
    path = os.path.join(parent, name)
    os.makedirs(path, exist_ok=True)
    if config:
        with open(os.path.join(path, "config.yaml"), "w") as f:
            f.write("sample_rate: 24000\n")
    with open(os.path.join(path, "model_weights.pt"), "w") as f:
        f.write(payload)
    return path


def test_vocoder_dir_copied_into_quantized_root():
    """``export_hf_checkpoint`` writes no sidecar directories.

    Without this copy the exporter's Code2Wav stage aborts on a quantized root
    that is otherwise complete, and a ``code2wav/`` source has to land under
    the release name because that is where the exporter looks.
    """
    omni_mod = importlib.import_module(
        "tensorrt_edgellm.quantization.qwen3_omni")
    export_mod = importlib.import_module("tensorrt_edgellm.onnx.cli")

    # An aliased source is normalized to the release name.
    with tempfile.TemporaryDirectory() as src, \
            tempfile.TemporaryDirectory() as out:
        _write_vocoder(src, "code2wav")
        omni_mod._copy_vocoder_dir(src, out)
        copied = os.path.join(out, "codec_decode_online")
        assert sorted(
            os.listdir(copied)) == ["config.yaml", "model_weights.pt"]
        # The exporter finds either spelling.
        assert export_mod._resolve_next_vocoder_dir(src) == os.path.join(
            src, "code2wav")

    # A truncated source is skipped here rather than failing at export.
    with tempfile.TemporaryDirectory() as src, \
            tempfile.TemporaryDirectory() as out:
        _write_vocoder(src, "code2wav", config=False)
        omni_mod._copy_vocoder_dir(src, out)
        assert os.listdir(out) == []

    # No vocoder at all: a no-op, so the unconditional call is safe for every
    # non-Omni model that goes through quantize_and_export.
    with tempfile.TemporaryDirectory() as src, \
            tempfile.TemporaryDirectory() as out:
        omni_mod._copy_vocoder_dir(src, out)
        assert os.listdir(out) == []

    # A leftover destination is replaced, not kept: it is either partial or
    # stale from a run against a different model_dir.
    with tempfile.TemporaryDirectory() as src, \
            tempfile.TemporaryDirectory() as out:
        _write_vocoder(src, "codec_decode_online", payload="new")
        _write_vocoder(out, "codec_decode_online", payload="old")
        omni_mod._copy_vocoder_dir(src, out)
        with open(os.path.join(out, "codec_decode_online",
                               "model_weights.pt")) as f:
            assert f.read() == "new"

    # Quantizing in place must not delete the source.
    with tempfile.TemporaryDirectory() as same:
        _write_vocoder(same, "codec_decode_online")
        omni_mod._copy_vocoder_dir(same, same)
        assert os.path.isfile(
            os.path.join(same, "codec_decode_online", "model_weights.pt"))


# --------------------------------------------------------------------------- #
# Weight-only NVFP4 with the GPTQ calibrator
# --------------------------------------------------------------------------- #


def _quantizes_activations(cfg):
    """True if the resolved config quantizes activations.

    A recipe may omit ``*input_quantizer`` entirely or carry it disabled; both
    mean weight-only. Entries are last-match-wins.
    """
    state = False
    for entry in cfg["quant_cfg"]:
        if not isinstance(entry, dict):
            continue
        if entry.get("quantizer_name") == "*input_quantizer":
            state = entry.get("enable", True) and "cfg" in entry
    return state


def test_nvfp4_a16_gptq_is_weight_only(build_quant_config):
    """Given the nvfp4_a16_gptq recipe, when its config is built, then the
    weights are NVFP4 and no activation quantizer is configured."""
    cfg = build_quant_config("nvfp4_a16_gptq")
    assert cfg["algorithm"] == "gptq"
    entries = cfg["quant_cfg"]
    weight = [
        e for e in entries if isinstance(e, dict)
        and e.get("quantizer_name") == "*weight_quantizer"
    ]
    assert weight and weight[-1]["cfg"]["num_bits"] == (2, 1)
    # Activations stay FP16: an input quantizer here would make this W4A4.
    assert not [
        e for e in entries if isinstance(e, dict)
        and e.get("quantizer_name") == "*input_quantizer"
    ]


def test_nvfp4_a16_gptq_leaves_other_recipes_untouched(build_quant_config):
    """Given the shared backbone recipe map, when nvfp4_a16_gptq is added, then
    every pre-existing recipe still resolves to the same algorithm and the same
    activation-quantization decision."""
    # GPTQ derives from a deep copy, so the stock ModelOpt config it is built
    # from must keep its own calibrator.
    assert mtq.W4A16_NVFP4_CFG["algorithm"] == "max"
    expected_quantizes_activations = {
        "fp8": True,
        "int4_awq": False,
        "nvfp4": True,
        "mxfp8": True,
        "int8_sq": True,
    }
    for method, quantizes in expected_quantizes_activations.items():
        cfg = build_quant_config(method)
        assert cfg["algorithm"] != "gptq", method
        assert _quantizes_activations(cfg) is quantizes, method


def test_nvfp4_a16_gptq_quantizes_weights_only(build_quant_config):
    """Given a dense LLM, when quantized with nvfp4_a16_gptq, then the backbone
    weight quantizers are calibrated NVFP4 and the input quantizers stay off."""
    model = _tiny_llama().cuda()

    def calib(m):
        for _ in range(2):
            m(torch.randint(0, 64, (2, 8)).cuda())

    mtq.quantize(model,
                 build_quant_config("nvfp4_a16_gptq"),
                 forward_loop=calib)
    proj = model.model.layers[0].self_attn.q_proj
    enabled, bits, calibrated = _wq(proj)
    assert enabled and calibrated and bits == (2, 1)
    assert not proj.input_quantizer.is_enabled
    assert not _wq(model.lm_head)[0], "lm_head stays high precision by default"
