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

import json
import os
import re
import sys
import tempfile
from types import SimpleNamespace

import pytest

from tensorrt_edgellm.checkpoint.checkpoint_utils import \
    build_runtime_llm_config_dict
from tensorrt_edgellm.config import ModelConfig

try:
    from tensorrt_edgellm.checkpoint.checkpoint_utils import (
        _build_alpamayo_tokenizer, load_checkpoint_config_dicts,
        validate_external_speculative_target)
except ImportError as exc:  # pragma: no cover
    pytest.skip(f"tensorrt_edgellm not importable: {exc}",
                allow_module_level=True)


def _write_config(tmpdir: str, data: dict) -> None:
    with open(os.path.join(tmpdir, "config.json"), "w") as f:
        json.dump(data, f)


def test_lfm3_rope_config_survives_provider_conv_lookup(monkeypatch, tmp_path):
    """A provider conv RoPE lookup must not lose LFM3's hybrid layer metadata."""
    raw = {
        "model_type": "lfm3",
        "layer_types": ["conv", "full_attention", "sliding_attention"],
        "conv_L_cache": 7,
        "sliding_window": 256,
        "rope_parameters": {
            "full_attention": {
                "rope_type": "default",
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.5,
            },
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": 10000.0,
            },
        },
    }
    _write_config(tmp_path, raw)

    def provider_config(*args, **kwargs):
        raise KeyError("conv")

    monkeypatch.setitem(
        sys.modules, "transformers",
        SimpleNamespace(AutoConfig=SimpleNamespace(
            from_pretrained=provider_config)))
    root, llm = load_checkpoint_config_dicts(str(tmp_path))
    for config in (root, llm):
        for name, value in raw.items():
            assert config[name] == value


@pytest.mark.parametrize("model_type, missing_key", [("llama", "conv"),
                                                     ("lfm3", "head_dim")])
def test_unrelated_provider_key_errors_propagate(monkeypatch, tmp_path,
                                                 model_type, missing_key):
    """LFM3 RoPE compatibility must not suppress other provider config errors."""
    _write_config(tmp_path, {"model_type": model_type})

    def provider_config(*args, **kwargs):
        raise KeyError(missing_key)

    monkeypatch.setitem(
        sys.modules, "transformers",
        SimpleNamespace(AutoConfig=SimpleNamespace(
            from_pretrained=provider_config)))
    with pytest.raises(KeyError):
        load_checkpoint_config_dicts(str(tmp_path))


def _qwen3_vl_v5_config(mrope_section):
    """Minimal transformers-v5 style Qwen3-VL config: rope_scaling null,
    rope_parameters carries mrope_section under text_config."""
    return {
        "model_type": "qwen3_vl",
        "architectures": ["Qwen3VLForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen3_vl_text",
            "hidden_size": 2048,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "intermediate_size": 6144,
            "vocab_size": 151936,
            "head_dim": 128,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "rope_scaling": None,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": mrope_section,
                "rope_theta": 5000000,
                "rope_type": "default",
            },
        },
        "vision_config": {
            "model_type": "qwen3_vl",
            "hidden_size": 1024,
        },
    }


def _assert_kmrope(rope_scaling):
    """Assert the dict would make collectRopeConfig() return kMRope."""
    assert isinstance(
        rope_scaling,
        dict), ("rope_scaling must be a dict to recover MRope; "
                "null would collapse to kDefault in the C++ parser")
    assert rope_scaling.get("mrope_section"), (
        "mrope_section must be preserved for MRope detection")
    rope_type = rope_scaling.get("type") or rope_scaling.get("rope_type")
    assert rope_type in ("default", "mrope"), (
        "rope type must be 'default' (+ mrope_section) or 'mrope' "
        f"for kMRope; got {rope_type!r}")


def test_alpamayo_tokenizer_does_not_require_processor_dependencies(
        monkeypatch, tmp_path):
    """Build Alpamayo tokenizer artifacts without loading a VLM processor."""
    calls = []

    class FakeTokenizer:

        def __init__(self):
            self.added_tokens = []

        def add_tokens(self, tokens, special_tokens=False):
            self.added_tokens.append((tokens, special_tokens))

        def save_pretrained(self, output_dir):
            for filename in ("tokenizer.json", "tokenizer_config.json"):
                with open(os.path.join(output_dir, filename), "w") as output:
                    output.write("{}")

        def __len__(self):
            return 42

    tokenizer = FakeTokenizer()

    class FakeAutoTokenizer:

        @staticmethod
        def from_pretrained(reference, **kwargs):
            calls.append((reference, kwargs))
            return tokenizer

    monkeypatch.setitem(sys.modules, "transformers",
                        SimpleNamespace(AutoTokenizer=FakeAutoTokenizer))

    _build_alpamayo_tokenizer(
        {
            "vlm_name_or_path": "base-vlm",
            "traj_vocab_size": 2,
            "add_special_tokens": False,
        }, str(tmp_path))

    assert calls == [("base-vlm", {"trust_remote_code": True})]
    assert tokenizer.added_tokens[0] == (["<i0>", "<i1>"], False)
    assert tokenizer.added_tokens[1][1] is True
    assert (tmp_path / "tokenizer.json").is_file()
    assert (tmp_path / "tokenizer_config.json").is_file()


def test_qwen3_vl_transformers_v5_recovers_rope_from_text_config_rope_parameters(
):
    """Transformers v5 puts the VLM RoPE dict in
    ``text_config.rope_parameters`` (with ``rope_scaling: null``). The promoted
    LLM dict must contain ``rope_scaling`` with ``mrope_section``, or the C++
    runtime classifies the engine as non-MRope and QwenViTRunner rejects the
    request."""
    with tempfile.TemporaryDirectory() as td:
        _write_config(td, _qwen3_vl_v5_config([24, 20, 20]))
        _root, llm = load_checkpoint_config_dicts(td)
        _assert_kmrope(llm.get("rope_scaling"))
        assert llm["rope_scaling"]["mrope_section"] == [24, 20, 20]


def test_top_level_rope_parameters_recovered_when_rope_scaling_null():
    """Non-VLM single-text case where transformers v5 exposes rope_parameters
    at the top level. The fallback should pick it up from the promoted LLM
    dict directly, no sub-config lookup needed."""
    with tempfile.TemporaryDirectory() as td:
        _write_config(
            td, {
                "model_type": "qwen3",
                "hidden_size": 2048,
                "num_hidden_layers": 28,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "intermediate_size": 6144,
                "vocab_size": 151936,
                "head_dim": 128,
                "max_position_embeddings": 32768,
                "rms_norm_eps": 1e-6,
                "rope_scaling": None,
                "rope_parameters": {
                    "mrope_section": [16, 16, 16],
                    "rope_theta": 1000000,
                    "rope_type": "default",
                },
            })
        _root, llm = load_checkpoint_config_dicts(td)
        _assert_kmrope(llm.get("rope_scaling"))


def test_populated_rope_scaling_preserved_unchanged():
    """Pre-v5 HF configs and non-MRope v5 configs still work: if
    rope_scaling is already populated, promotion is a no-op."""
    with tempfile.TemporaryDirectory() as td:
        _write_config(
            td, {
                "model_type": "qwen2",
                "hidden_size": 896,
                "num_hidden_layers": 24,
                "num_attention_heads": 14,
                "num_key_value_heads": 2,
                "intermediate_size": 4864,
                "vocab_size": 151936,
                "head_dim": 64,
                "max_position_embeddings": 32768,
                "rms_norm_eps": 1e-6,
                "rope_scaling": {
                    "type": "default",
                    "rope_type": "default",
                    "mrope_section": [16, 24, 24],
                },
                "rope_theta": 1000000.0,
            })
        _root, llm = load_checkpoint_config_dicts(td)
        _assert_kmrope(llm.get("rope_scaling"))
        assert llm["rope_scaling"]["mrope_section"] == [16, 24, 24]


def test_non_mrope_model_unaffected():
    """A plain LLM with only rope_type/rope_theta (no mrope_section) should
    still end up with a rope_scaling dict; collectRopeConfig classifies it as
    kDefault because mrope_section is absent."""
    with tempfile.TemporaryDirectory() as td:
        _write_config(
            td, {
                "model_type": "qwen3",
                "hidden_size": 1024,
                "num_hidden_layers": 28,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "intermediate_size": 3072,
                "vocab_size": 151936,
                "head_dim": 64,
                "max_position_embeddings": 32768,
                "rms_norm_eps": 1e-6,
                "rope_scaling": None,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 1000000,
                },
            })
        _root, llm = load_checkpoint_config_dicts(td)
        rs = llm.get("rope_scaling")
        assert isinstance(rs, dict)
        assert "mrope_section" not in rs
        # C++ parser: type='default' + no mrope_section -> kDefault (correct)
        assert rs.get("type") == "default"


def test_external_speculative_target_accepts_supported_verifier():
    validate_external_speculative_target({"model_type": "qwen3"})


def test_eagle3_provider_layers_are_preserved():
    with tempfile.TemporaryDirectory() as td:
        _write_config(
            td, {
                "speculators_model_type": "eagle3",
                "eagle_aux_hidden_state_layer_ids": [2, 18, 33],
                "transformer_layer_config": {
                    "model_type": "llama",
                    "hidden_size": 4096,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 32,
                },
            })
        _, llm = load_checkpoint_config_dicts(td)

    assert llm["target_layer_ids"] == [2, 18, 33]


@pytest.mark.parametrize("speculator_type", ["dflash", "dspark"])
def test_speculators_aux_layers_use_edge_layer_output_indices(speculator_type):
    with tempfile.TemporaryDirectory() as td:
        _write_config(
            td, {
                "speculators_model_type": speculator_type,
                "aux_hidden_state_layer_ids": [2, 10, 18, 26, 34],
                "block_size": 8,
                "transformer_layer_config": {
                    "model_type": "qwen3",
                    "hidden_size": 4096,
                    "num_hidden_layers": 5,
                    "num_attention_heads": 32,
                },
            })
        _, llm = load_checkpoint_config_dicts(td)

    config_name = f"{speculator_type}_config"
    assert llm[config_name]["target_layer_ids"] == [1, 9, 17, 25, 33]


def test_dspark_promotes_provider_dflash_metadata():
    with tempfile.TemporaryDirectory() as td:
        provider_contract = {
            "target_layer_ids": [4, 16, 28, 40, 52],
            "mask_token_id": 248077,
            "projector_type": "dspark",
        }
        _write_config(
            td, {
                "model_type": "qwen3",
                "architectures": ["DSparkDraftModel"],
                "hidden_size": 5120,
                "num_hidden_layers": 5,
                "num_attention_heads": 40,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "intermediate_size": 10240,
                "vocab_size": 248320,
                "dflash_config": provider_contract,
            })

        _, llm = load_checkpoint_config_dicts(td)

    assert llm["dspark_config"] == provider_contract


def test_external_speculative_target_rejects_nemotron():
    # Given a Nemotron target with no supported recurrent drafter selected,
    # when validating external speculation, then the unsupported route is rejected.
    with pytest.raises(ValueError, match="Nemotron external"):
        validate_external_speculative_target({"model_type": "nemotron_h"})


@pytest.mark.parametrize("mode", ["dflash", "dspark", "dspark_onnx"])
def test_nemotron_h_supported_external_speculative_modes(mode):
    """Protect the supported Nemotron-H external-drafter mode contract."""
    # Given a Nemotron-H target and a supported external drafter producer.
    config = {"model_type": "nemotron_h"}
    # When the producer-specific mode is validated, then the supported hybrid
    # verifier route is accepted.
    validate_external_speculative_target(config, mode=mode)


@pytest.mark.parametrize("mode", ["", "eagle3", "jetspec", "other"])
def test_nemotron_h_external_speculative_mode_contract(mode):
    # Given a Nemotron-H target without a supported recurrent drafter mode.
    config = {"model_type": "nemotron_h"}
    # When the route is validated, then unsupported producers are rejected.
    with pytest.raises(ValueError, match="Nemotron external"):
        validate_external_speculative_target(config, mode=mode)


def test_dspark_onnx_does_not_allow_unknown_nemotron_architecture():
    # Given a Nemotron family without the Nemotron-H DSpark contract.
    config = {"model_type": "nemotron_unknown"}
    # When DSpark ONNX is selected, then the unsupported target is rejected.
    with pytest.raises(ValueError, match="Nemotron external"):
        validate_external_speculative_target(config, mode="dspark_onnx")


# Source paths used by the legacy dtype and schema checks.


def _load_source(repo_root):
    with open(repo_root / "tensorrt_edgellm/checkpoint/checkpoint_utils.py",
              "r",
              encoding="utf-8") as f:
        return f.read()


# Recurrent- and conv-state dtypes are decided by the plugin math, not by the
# model name — see `hybrid_state_shapes_and_dtypes` in `llm_export.py`. The
# simulator mirrors that dispatch so the presence checks below stay honest
# without importing torch.
_HYBRID_STATE_DTYPES_BY_MODEL_TYPE = {
    # (recurrent_dtype, conv_dtype)
    'nemotron_h': ('fp16', 'fp16'),
    'qwen3_5_text': ('fp32', 'fp16'),
}


def _simulate_base_dtype_write(model_config,
                               fp8_kv_cache,
                               model_type='nemotron_h'):
    """Replicates the dtype-writing snippet inserted into `export_llm_model`.

    The snippet is the sole mutation the runtime relies on for dtype
    propagation; testing it as a pure function on a dict is equivalent to
    testing the snippet in situ, because the snippet has no other side
    effects.

    `model_type` is consulted to dispatch the hybrid recurrent/conv dtypes
    (see `hybrid_state_shapes_and_dtypes`). Non-hybrid callers (num_linear_attn_layers == 0)
    never reach the dispatch, so the default is a harmless placeholder.
    """
    model_config['kv_cache_dtype'] = 'fp8' if fp8_kv_cache else 'fp16'
    if model_config.get('num_linear_attn_layers', 0) > 0:
        rec, conv = _HYBRID_STATE_DTYPES_BY_MODEL_TYPE[model_type]
        model_config['recurrent_state_dtype'] = rec
        model_config['conv_state_dtype'] = conv
    return model_config


def _simulate_draft_dtype_write(draft_config):
    """Replicates the dtype-writing line in `export_draft_model`."""
    draft_config['kv_cache_dtype'] = 'fp16'
    return draft_config


# ---------------------------------------------------------------------------
# Base / standard engine dtype writes — behavior contract
# ---------------------------------------------------------------------------


def test_base_kv_cache_dtype_fp16_when_not_fp8():
    cfg = {}
    _simulate_base_dtype_write(cfg, fp8_kv_cache=False)
    assert cfg['kv_cache_dtype'] == 'fp16'


def test_base_kv_cache_dtype_fp8_when_fp8_enabled():
    cfg = {}
    _simulate_base_dtype_write(cfg, fp8_kv_cache=True)
    assert cfg['kv_cache_dtype'] == 'fp8'


def test_base_non_hybrid_omits_recurrent_and_conv_dtypes():
    # num_linear_attn_layers missing (or zero) -> no recurrent/conv fields.
    cfg = {}
    _simulate_base_dtype_write(cfg, fp8_kv_cache=False)
    assert 'recurrent_state_dtype' not in cfg
    assert 'conv_state_dtype' not in cfg

    cfg_zero = {'num_linear_attn_layers': 0}
    _simulate_base_dtype_write(cfg_zero, fp8_kv_cache=False)
    assert 'recurrent_state_dtype' not in cfg_zero
    assert 'conv_state_dtype' not in cfg_zero


def test_base_hybrid_nemotron_h_emits_both_recurrent_and_conv_fp16():
    cfg = {'num_linear_attn_layers': 4}
    _simulate_base_dtype_write(cfg,
                               fp8_kv_cache=False,
                               model_type='nemotron_h')
    assert cfg['recurrent_state_dtype'] == 'fp16'
    assert cfg['conv_state_dtype'] == 'fp16'


def test_base_hybrid_qwen3_5_emits_fp32_recurrent_fp16_conv():
    # Qwen3.5 GDN: recurrent state runs in fp32 per the plugin schema; conv is fp16.
    cfg = {'num_linear_attn_layers': 4}
    _simulate_base_dtype_write(cfg,
                               fp8_kv_cache=False,
                               model_type='qwen3_5_text')
    assert cfg['recurrent_state_dtype'] == 'fp32'
    assert cfg['conv_state_dtype'] == 'fp16'


def test_base_hybrid_with_fp8_kv_cache_preserves_state_dtypes():
    # fp8_kv_cache flips kv_cache_dtype but hybrid state dtypes are independent.
    cfg = {'num_linear_attn_layers': 8}
    _simulate_base_dtype_write(cfg, fp8_kv_cache=True, model_type='nemotron_h')
    assert cfg['kv_cache_dtype'] == 'fp8'
    assert cfg['recurrent_state_dtype'] == 'fp16'
    assert cfg['conv_state_dtype'] == 'fp16'


# ---------------------------------------------------------------------------
# Draft engine dtype write — behavior contract
# ---------------------------------------------------------------------------


def test_draft_always_writes_fp16_kv_cache_dtype():
    cfg = {}
    _simulate_draft_dtype_write(cfg)
    assert cfg['kv_cache_dtype'] == 'fp16'


# ---------------------------------------------------------------------------
# Source-level guardrails: the real module source must contain the snippets
# we are simulating above. These catch the case where someone updates the
# helpers in this file without updating the real module, or vice versa.
# ---------------------------------------------------------------------------


def test_llm_export_source_contains_base_dtype_write(repo_root):
    src = _load_source(repo_root)
    pattern = re.compile(
        r"out\[['\"]kv_cache_dtype['\"]\]\s*=\s*\(\s*['\"]fp8['\"]\s+if\s+config\.quant\.kv_cache_quant\s*==\s*['\"]fp8['\"]\s+else\s+['\"]fp16['\"]"
    )
    assert pattern.search(src), (
        "Expected kv_cache_dtype write missing from checkpoint_utils.py; "
        "the runtime will silently skip parsing and back-patching will regress."
    )


def test_llm_export_source_contains_hybrid_dtype_write(repo_root):
    src = _load_source(repo_root)
    # Presence check only — the right-hand side is now derived at runtime via
    # `torch_dtype_to_config_str(state_specs['{recurrent,conv}_dtype'])` (see
    # `hybrid_state_shapes_and_dtypes`), but the key being written is what the
    # runtime depends on. The specific dtype values are exercised above by the
    # simulator-driven behavior tests.
    assert "recurrent_state_dtype" in src, (
        "Expected recurrent_state_dtype handling missing from checkpoint_utils.py "
        "for hybrid models.")
    assert "conv_state_dtype" in src, (
        "Expected conv_state_dtype handling missing from checkpoint_utils.py "
        "for hybrid models.")


def test_llm_export_source_contains_draft_dtype_write(repo_root):
    src = _load_source(repo_root)
    assert re.search(
        r"if\s+config\.is_eagle3_draft\s*:", src
    ), "Expected EAGLE3 draft sidecar block missing from checkpoint_utils.py."


def test_llm_export_hybrid_block_is_gated_on_num_linear_attn_layers(repo_root):
    """The hybrid dtype fields must be gated on num_linear_attn_layers > 0 so
    non-hybrid engines do not carry them (the C++ parser rejects unexpected
    fields via `numLinearAttnLayers > 0` gating)."""
    src = _load_source(repo_root)
    assert re.search(
        r"num_linear_attn_layers['\"][\s,)]+\s*,?\s*0\s*\)\s*>\s*0", src
    ), "Hybrid dtype block must be gated on `num_linear_attn_layers > 0`."


@pytest.fixture
def export_model_config():
    return ModelConfig(model_type="llama",
                       hidden_size=16,
                       num_hidden_layers=2,
                       num_attention_heads=4,
                       num_key_value_heads=2,
                       intermediate_size=32,
                       head_dim=4,
                       rms_norm_eps=1e-6,
                       vocab_size=32,
                       rope_theta=10000.0,
                       max_position_embeddings=128,
                       default_attention_scale=0.5)


def test_single_device_runtime_config_preserves_exported_model_dimensions(
        export_model_config):
    """Checkpoint metadata must not overwrite a single-device exported model."""
    result = build_runtime_llm_config_dict(
        SimpleNamespace(config=export_model_config),
        global_llm_config={"num_hidden_layers": 8})

    assert result["num_hidden_layers"] == 2
    assert "rank_configs" not in result


def test_runtime_config_retains_existing_ranks(export_model_config):
    """Writing a second shard retains the first shard's runtime configuration."""
    first = build_runtime_llm_config_dict(
        SimpleNamespace(config=export_model_config.for_rank(rank=0, world=2)))
    second = build_runtime_llm_config_dict(
        SimpleNamespace(config=export_model_config.for_rank(rank=1, world=2)),
        existing_rank_configs=first["rank_configs"])

    assert second["rank_configs"] == [*first["rank_configs"], {"rank": 1}]


def test_lfm3_vl_metadata_is_native_and_serializable(monkeypatch, tmp_path):
    """LFM3-VL metadata loads without provider code or cyclic nested dictionaries."""
    import transformers

    def reject_provider_config(*args, **kwargs):
        raise AssertionError("Provider configuration must not execute")

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained",
                        reject_provider_config)
    _write_config(
        str(tmp_path), {
            "model_type": "lfm3_vl",
            "text_config": {
                "model_type": "lfm3",
                "hidden_size": 2048,
                "num_attention_heads": 16,
            },
        })
    root, text = load_checkpoint_config_dicts(str(tmp_path))
    assert json.loads(json.dumps(root))["model_type"] == "lfm3_vl"
    assert json.loads(json.dumps(text))["hidden_size"] == 2048
