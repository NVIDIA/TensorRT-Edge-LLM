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
import re

import pytest

from tensorrt_edgellm.config import _detect_has_qk_norm


@pytest.mark.parametrize("draft_vocab_size", [None, 64, 128])
def test_dspark_optional_draft_vocab_size(tmp_path, draft_vocab_size):
    from tensorrt_edgellm import config as model_config

    # Given a full-vocabulary or explicitly reduced DSpark checkpoint.
    data = {
        "model_type": "qwen3",
        "hidden_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "intermediate_size": 64,
        "vocab_size": 128,
        "draft_vocab_size": draft_vocab_size,
        "dspark_config": {
            "target_layer_ids": [1]
        }
    }
    (tmp_path / "config.json").write_text(json.dumps(data))
    # When the draft configuration is loaded, then null means full vocabulary.
    config = model_config.make_dspark_draft_config(
        str(tmp_path), default_attention_scale=lambda d: d**-0.5)
    assert config.draft_vocab_size == (128 if draft_vocab_size is None else
                                       draft_vocab_size)
    assert config.reduced_vocab_size == (64
                                         if draft_vocab_size == 64 else None)


# Source paths used by the legacy dtype and schema checks.


def _load_config_source(repo_root):
    with open(repo_root / "tensorrt_edgellm/config.py", "r",
              encoding="utf-8") as f:
        return f.read()


def test_current_export_schema_uses_simple_tp_mapping(repo_root):
    config_src = _load_config_source(repo_root)
    # Mapping is the exporter's in-memory shard coordinate. The serialized
    # world config intentionally omits a top-level parallel_mapping object.
    mapping_match = re.search(
        r"@dataclass\s+class Mapping:.*?(?=\n\n@dataclass)",
        config_src,
        re.DOTALL,
    )
    assert mapping_match is not None, "Expected Mapping dataclass in config.py."

    mapping_fields = re.findall(
        r"^    ([A-Za-z_][A-Za-z0-9_]*)\s*:",
        mapping_match.group(0),
        re.MULTILINE,
    )
    assert mapping_fields == ["world_size", "rank", "tp_size", "tp_rank"]


def _write_index(tmp_path, keys):
    index = {
        "weight_map": {
            key: "model-00001-of-00001.safetensors"
            for key in keys
        }
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    return str(tmp_path)


def test_q_norm_key_detected_for_any_model_type(tmp_path):
    model_dir = _write_index(tmp_path,
                             ["model.layers.0.self_attn.q_norm.weight"])
    assert _detect_has_qk_norm(model_dir, "qwen3")
    assert _detect_has_qk_norm(model_dir)


def test_query_layernorm_key_detected_only_for_hunyuan(tmp_path):
    model_dir = _write_index(
        tmp_path, ["model.layers.0.self_attn.query_layernorm.weight"])
    assert _detect_has_qk_norm(model_dir, "hunyuan_v1_dense")
    # Foreign families without the query_layernorm -> q_norm remap must not
    # report QK-norm (the gammas could never be loaded).
    assert not _detect_has_qk_norm(model_dir, "some_future_model")
    assert not _detect_has_qk_norm(model_dir)


def test_no_norm_keys_detected(tmp_path):
    model_dir = _write_index(tmp_path,
                             ["model.layers.0.self_attn.q_proj.weight"])
    assert not _detect_has_qk_norm(model_dir, "hunyuan_v1_dense")
