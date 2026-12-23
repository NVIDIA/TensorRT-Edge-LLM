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
"""Proposal attention of DFlash V1 drafts, from the checkpoint to the runtime config."""

import json
from types import SimpleNamespace

import pytest

from tensorrt_edgellm.checkpoint.checkpoint_utils import (
    build_runtime_llm_config_dict, load_checkpoint_config_dicts)
from tensorrt_edgellm.config import make_dflash_draft_config
from tensorrt_edgellm.dflash import resolve_dflash_contract
from tensorrt_edgellm.models.dflash.modeling_dflash_draft import \
    DFlashCachedAttention

_SLIDING = ["sliding_attention", "sliding_attention"]
_FULL = ["full_attention", "full_attention"]


def _write_speculators_draft(tmp_path, layer_types=_SLIDING, **root):
    """A two-layer checkpoint in the layout Speculators saves."""
    decoder = {
        "model_type": "qwen3",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": len(layer_types),
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": 128,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6,
        "layer_types": layer_types,
        "use_sliding_window": "sliding_attention" in layer_types,
        "sliding_window": 1024,
    }
    decoder.update(root.pop("decoder", {}))
    config = {
        "architectures": ["DFlashDraftModel"],
        "speculators_model_type": "dflash",
        "aux_hidden_state_layer_ids": [2, 4, 6],
        "block_size": 8,
        "mask_token_id": 100,
        "transformer_layer_config": decoder,
        **root,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    return str(tmp_path)


@pytest.mark.parametrize(
    ("layer_types", "root", "expected"),
    [
        (_SLIDING, {}, True),
        (_SLIDING, {
            "sliding_window_non_causal": True
        }, False),
        (_FULL, {}, False),
        (["sliding_attention", "full_attention"], {}, False),
        (_SLIDING, {
            "decoder": {
                "is_causal": False
            }
        }, False),
        (_FULL, {
            "decoder": {
                "is_causal": True
            }
        }, True),
    ],
)
def test_speculators_draft_keeps_its_training_mask(tmp_path, layer_types, root,
                                                   expected):
    """A DFlash V1 draft runs with the block mask Speculators trained it with."""
    draft_dir = _write_speculators_draft(tmp_path, layer_types, **root)

    contract = resolve_dflash_contract(
        *load_checkpoint_config_dicts(draft_dir))

    assert contract.is_causal is expected


def test_plain_dflash_draft_stays_bidirectional():
    """A DFlash V1 checkpoint that declares nothing keeps the bidirectional block mask."""
    contract = resolve_dflash_contract({"architectures": ["DFlashDraftModel"]},
                                       {
                                           "layer_types": _SLIDING,
                                           "dflash_config": {
                                               "target_layer_ids": [1, 3],
                                               "block_size": 16
                                           }
                                       })

    assert contract.is_causal is False


@pytest.mark.parametrize("non_causal", [False, True])
def test_onnx_export_writes_the_block_mask(tmp_path, non_causal):
    """The ONNX exporter carries the block mask to the runtime config and gives causal rows their own window edge."""
    draft_dir = _write_speculators_draft(tmp_path,
                                         sliding_window_non_causal=non_causal)

    config = make_dflash_draft_config(draft_dir, lambda head_dim: 1.0)
    runtime = build_runtime_llm_config_dict(SimpleNamespace(config=config))
    attention = DFlashCachedAttention(config, 0)

    assert runtime["dflash_config"]["version"] == 1
    assert runtime["dflash_config"]["is_causal"] is not non_causal
    assert attention._contiguous_query_swa is not non_causal


@pytest.mark.parametrize("non_causal", [False, True])
def test_direct_builder_writes_the_block_mask(tmp_path, non_causal):
    """The checkpoint-direct builder carries the block mask to the runtime config."""
    pytest.importorskip("tensorrt")
    from tensorrt_edgellm.builder.core.artifacts.runtime_config import \
        build_runtime_config
    from tensorrt_edgellm.builder.core.builder import BuildArgs
    from tensorrt_edgellm.builder.core.config import DeviceConfig

    draft_dir = _write_speculators_draft(tmp_path,
                                         sliding_window_non_causal=non_causal)

    config = DeviceConfig.from_pretrained(draft_dir)
    args = BuildArgs(model_dir=draft_dir,
                     engine_dir="engine",
                     spec_role="draft",
                     spec_type="dflash",
                     max_spec_draft_tokens=8)
    runtime = build_runtime_config(config, args)

    assert runtime["dflash_config"]["version"] == 1
    assert runtime["dflash_config"]["is_causal"] is not non_causal
