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
"""Per-layer state table the direct builder writes for a Qwen4-Exp stack."""

from types import SimpleNamespace

from tensorrt_edgellm.builder.core.artifacts.runtime_config import _emit_layers
from tensorrt_edgellm.builder.core.config import (LAYER_ATTN, LAYER_GDN,
                                                  DeviceConfig, GdnConfig)
from tensorrt_edgellm.builder.models.qwen4_exp import \
    runtime_config as qwen4_exp_runtime_config


def _qwen4_exp_like_config() -> DeviceConfig:
    cfg = DeviceConfig(model_type="qwen4_exp",
                       root_model_type="qwen4_exp",
                       hidden_size=64,
                       num_hidden_layers=4,
                       num_attention_heads=4,
                       num_key_value_heads=2,
                       head_dim=32,
                       intermediate_size=128,
                       vocab_size=256,
                       rms_norm_eps=1e-6,
                       rope_theta=10000.0,
                       max_position_embeddings=4096)
    cfg.layer_types = [LAYER_GDN, LAYER_GDN, LAYER_GDN, LAYER_ATTN]
    cfg.hc_count = 4
    cfg.gdn_cfg = GdnConfig(num_value_heads=4,
                            num_key_heads=2,
                            key_head_dim=16,
                            value_head_dim=16,
                            conv_kernel=4)
    cfg.ngram_layers = [1, 3]
    cfg.ple_conv_kernel_size, cfg.ngram_size = 4, 3
    return cfg


def test_ngram_layers_carry_their_dilated_conv_state():
    """Given a stack whose n-gram injection sits on a GDN and an attention layer, when
    the direct builder writes the layer table, then exactly those layers carry an
    ngram_conv state of [hc_count * hidden, (kernel - 1) * ngram_size], the only
    place the runtime reads n-gram layers from once a table is present."""
    cfg = _qwen4_exp_like_config()

    layers = _emit_layers(cfg, [0] * cfg.num_hidden_layers)

    carriers = {
        entry["idx"]: state
        for entry in layers
        for state in entry.get("states", ()) if state["kind"] == "ngram_conv"
    }
    assert set(carriers) == {1, 3}
    for state in carriers.values():
        assert state == {
            "kind": "ngram_conv",
            "shape": [4 * 64, (4 - 1) * 3],
            "dtype": "fp16"
        }
    assert [state["kind"]
            for state in layers[1]["states"]] == ["gdn", "conv", "ngram_conv"]


def test_sparse_attention_rows_are_widened_in_the_layer_table():
    """Given a QSA layer whose pool row carries an indexer tail, when the Qwen4-Exp
    runtime config is finalized, then the layer table's KV head_dim is head_dim plus
    the indexer width, matching the engine's past_key_values binding."""
    cfg = _qwen4_exp_like_config()
    cfg.ngram_layers = []
    cfg.indexer_head_dim = 128
    config = {"layers": _emit_layers(cfg, [0] * cfg.num_hidden_layers)}

    qwen4_exp_runtime_config.update_llm_config(
        config, {}, cfg, SimpleNamespace(resolved_spec_role=None))

    assert [
        entry["kv"]["head_dim"] for entry in config["layers"] if "kv" in entry
    ] == [32 + 128]
