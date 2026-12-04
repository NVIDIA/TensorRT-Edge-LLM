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
"""
Builds dense MLPs in transformers' Qwen4-Exp decoder layers.

transformers 5.17 through 5.23 (and main) build every
``Qwen4ExpTextDecoderLayer`` with ``Qwen4ExpTextSparseMoeBlock``: the config
has no dense switch and defaults to 512 experts. Without this patch the
official dense Qwen4-Exp 4B gets MoE blocks that its dense
``mlp.{gate,up,down}_proj`` weights do not fit, so it cannot be loaded for
calibration.

``apply()`` replaces only ``Qwen4ExpTextDecoderLayer.__init__``, building the
MLP as ``Qwen4ExpTextMLP`` (``intermediate_size``). The rest mirrors the stock
constructor, which is identical in 5.17 through 5.23. The patch is
process-wide: apply it before ``from_pretrained``, and only for a dense
checkpoint. The MTP draft builds its layer from the same class and gets the
dense MLP too.

TODO: remove once transformers supports dense qwen4_exp.
"""

from transformers.models.qwen4_exp import modeling_qwen4_exp as hf


def _dense_decoder_layer_init(self, config, layer_idx):
    super(hf.Qwen4ExpTextDecoderLayer, self).__init__()
    self.layer_type = config.layer_types[layer_idx]
    if self.layer_type == "linear_attention":
        self.linear_attn = hf.Qwen4ExpTextGatedDeltaNet(config, layer_idx)
    else:
        self.self_attn = hf.Qwen4ExpTextAttention(config, layer_idx)
    self.mlp = hf.Qwen4ExpTextMLP(config)
    self.ple = None
    if layer_idx + 1 in config.ple_layer_ids:
        ple_index = config.ple_layer_ids.index(layer_idx + 1)
        self.ple = hf.Qwen4ExpTextPLELayer(config, layer_idx, ple_index)
    self.attn_hyper_connection = hf.Qwen4ExpTextGatedResidual(config)
    self.mlp_hyper_connection = hf.Qwen4ExpTextGatedResidual(config)


def apply() -> None:
    """Build a dense MLP in every Qwen4-Exp decoder layer created afterwards."""
    hf.Qwen4ExpTextDecoderLayer.__init__ = _dense_decoder_layer_init
    print("[WAR] Qwen4-Exp checkpoint declares no experts; building dense "
          "MLP decoder layers")
