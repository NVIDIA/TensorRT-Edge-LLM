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
"""LFM3 layer schedule, proportional RoPE, and FP16 build contract."""

from ...core import contracts
from ..lfm2 import configuration as lfm2


def component_config(root: dict, component: contracts.Component) -> dict:
    if component != contracts.Component.LLM:
        raise ValueError(f"LFM3 has no {component.value} configuration")
    return root


def prepare_text_config(config: dict, root: dict,
                        component: contracts.Component,
                        model_dir: str) -> dict:
    result = lfm2.prepare_text_config(
        config,
        root,
        component,
        model_dir,
        allowed_layer_types=("conv", "full_attention", "sliding_attention"))
    if int(config["conv_L_cache"]) > 8:
        raise ValueError(
            "LFM3 convolution cache width must be between 2 and 8")
    if int(config.get("sliding_window", 0)) <= 0:
        raise ValueError("LFM3 requires a positive sliding attention window")
    rope = config.get("rope_parameters", {})
    normalized = {}
    for kind in ("full_attention", "sliding_attention"):
        if not isinstance(rope.get(kind), dict):
            raise ValueError(
                "LFM3 requires explicit full and sliding RoPE configurations")
        params = dict(rope[kind])
        rope_type = params.get("rope_type", params.get("type", "default"))
        partial = float(params.get("partial_rotary_factor", 1.0))
        if rope_type not in ("default",
                             "proportional") or not 0 < partial <= 1:
            raise ValueError(
                "LFM3 supports default or proportional RoPE with a valid rotary factor"
            )
        if partial < 1:
            params["rope_type"] = params["type"] = "proportional"
        normalized[kind] = params
    result["rope_parameters"] = normalized
    result["use_sliding_window"] = True
    return result


def update_device_config(config, root: dict,
                         component: contracts.Component) -> None:
    lfm2.update_device_config(config, root, component)
    config.attention_layer_types = [
        kind if kind != "conv" else "full_attention"
        for kind in config.raw_layer_types
    ]
    config.rotary_dim_override = config.head_dim


def validate_build(args, components) -> None:
    lfm2.validate_build(args, components, family="LFM3")
