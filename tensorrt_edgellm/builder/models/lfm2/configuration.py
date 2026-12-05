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
"""LFM2 checkpoint configuration and supported direct-build contract."""

from ...core import contracts


def component_config(root: dict, component: contracts.Component) -> dict:
    if component != contracts.Component.LLM:
        raise ValueError(f"LFM2 has no {component.value} configuration")
    return root


def _validate_convolution(config: dict) -> None:
    family = config.get("model_type", "lfm2").upper()
    if (config.get("conv_dim", config["hidden_size"]) != config["hidden_size"]
            or config.get("conv_bias", False)
            or not 1 < int(config.get("conv_L_cache", 0)) <= 64):
        raise ValueError(
            f"{family} requires bias-free hidden-width convolution with a valid cache width"
        )


def prepare_text_config(
    config: dict,
    root: dict,
    component: contracts.Component,
    model_dir: str,
    *,
    allowed_layer_types=("conv", "full_attention")) -> dict:
    family = config.get("model_type", "lfm2").upper()
    result = dict(config)
    if (not config.get("block_use_swiglu", True)
            or config.get("block_auto_adjust_ff_dim", False)
            or config.get("block_ffn_dim_multiplier", 1.0) != 1.0):
        raise ValueError(
            f"{family} requires explicit SwiGLU intermediate dimensions")
    _validate_convolution(config)
    layer_types = config.get("layer_types", [])
    if (len(layer_types) != config["num_hidden_layers"]
            or set(layer_types) - set(allowed_layer_types)):
        raise ValueError(
            f"{family} layer_types must describe every layer using {allowed_layer_types}"
        )
    result["rms_norm_eps"] = float(config["norm_eps"])
    result["hidden_act"] = "silu"
    return result


def update_device_config(config, root: dict,
                         component: contracts.Component) -> None:
    family = config.model_type.upper()
    if config.tp_size != 1:
        raise ValueError(f"{family} checkpoint-direct does not support TP > 1")
    if (config.quant_type != "fp16"
            or config.kv_cache_quant not in (None, "fp16")
            or any(value != "fp16"
                   for value in config.quant.layer_overrides.values())):
        raise ValueError(
            f"{family} checkpoint-direct requires FP16 weights, lm_head and KV cache"
        )
    config.layer_types = [
        "conv" if kind == "conv" else "attention"
        for kind in config.raw_layer_types
    ]


def validate_build(args, components, *, family="LFM2") -> None:
    if args.tp_size != 1:
        raise ValueError(f"{family} checkpoint-direct does not support TP > 1")
    if args.spec_type != "none":
        raise ValueError(
            f"{family} checkpoint-direct does not support speculative decoding"
        )
    if args.max_lora_rank:
        raise ValueError(f"{family} checkpoint-direct does not support LoRA")
    if args.fp8_embedding or args.reduced_vocab_dir:
        raise ValueError(
            f"{family} checkpoint-direct does not support FP8 embeddings or vocabulary reduction"
        )
