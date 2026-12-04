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
"""Gemma4 checkpoint, component, and paired-assistant configuration."""

import json
import math
import os
from dataclasses import replace
from typing import List

from .... import kv_cache_policy
from ...core import contracts

_ASSISTANT_MODEL_TYPES = frozenset(
    ("gemma4_assistant", "gemma4_unified_assistant"))
_TARGET_MODEL_TYPES = frozenset(
    ("gemma4", "gemma4_text", "gemma4_unified", "gemma4_unified_text"))


def bounded_kv_capacities(config, args) -> List[int]:
    """Return per-layer bounded capability within the Gemma4 build limits."""
    if config.model_type not in _TARGET_MODEL_TYPES | _ASSISTANT_MODEL_TYPES:
        return [0] * config.num_hidden_layers
    capacities = [
        kv_cache_policy.layer_capacity(config.attention_type(index),
                                       config.sliding_window_size,
                                       config.engine_role,
                                       shares_target=config.shares_target_kv,
                                       kv_dtype=config.kv_cache_dtype)
        for index in range(config.num_hidden_layers)
    ]
    if any(capacities
           ) and config.sliding_window_size >= args.max_kv_cache_capacity:
        return [0] * config.num_hidden_layers
    return capacities


def bounded_kv_pool_pages(config, args) -> int:
    """Size the target-owned pool using its maximum verification reservation."""
    capacities = bounded_kv_capacities(config, args)
    window = max(capacities, default=0)
    if not window:
        return 0
    speculative = config.engine_role == "base" or config.shares_target_kv
    span = args.max_spec_verify_tokens if speculative else 1
    return kv_cache_policy.bounded_pool_pages(window, args.max_batch_size,
                                              span, span if speculative else 0)


def available_components(root: dict, registered):
    """Return only encoder components represented by this checkpoint."""
    available = set(registered)
    if not isinstance(root.get("vision_config"), dict):
        available.discard(contracts.Component.VISUAL)
    if not isinstance(root.get("audio_config"), dict):
        available.discard(contracts.Component.AUDIO)
    return frozenset(available)


def component_config(root: dict, component: contracts.Component) -> dict:
    if component == contracts.Component.LLM:
        return root
    if component == contracts.Component.VISUAL:
        return root.get("vision_config") or root
    if component == contracts.Component.AUDIO:
        return root.get("audio_config") or root
    raise ValueError(f"Gemma4 has no {component.value} configuration")


def setup_profiles(builder, builder_config, network, args, bundle) -> bool:
    """Install the one-frame minimum required by unified audio runtime."""
    if (args.resolved_component != contracts.Component.AUDIO
            or bundle.root_model_type != "gemma4_unified"):
        return False
    inputs = {
        network.get_input(index).name: network.get_input(index)
        for index in range(network.num_inputs)
    }
    features = inputs.get("input_features")
    if features is None or tuple(int(dim)
                                 for dim in features.shape) != (1, -1, 640):
        raise ValueError(
            "Gemma4 Unified audio network must define input_features [1,T,640]"
        )
    maximum = int(args.max_time_steps)
    if maximum < 1:
        raise ValueError("Gemma4 Unified max_time_steps must be positive")
    optimum = 1 + (maximum - 1) // 2
    profile = builder.create_optimization_profile()
    profile.set_shape("input_features", (1, 1, 640), (1, optimum, 640),
                      (1, maximum, 640))
    builder_config.add_optimization_profile(profile)
    return True


def prepare_text_config(config: dict, root: dict,
                        component: contracts.Component,
                        model_dir: str) -> dict:
    config = dict(config)
    hidden_size = int(config["hidden_size"])
    config.setdefault("partial_rotary_factor", 0.25)
    config.setdefault("attention_scaling", 1.0)
    config.setdefault("embedding_scale", math.sqrt(float(hidden_size)))
    config.setdefault("has_value_norm", True)
    if config.get("sliding_window") is not None:
        config["use_sliding_window"] = True
    if not config.get("layer_types"):
        num_layers = int(config["num_hidden_layers"])
        pattern = int(config.get("sliding_window_pattern", 6) or 6)
        config["layer_types"] = [
            "full_attention" if
            (index + 1) % pattern == 0 else "sliding_attention"
            for index in range(num_layers)
        ]
        config["layer_types"][-1] = "full_attention"
    if not config.get("rope_parameters"):
        config["rope_parameters"] = {
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": 10_000.0,
            },
            "full_attention": {
                "rope_type": "proportional",
                "partial_rotary_factor": 0.25,
                "rope_theta": 1_000_000.0,
            },
        }
    rope_parameters = dict(config["rope_parameters"])
    sliding = dict(rope_parameters["sliding_attention"])
    sliding.setdefault("partial_rotary_factor", 1.0)
    rope_parameters["sliding_attention"] = sliding
    config["rope_parameters"] = rope_parameters
    return config


def normalize_block_draft_config(config) -> None:
    """Select Gemma4's single global-attention contract for block drafts."""
    if (not str(config.model_type).startswith("gemma4")
            or not config.attention_layer_types
            or any(layer_type != "full_attention"
                   for layer_type in config.attention_layer_types)):
        return

    if config.global_head_dim > 0:
        config.head_dim = config.global_head_dim
    if config.num_global_key_value_heads > 0:
        config.num_key_value_heads = config.num_global_key_value_heads

    full_rope = config.full_rope_config or {}
    scaling = full_rope.get("rope_scaling")
    if isinstance(scaling, dict):
        config.rope_scaling = dict(scaling)
    config.rope_theta = float(full_rope.get("rope_theta", config.rope_theta))
    config.partial_rotary_factor = float(
        full_rope.get("partial_rotary_factor", config.partial_rotary_factor))
    config.sliding_rope_config = None
    config.full_rope_config = None
    config.sliding_window_size = -1


def update_device_config(config, root: dict,
                         component: contracts.Component) -> None:
    assistant = str(root.get("model_type", "")) in _ASSISTANT_MODEL_TYPES
    config.assistant_hidden_size = config.hidden_size if assistant else 0
    config.shares_target_kv = assistant
    config.has_own_kv_cache = not assistant
    config.constant_draft_positions = assistant
    config.returns_feedback_hidden = assistant


def _token_id_map(model_dir: str):
    tokenizer_path = os.path.join(model_dir, "tokenizer.json")
    if not os.path.isfile(tokenizer_path):
        raise ValueError(
            "Gemma4 MTP pairing requires tokenizer.json in both checkpoints")
    with open(tokenizer_path) as tokenizer_file:
        tokenizer = json.load(tokenizer_file)
    token_ids = {}
    vocab = tokenizer.get("model", {}).get("vocab", {})
    if isinstance(vocab, dict):
        token_ids.update({
            str(token): int(token_id)
            for token, token_id in vocab.items()
        })
    for entry in tokenizer.get("added_tokens", []):
        content = entry.get("content")
        token_id = entry.get("id")
        if content is not None and token_id is not None:
            token_ids[str(content)] = int(token_id)
    return token_ids


def _kv_sharing_map(target, assistant) -> List[dict]:
    if len(target.attention_layer_types) != target.num_hidden_layers:
        raise ValueError(
            "Gemma4 MTP target layer_types must match num_hidden_layers")
    if len(assistant.attention_layer_types) != assistant.num_hidden_layers:
        raise ValueError(
            "Gemma4 MTP assistant layer_types must match num_hidden_layers")

    first_shared = target.num_hidden_layers - target.num_kv_shared_layers
    if first_shared <= 0 or first_shared > target.num_hidden_layers:
        raise ValueError(
            "Gemma4 MTP target requires a non-empty KV donor prefix")

    sharing_map = []
    for assistant_layer in range(assistant.num_hidden_layers):
        assistant_type = assistant.attention_type(assistant_layer)
        donor = next(
            (target_layer for target_layer in range(first_shared - 1, -1, -1)
             if target.attention_type(target_layer) == assistant_type), None)
        if donor is None:
            raise ValueError(
                "Gemma4 MTP assistant layer "
                f"{assistant_layer} ({assistant_type}) has no compatible "
                "target KV donor")
        if (assistant.layer_num_kv_heads(assistant_layer)
                != target.layer_num_kv_heads(donor)):
            raise ValueError(
                "Gemma4 MTP KV head count mismatch for assistant layer "
                f"{assistant_layer} and target layer {donor}")
        if (assistant.layer_head_dim(assistant_layer)
                != target.layer_head_dim(donor)):
            raise ValueError(
                "Gemma4 MTP KV head dimension mismatch for assistant layer "
                f"{assistant_layer} and target layer {donor}")
        if (assistant_type == "sliding_attention" and
                assistant.sliding_window_size != target.sliding_window_size):
            raise ValueError(
                "Gemma4 MTP target and assistant SWA windows differ")
        target_attention_layer = sum(
            1 for layer_type in target.layer_types[:donor + 1]
            if layer_type == "attention") - 1
        if target_attention_layer < 0:
            raise ValueError(
                f"Gemma4 MTP target layer {donor} is not an attention layer")
        sharing_map.append({
            "assistant_layer": assistant_layer,
            "target_attention_layer": target_attention_layer,
            "target_layer": donor,
            "target_layer_type": assistant_type,
        })
    return sharing_map


def configure_draft(config, *, paired_target=None, **kwargs) -> None:
    """Validate and configure one Gemma4 paired-assistant draft."""
    if paired_target is None:
        raise ValueError("Gemma4 MTP draft requires a target config")
    target = paired_target
    if target.model_type not in _TARGET_MODEL_TYPES:
        raise ValueError(
            "Gemma4 MTP target must use a standard Gemma4 model type")
    if config.root_model_type not in _ASSISTANT_MODEL_TYPES:
        raise ValueError(
            "Gemma4 MTP draft must use a Gemma4 assistant checkpoint")
    if target.hidden_size != config.backbone_hidden_size:
        raise ValueError(
            "Gemma4 MTP hidden size mismatch: target hidden_size="
            f"{target.hidden_size}, assistant backbone_hidden_size="
            f"{config.backbone_hidden_size}")
    if target.vocab_size != config.vocab_size:
        raise ValueError(
            "Gemma4 MTP target and assistant vocabulary sizes differ")
    if config.num_kv_shared_layers != config.num_hidden_layers:
        raise ValueError(
            "Gemma4 MTP assistant requires every layer to share target KV")
    if _token_id_map(target.model_dir) != _token_id_map(config.model_dir):
        raise ValueError(
            "Gemma4 MTP target and assistant tokenizer token IDs differ")
    config.kv_sharing_map = _kv_sharing_map(target, config)
    config.quant = replace(config.quant, kv_cache_quant=target.kv_cache_quant)
