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
"""Checkpoint model types served by an implementation registered under another name.

Qwen4 checkpoints (e.g. Qwen4-35B-A3B) publish ``qwen4_moe``; the pinned
Transformers release and the Edge-LLM registries know the architecture as
``qwen4_exp``, the name Qwen3.8-Flash-Next also uses. Configs are renamed when
they are read; checkpoint files are never rewritten.
"""

import copy
from typing import Any, Dict, Mapping

__all__ = ["canonical_config", "canonical_model_type"]

# TODO: temporary. Remove this table and its call sites once the pinned
# Transformers knows qwen4_moe and 0.13.0 renames the implementation to qwen4
# (qwen4_exp then becomes the alias).
# The dense names assume the published dense checkpoints drop ``_moe`` the way
# Qwen3.5 does (``qwen3_5`` / ``qwen3_5_moe``).
_ALIASES: Mapping[str, str] = {
    "qwen4_moe": "qwen4_exp",
    "qwen4_moe_text": "qwen4_exp_text",
    "qwen4_moe_vision": "qwen4_exp_vision",
    "qwen4": "qwen4_exp",
    "qwen4_text": "qwen4_exp_text",
    "qwen4_vision": "qwen4_exp_vision",
}
_SUB_CONFIG_KEYS = ("text_config", "vision_config")


def canonical_model_type(model_type: Any) -> Any:
    """Return the registered name of ``model_type``."""
    return _ALIASES.get(model_type, model_type) if isinstance(
        model_type, str) else model_type


def canonical_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Return ``config`` with its aliased model types renamed.

    Only a config whose root model type is aliased is renamed, together with
    its text and vision sub-configs. Any other config is returned as the same
    object, so ``canonical_config(c) is c`` tells whether a rename happened.
    """
    if canonical_model_type(
            config.get("model_type")) == config.get("model_type"):
        return config
    renamed = copy.deepcopy(config)
    renamed["model_type"] = canonical_model_type(config["model_type"])
    for key in _SUB_CONFIG_KEYS:
        sub_config = renamed.get(key)
        if isinstance(sub_config, dict) and "model_type" in sub_config:
            sub_config["model_type"] = canonical_model_type(
                sub_config["model_type"])
    return renamed
