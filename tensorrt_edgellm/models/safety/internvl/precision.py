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
"""Checkpoint admission for Safety FP16/FP8 linear layers."""

import torch

from .... import config as config_module
from ... import linear


def _canonical_key(key: str) -> str:
    key = config_module._normalize_module_name(key).removeprefix("model.")
    return key.removeprefix("vision_model.")


def _validate_fp8(module, name: str, keys: set[str]) -> None:
    if module.weight.dtype != torch.float8_e4m3fn:
        raise ValueError(f"{name}: Safety FP8 weights must use E4M3")
    for attr in ("weight_scale", "input_scale"):
        key = f"{name}.{attr}"
        if key not in keys:
            raise ValueError(f"Missing calibrated Safety FP8 tensor: {key}")
        scale = getattr(module, attr)
        if (scale.ndim != 0 or scale.dtype != torch.float16
                or not torch.isfinite(scale).item() or scale.item() <= 0):
            raise ValueError(
                f"{key}: expected a finite positive FP16 scalar scale")


def _validate_non_linear_precision(model, keys: set[str]) -> None:
    if any(key.endswith((".q_scale", ".k_scale", ".v_scale")) for key in keys):
        raise ValueError("Safety requires FP16 attention and KV cache")
    # Quantized linears own buffers. Embedding, convolution and normalization
    # parameters must not introduce another quantized operation into the graph.
    if any(parameter.dtype not in (torch.float16, torch.float32)
           for parameter in model.parameters()):
        raise ValueError(
            "Safety quantization is limited to FP8 linear buffers")


def _has_tied_head_weight(model, module, name: str, keys: set[str]) -> bool:
    if name != "lm_head" or not isinstance(module, linear.FP16Linear):
        return False
    return model.config.tie_word_embeddings and "embed_tokens.weight" in keys


def _validate_linear_weight(model, module, name: str, keys: set[str]) -> None:
    weight_key = f"{name}.weight"
    if weight_key not in keys:
        if not _has_tied_head_weight(model, module, name, keys):
            raise ValueError(f"Missing Safety linear tensor: {weight_key}")
    expected_shape = (module.out_features, module.in_features)
    if tuple(module.weight.shape) != expected_shape:
        raise ValueError(f"{weight_key}: incompatible Safety linear shape")


def _validate_fp16(module, name: str, keys: set[str]) -> None:
    has_quant_scales = any(f"{name}.{suffix}" in keys
                           for suffix in ("weight_scale", "input_scale"))
    if module.weight.dtype != torch.float16 or has_quant_scales:
        raise ValueError(f"{name}: checkpoint does not match an FP16 linear")


def _validate_linear_precision(module, name: str, keys: set[str]) -> None:
    for suffix in ("weight_scale_inv", "weight_scale_2", "pre_quant_scale"):
        if f"{name}.{suffix}" in keys:
            raise ValueError(f"{name}: unsupported Safety quantization recipe")
    if isinstance(module, linear.FP8Linear):
        _validate_fp8(module, name, keys)
    else:
        _validate_fp16(module, name, keys)


def validate_linears(model, checkpoint_keys) -> None:
    """Reject missing calibration, precision mismatches, and quantized attention.

    Check source keys as well as loaded values: FP8 modules initialize their
    scales to one, so a valid-looking buffer does not prove calibration loaded.
    """
    keys = {_canonical_key(key) for key in checkpoint_keys}
    _validate_non_linear_precision(model, keys)
    for path, module in model.named_modules():
        if not isinstance(module, (linear.FP16Linear, linear.FP8Linear)):
            continue
        name = _canonical_key(path)
        _validate_linear_weight(model, module, name, keys)
        _validate_linear_precision(module, name, keys)
        if module.bias is not None and f"{name}.bias" not in keys:
            raise ValueError(f"Missing Safety linear tensor: {name}.bias")
