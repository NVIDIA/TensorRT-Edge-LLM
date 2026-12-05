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
"""Packed LFM3-VL vision encoder and image-to-language projector."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ...checkpoint.loader import load_submodule_weights
from ..default.modeling_default import RMSNorm
from ..ops import (is_trt_native_attention_enabled, trt_ragged_attention,
                   vit_attention_plugin)
from ..qwen3_vl.modeling_qwen3_vl_visual import (LayerNorm,
                                                 apply_rotary_pos_emb_vision)


class Lfm3VlSpatialConv(nn.Module):
    """Stateless gated convolution over explicit within-frame neighborhoods."""

    def __init__(self, config: dict):
        super().__init__()
        width = config["hidden_size"]
        self.in_proj = nn.Linear(width, 3 * width, bias=False)
        self.spatial_conv = nn.Conv2d(width,
                                      width,
                                      3,
                                      groups=width,
                                      bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)

    def forward(self, hidden, spatial_indices):
        b, c, x = self.in_proj(hidden).chunk(3, dim=-1)
        gated = b * x
        # Index zero is padding; real patches are one-based and never cross frames.
        padded = torch.cat((torch.zeros_like(gated[:1]), gated), dim=0)
        neighbors = padded[spatial_indices.long()]
        weight = self.spatial_conv.weight.reshape(-1, 9).transpose(0, 1)
        output = (neighbors.float() * weight.float()).sum(dim=1).to(
            hidden.dtype)
        return self.out_proj(c * output)


class Lfm3VlVisionAttention(nn.Module):
    """Bidirectional grouped-query attention independently within each frame."""

    def __init__(self, config: dict):
        super().__init__()
        width = config["hidden_size"]
        self.heads = config["num_attention_heads"]
        self.kv_heads = config["num_key_value_heads"]
        self.head_dim = width // self.heads
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width,
                                self.kv_heads * self.head_dim,
                                bias=False)
        self.v_proj = nn.Linear(width,
                                self.kv_heads * self.head_dim,
                                bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)
        self.q_layernorm = RMSNorm(self.head_dim, config["norm_eps"])
        self.k_layernorm = RMSNorm(self.head_dim, config["norm_eps"])
        self.native = is_trt_native_attention_enabled()

    def forward(self, hidden, rotary, cu_seqlens, max_seqlen_carrier,
                kv_lengths):
        q = self.q_layernorm(
            self.q_proj(hidden).reshape(-1, self.heads, self.head_dim))
        k = self.k_layernorm(
            self.k_proj(hidden).reshape(-1, self.kv_heads, self.head_dim))
        v = self.v_proj(hidden).reshape(-1, self.kv_heads, self.head_dim)
        q, k = apply_rotary_pos_emb_vision(q, k, *rotary)
        k = k.repeat_interleave(self.heads // self.kv_heads, dim=1)
        v = v.repeat_interleave(self.heads // self.kv_heads, dim=1)
        if self.native:
            output = trt_ragged_attention(q,
                                          k,
                                          v,
                                          cu_seqlens,
                                          kv_lengths,
                                          num_heads=self.heads,
                                          head_size=self.head_dim,
                                          attention_scale=self.head_dim**-0.5)
        else:
            output = vit_attention_plugin(q,
                                          k,
                                          v,
                                          cu_seqlens,
                                          max_seqlen_carrier,
                                          num_heads=self.heads,
                                          head_size=self.head_dim,
                                          attention_scale=self.head_dim**-0.5)
        return self.out_proj(output.reshape(-1, self.heads * self.head_dim))


class Lfm3VlMLP(nn.Module):
    """Provider-named SwiGLU projections."""

    def __init__(self, config: dict):
        super().__init__()
        width, intermediate = config["hidden_size"], config[
            "intermediate_size"]
        self.w1 = nn.Linear(width, intermediate, bias=False)
        self.w3 = nn.Linear(width, intermediate, bias=False)
        self.w2 = nn.Linear(intermediate, width, bias=False)

    def forward(self, hidden):
        return self.w2(F.silu(self.w1(hidden)) * self.w3(hidden))


class Lfm3VlVisionLayer(nn.Module):
    """Pre-normalized spatial mixer and SwiGLU residual block."""

    def __init__(self, config: dict, kind: str):
        super().__init__()
        self.is_attention = kind == "full_attention"
        if self.is_attention:
            self.self_attn = Lfm3VlVisionAttention(config)
        else:
            self.conv = Lfm3VlSpatialConv(config)
        self.operator_norm = RMSNorm(config["hidden_size"], config["norm_eps"])
        self.ffn_norm = RMSNorm(config["hidden_size"], config["norm_eps"])
        self.feed_forward = Lfm3VlMLP(config)

    def forward(self, hidden, spatial_indices, rotary, cu_seqlens,
                max_seqlen_carrier, kv_lengths):
        normalized = self.operator_norm(hidden)
        if self.is_attention:
            mixed = self.self_attn(normalized, rotary, cu_seqlens,
                                   max_seqlen_carrier, kv_lengths)
        else:
            mixed = self.conv(normalized, spatial_indices)
        hidden = hidden + mixed
        return hidden + self.feed_forward(self.ffn_norm(hidden))


class Lfm3VlVisionTower(nn.Module):
    """Linear temporal patchifier followed by the visual hybrid encoder."""

    def __init__(self, config: dict):
        super().__init__()
        patch_width = config["in_channels"] * config[
            "temporal_patch_size"] * config["patch_size"]**2
        self.patchifier = nn.Linear(patch_width,
                                    config["hidden_size"],
                                    bias=False)
        self.embedding_norm = RMSNorm(config["hidden_size"],
                                      config["norm_eps"])
        self.layers = nn.ModuleList([
            Lfm3VlVisionLayer(config, kind) for kind in config["layer_types"]
        ])

    def forward(self, hidden, spatial_indices, rotary, cu_seqlens,
                max_seqlen_carrier, kv_lengths):
        hidden = self.embedding_norm(self.patchifier(hidden))
        for layer in self.layers:
            hidden = layer(hidden, spatial_indices, rotary, cu_seqlens,
                           max_seqlen_carrier, kv_lengths)
        return hidden


class Lfm3VlProjector(nn.Module):
    """Normalize individual patches before merging each spatial block."""

    def __init__(self, config: dict):
        super().__init__()
        width = config["vision_config"]["hidden_size"]
        self.merged_width = width * config["downsample_factor"]**2
        self.layer_norm = LayerNorm(width, config["projector_layer_norm_eps"])
        self.linear_1 = nn.Linear(self.merged_width,
                                  config["projector_hidden_size"],
                                  bias=config["projector_bias"])
        self.linear_2 = nn.Linear(config["projector_hidden_size"],
                                  config["text_config"]["hidden_size"],
                                  bias=config["projector_bias"])

    def forward(self, hidden):
        hidden = self.layer_norm(hidden).reshape(-1, self.merged_width)
        return self.linear_2(F.gelu(self.linear_1(hidden)))


class Lfm3VlVisualModel(nn.Module):
    """Packed patch input to language-width visual embeddings."""

    def __init__(self, config: dict):
        super().__init__()
        vision = config["vision_config"]
        if (vision["conv_kernel_size"] != 3
                or vision["spatial_merge_size"] != 2
                or config["downsample_factor"] != 2
                or config["projector_hidden_act"] != "gelu"
                or len(vision["layer_types"]) != vision["num_hidden_layers"]
                or set(vision["layer_types"]) - {"conv", "full_attention"}):
            raise ValueError(
                "LFM3-VL requires 3x3 spatial convolution, 2x2 merging, and GELU projection"
            )
        self.vision_tower = Lfm3VlVisionTower(vision)
        self.multi_modal_projector = Lfm3VlProjector(config)
        self.native = is_trt_native_attention_enabled()

    def forward(self,
                hidden_states,
                rotary_pos_emb,
                cu_seqlens,
                spatial_indices,
                max_seqlen_carrier=None,
                kv_lengths=None):
        angles = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        hidden = self.vision_tower(hidden_states, spatial_indices,
                                   (angles.cos(), angles.sin()), cu_seqlens,
                                   max_seqlen_carrier, kv_lengths)
        return self.multi_modal_projector(hidden)

    def get_onnx_export_args(self, config: dict, device: str):
        """Use explicit spatial neighbors alongside the shared packed attention IO."""
        vision = config["vision_config"]
        patches = 256
        patch_width = vision["in_channels"] * vision[
            "temporal_patch_size"] * vision["patch_size"]**2
        head_dim = vision["hidden_size"] // vision["num_attention_heads"]
        inputs = {
            "hidden_states":
            torch.zeros(patches,
                        patch_width,
                        dtype=torch.float16,
                        device=device),
            "rotary_pos_emb":
            torch.zeros(patches,
                        head_dim // 2,
                        dtype=torch.float32,
                        device=device),
            "cu_seqlens":
            torch.tensor([0, patches], dtype=torch.int32, device=device),
            "spatial_indices":
            torch.zeros(patches, 9, dtype=torch.int32, device=device),
        }
        tokens = 4 * torch.export.Dim("merged_tokens", min=1)
        shapes = {name: {0: tokens} for name in inputs}
        shapes["cu_seqlens"] = {0: torch.export.Dim("batch_p1", min=2)}
        if self.native:
            inputs["kv_lengths"] = torch.tensor([0, patches],
                                                dtype=torch.int32,
                                                device=device)
            shapes["kv_lengths"] = {0: torch.export.Dim("kv_batch_p1", min=2)}
        else:
            inputs["max_seqlen_carrier"] = torch.zeros(patches,
                                                       dtype=torch.int32,
                                                       device=device)
            shapes["max_seqlen_carrier"] = {
                0: torch.export.Dim("max_seqlen", min=1)
            }
        names = ["input", *list(inputs)[1:]]
        return inputs, names, ["output"], shapes


def build_lfm3_vl_visual(config, weights, model_config, dtype=torch.float16):
    """Load only the provider vision tower and projector tensors."""
    if (dtype != torch.float16 or model_config.quant.quant_type != "fp16"
            or any(value != "fp16"
                   for value in model_config.quant.layer_overrides.values())):
        raise ValueError("LFM3-VL vision supports FP16 checkpoints only")
    model = Lfm3VlVisualModel(config).to(dtype=dtype)
    prefixes = ("model.vision_tower.", "model.multi_modal_projector.")
    load_submodule_weights(model,
                           weights,
                           lambda key: key[len("model."):]
                           if key.startswith(prefixes) else None,
                           label="LFM3-VL vision")
    return model.eval()
