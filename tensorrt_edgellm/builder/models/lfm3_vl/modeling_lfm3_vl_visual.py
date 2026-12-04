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
"""LFM3-VL checkpoint-direct vision encoder and projector."""
import numpy as np
import tensorrt as trt

from ... import ops
from ...core import contracts
from ...ops import functional as F


def _linear(ctx, prefix):
    return ops.Linear(ctx, prefix, rank=2, tensor_parallel=False)


class Lfm3VlSpatialConv(ops.Module):
    """Stateless depthwise convolution over frame-local patch neighborhoods."""

    def __init__(self, ctx, prefix, width):
        super().__init__(ctx, prefix)
        self.width = width
        self.in_proj = _linear(ctx, self.key("in_proj"))
        self.out_proj = _linear(ctx, self.key("out_proj"))

    def forward(self, hidden, indices):
        projected = self.in_proj(hidden)
        b, c, x = (projected[..., i * self.width:(i + 1) * self.width]
                   for i in range(3))
        padded = F.concatenate(
            (F.constant(np.zeros((1, self.width), dtype=np.float16)), b * x),
            dim=0)
        neighbors = padded.gather(indices, axis=0).cast(trt.float32)
        parameter = self.weights.fp16_parameter(
            self.key("spatial_conv.weight"))
        weight = F.parameter(parameter.name,
                             parameter.value,
                             "fp16",
                             recipe=parameter.recipe)
        weight = weight.reshape((self.width, 9)).transpose((1, 0)).reshape(
            (1, 9, self.width)).cast(trt.float32)
        convolved = (neighbors * weight).sum(dim=1).cast(trt.float16)
        return self.out_proj(c * convolved)


class Lfm3VlVisionAttention(ops.Module):
    """Q/K-normalized GQA with shared packed-frame vision attention."""

    def __init__(self, ctx, prefix, config):
        super().__init__(ctx, prefix)
        self.heads = config["num_attention_heads"]
        self.kv_heads = config["num_key_value_heads"]
        self.head_dim = config["hidden_size"] // self.heads
        self.q_proj = _linear(ctx, self.key("q_proj"))
        self.k_proj = _linear(ctx, self.key("k_proj"))
        self.v_proj = _linear(ctx, self.key("v_proj"))
        self.out_proj = _linear(ctx, self.key("out_proj"))
        self.q_norm = ops.RMSNorm(ctx,
                                  self.key("q_layernorm"),
                                  config["norm_eps"],
                                  rank=3)
        self.k_norm = ops.RMSNorm(ctx,
                                  self.key("k_layernorm"),
                                  config["norm_eps"],
                                  rank=3)

    def forward(self, hidden, rotary, cu_seqlens, max_seqlen):
        query = self.q_norm(
            self.q_proj(hidden).reshape((0, self.heads, self.head_dim)))
        key = self.k_norm(
            self.k_proj(hidden).reshape((0, self.kv_heads, self.head_dim)))
        value = self.v_proj(hidden).reshape((0, self.kv_heads, self.head_dim))
        head_indices = F.constant(
            np.repeat(np.arange(self.kv_heads, dtype=np.int32),
                      self.heads // self.kv_heads))
        key, value = key.gather(head_indices,
                                axis=1), value.gather(head_indices, axis=1)
        query, key = F.apply_rope(query, key, rotary, self.heads,
                                  self.head_dim)
        output = F.vit_attention(query, key, value, cu_seqlens, max_seqlen,
                                 self.heads, self.head_dim)
        return self.out_proj(output.reshape((0, self.heads * self.head_dim)))


class Lfm3VlVisionLayer(ops.Module):
    """One visual mixer followed by the checkpoint's dense SwiGLU."""

    def __init__(self, ctx, prefix, config, kind):
        super().__init__(ctx, prefix)
        self.attention = kind == "full_attention"
        self.mixer = (Lfm3VlVisionAttention(ctx, self.key("self_attn"), config)
                      if self.attention else Lfm3VlSpatialConv(
                          ctx, self.key("conv"), config["hidden_size"]))
        self.operator_norm = ops.RMSNorm(ctx,
                                         self.key("operator_norm"),
                                         config["norm_eps"],
                                         rank=2)
        self.ffn_norm = ops.RMSNorm(ctx,
                                    self.key("ffn_norm"),
                                    config["norm_eps"],
                                    rank=2)
        self.w1 = _linear(ctx, self.key("feed_forward.w1"))
        self.w3 = _linear(ctx, self.key("feed_forward.w3"))
        self.w2 = _linear(ctx, self.key("feed_forward.w2"))

    def forward(self, hidden, indices, rotary, cu_seqlens, max_seqlen):
        normalized = self.operator_norm(hidden)
        mixed = (self.mixer(normalized, rotary, cu_seqlens, max_seqlen)
                 if self.attention else self.mixer(normalized, indices))
        hidden = hidden + mixed
        normalized = self.ffn_norm(hidden)
        return hidden + self.w2(
            self.w1(normalized).silu() * self.w3(normalized))


class Lfm3VlVisualEncoder(ops.NetworkModule):
    """Packed temporal patches to language-width embeddings."""

    @classmethod
    def from_config(cls, ctx):
        return cls(ctx)

    def __init__(self, ctx):
        super().__init__(ctx, "model")
        quant = ctx.weights.quant
        if (quant.quant_type != "fp16"
                or any(value != "fp16"
                       for value in quant.layer_overrides.values())):
            raise ValueError("LFM3-VL vision supports FP16 checkpoints only")
        self.visual = ctx.bundle.component_dict(contracts.Component.VISUAL)
        config = self.visual
        self.width = config["hidden_size"]
        self.heads = config["num_attention_heads"]
        self.patchifier = _linear(ctx, self.key("vision_tower.patchifier"))
        self.embedding_norm = ops.RMSNorm(
            ctx,
            self.key("vision_tower.embedding_norm"),
            config["norm_eps"],
            rank=2)
        self.layers = [
            Lfm3VlVisionLayer(ctx, self.key(f"vision_tower.layers.{index}"),
                              config, kind)
            for index, kind in enumerate(config["layer_types"])
        ]
        root = ctx.bundle.root
        self.projector_norm = ops.LayerNorm(
            ctx,
            self.key("multi_modal_projector.layer_norm"),
            root["projector_layer_norm_eps"],
            rank=2)
        self.linear_1 = _linear(ctx,
                                self.key("multi_modal_projector.linear_1"))
        self.linear_2 = _linear(ctx,
                                self.key("multi_modal_projector.linear_2"))

    def input_tensors(self):
        config = self.visual
        patch_width = config["in_channels"] * config[
            "temporal_patch_size"] * config["patch_size"]**2
        return {
            "pixels":
            self.add_input("input", trt.float16, (-1, patch_width)),
            "rotary":
            self.add_input("rotary_pos_emb", trt.float32,
                           (-1, self.width // self.heads // 2)),
            "indices":
            self.add_input("spatial_indices", trt.int32, (-1, 9)),
            "cu_seqlens":
            self.add_input("cu_seqlens", trt.int32, (-1, )),
            "max_seqlen":
            self.add_input("max_seqlen_carrier", trt.int32, (-1, )),
        }

    def forward(self, pixels, rotary, indices, cu_seqlens, max_seqlen):
        hidden = self.embedding_norm(self.patchifier(pixels))
        for layer in self.layers:
            hidden = layer(hidden, indices, rotary, cu_seqlens, max_seqlen)
        hidden = self.projector_norm(hidden).reshape((-1, self.width * 4))
        return {"output": self.linear_2(self.linear_1(hidden).gelu())}
