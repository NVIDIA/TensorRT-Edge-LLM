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
"""LFM3 direct decoder with head-wise attention gates and sandwich norms."""

import tensorrt as trt

from ... import ops
from ...ops import functional as F
from ..lfm2 import modeling_lfm2
from . import configuration


class Lfm3Attention(ops.QKNormDecoderAttention):
    """Global or sliding attention with a separate scalar gate per query head."""

    def __init__(self, ctx: ops.BuildContext, prefix: str, index: int) -> None:
        super().__init__(ctx, prefix, index)
        self.gate_proj = ops.Linear(ctx, self.key("gate_proj"))

    def forward(self, hidden_states, history, rope, ragged):
        cfg = self.cfg
        output, present = F.attention(
            self.packed_qkv(hidden_states),
            history,
            rope,
            ragged,
            num_q_heads=cfg.num_attention_heads,
            num_kv_heads=cfg.num_key_value_heads,
            head_size=cfg.head_dim,
            sliding_window_size=self.sliding_window_size,
            enable_fp8_kv_cache=False,
            qkv_scales=self.weights.qkv_scales(self.prefix),
            **self.attention_kwargs())
        output = output.reshape((0, cfg.num_attention_heads, cfg.head_dim))
        gate = self.gate_proj(hidden_states).sigmoid().reshape(
            (0, cfg.num_attention_heads, 1))
        return self.o_proj((output * gate).reshape(
            (0, cfg.num_attention_heads * cfg.head_dim))), present


class Lfm3DecoderLayer(ops.Module):
    """Convolution or attention followed by a sandwich-normalized SwiGLU."""

    def __init__(self, ctx: ops.BuildContext, index: int) -> None:
        super().__init__(ctx, f"model.layers.{index}")
        self.is_conv = ctx.cfg.layer_types[index] == "conv"
        self.is_sliding = ctx.cfg.attention_type(index) == "sliding_attention"
        self.operator_norm = ops.RMSNorm(ctx, self.key("operator_norm"))
        self.ffn_norm = ops.RMSNorm(ctx, self.key("ffn_norm"))
        self.mlp = ops.GatedMLP(ctx, self.key("feed_forward"))
        self.mixer = (modeling_lfm2.Lfm2ShortConv(ctx, self.key("conv"))
                      if self.is_conv else Lfm3Attention(
                          ctx, self.key("self_attn"), index))
        self.post_operator_norm = self.post_ffn_norm = None
        if ctx.cfg.raw_component.get("use_sandwich_norm", True):
            self.post_operator_norm = ops.RMSNorm(
                ctx, self.key("post_operator_norm"))
            self.post_ffn_norm = ops.RMSNorm(ctx, self.key("post_ffn_norm"))

    def forward(self, hidden_states, history, rope, ragged):
        normalized = self.operator_norm(hidden_states)
        if self.is_conv:
            mixed, present = self.mixer(normalized, history, ragged)
        else:
            selected_rope = rope[0] if self.is_sliding else rope[1]
            mixed, present = self.mixer(normalized, history, selected_rope,
                                        ragged)
        if self.post_operator_norm is not None:
            mixed = self.post_operator_norm(mixed)
        hidden_states = hidden_states + mixed
        output = self.mlp(self.ffn_norm(hidden_states))
        if self.post_ffn_norm is not None:
            output = self.post_ffn_norm(output)
        return hidden_states + output, present


class Lfm3ForCausalLM(modeling_lfm2.Lfm2ForCausalLM):
    """Shared packed LFM execution with independent sliding and global RoPE."""

    decoder_layer_cls = Lfm3DecoderLayer
    configuration = configuration

    def rope_inputs(self):
        return tuple(
            self.add_input(f"rope_rotary_cos_sin_{kind}", trt.float32, (
                -1, self.cfg.head_dim)) for kind in ("sliding", "full"))
