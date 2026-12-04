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
"""LFM2 direct network with independent fixed-size convolution histories."""

import numpy as np
import tensorrt as trt

from ... import ops
from ...ops import functional as F
from ...ops import ragged as ragged_ops
from . import configuration


class Lfm2ShortConv(ops.Module):
    """Double-gated depthwise convolution without a recurrent mixer."""

    def __init__(self, ctx: ops.BuildContext, prefix: str) -> None:
        super().__init__(ctx, prefix)
        self.in_proj = ops.Linear(ctx, self.key("in_proj"))
        self.out_proj = ops.Linear(ctx, self.key("out_proj"))
        self.kernel = int(ctx.cfg.raw_component["conv_L_cache"])

    def parameters(self):
        parameter = self.weights.fp16_parameter(self.key("conv.weight"))
        weight = F.parameter(parameter.name,
                             parameter.value,
                             "fp16",
                             recipe=parameter.recipe)
        bias = F.constant(np.zeros(self.cfg.hidden_size, dtype=np.float16),
                          self.key("conv.bias"))
        return weight, bias

    def forward(self, hidden_states, history, ragged):
        projected = self.in_proj(hidden_states)
        width = self.cfg.hidden_size
        b, c, x = (F.slice_last_dim(projected, i * width, width, 2)
                   for i in range(3))
        weight, bias = self.parameters()
        output, present, _ = F.causal_conv1d(b * x,
                                             weight,
                                             bias,
                                             history,
                                             ragged,
                                             groups=width,
                                             padding=self.kernel - 1)
        return self.out_proj(c * output), present


class Lfm2DecoderLayer(ops.Module):
    """One exclusive mixer followed by dense SwiGLU and two residuals."""

    def __init__(self, ctx: ops.BuildContext, index: int) -> None:
        super().__init__(ctx, f"model.layers.{index}")
        self.is_conv = ctx.cfg.layer_types[index] == "conv"
        self.operator_norm = ops.RMSNorm(ctx, self.key("operator_norm"))
        self.ffn_norm = ops.RMSNorm(ctx, self.key("ffn_norm"))
        self.mlp = ops.GatedMLP(ctx, self.key("feed_forward"))
        self.mixer = (Lfm2ShortConv(ctx, self.key("conv"))
                      if self.is_conv else ops.QKNormDecoderAttention(
                          ctx, self.key("self_attn"), index))

    def forward(self, hidden_states, history, rope, ragged):
        normalized = self.operator_norm(hidden_states)
        if self.is_conv:
            mixed, present = self.mixer(normalized, history, ragged)
        else:
            mixed, present = self.mixer(normalized, history, rope, ragged)
        hidden_states = hidden_states + mixed
        return hidden_states + self.mlp(self.ffn_norm(hidden_states)), present


class Lfm2ForCausalLM(ops.NetworkModule):
    """LFM2 runtime I/O and provider-ordered hybrid decoder stack."""

    decoder_layer_cls = Lfm2DecoderLayer
    configuration = configuration

    def __init__(self, ctx: ops.BuildContext) -> None:
        super().__init__(ctx)
        self.configuration.validate_build(ctx.args, ())
        family = ctx.cfg.model_type.upper()
        if ctx.cfg.engine_role != "llm" or ctx.cfg.spec_decode_type != "none":
            raise ValueError(
                f"{family} checkpoint-direct does not support speculative engines"
            )
        if ctx.backend != "edgellm":
            raise ValueError(
                f"{family} checkpoint-direct requires the EdgeLLM backend")
        self.layers = [
            self.decoder_layer_cls(ctx, i)
            for i in range(ctx.cfg.num_hidden_layers)
        ]
        self.norm = ops.RMSNorm(ctx, "model.norm")
        self.lm_head = ops.Linear(ctx, "lm_head")

    def kv_inputs(self):
        cfg = self.cfg
        return [
            self.add_input(
                f"past_key_values_{index}", trt.float16,
                (2, -1, F.KV_PAGE_SIZE, cfg.num_key_value_heads, cfg.head_dim))
            for index in range(cfg.num_attn_layers)
        ]

    def conv_inputs(self):
        # Fixed-state pools retain the engine's slot capacity in both execution profiles.
        shape = (self.ctx.args.max_batch_size, self.cfg.hidden_size,
                 self.cfg.raw_component["conv_L_cache"])
        return [
            self.add_input(f"conv_state_{index}", trt.float16, shape)
            for index in range(self.cfg.layer_types.count("conv"))
        ]

    def rope_inputs(self):
        return self.add_input("rope_rotary_cos_sin", trt.float32,
                              (-1, self.cfg.rotary_dim))

    def input_tensors(self):
        io = {
            "inputs_embeds":
            self.add_input("inputs_embeds", trt.float16,
                           (-1, self.cfg.hidden_size)),
            "past_key_values":
            self.kv_inputs(),
            "conv_states":
            self.conv_inputs(),
            "rope_rotary_cos_sin":
            self.rope_inputs(),
        }
        io.update(
            ragged_ops.add_ragged_decoder_inputs(self.add_input).as_dict())
        return io

    def forward(self, **io):
        ragged = ragged_ops.RaggedDecoderInputs.from_dict(io)
        hidden_states, outputs = io["inputs_embeds"], {}
        attention_index = conv_index = 0
        for layer in self.layers:
            history = (io["conv_states"][conv_index] if layer.is_conv else
                       io["past_key_values"][attention_index])
            hidden_states, present = layer(hidden_states, history,
                                           io["rope_rotary_cos_sin"], ragged)
            if layer.is_conv:
                outputs[f"present_conv_state_{conv_index}"] = present
                conv_index += 1
            else:
                outputs[f"present_key_values_{attention_index}"] = present
                attention_index += 1
        selected = F.gather_token_rows(self.norm(hidden_states),
                                       ragged.logits_indices)
        outputs["logits"] = F.cast(self.lm_head(selected), trt.float32)
        return outputs
