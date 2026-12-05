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
"""LFM3 decoder with gated attention and independent convolution history."""

from __future__ import annotations

import typing

import torch
from torch import nn

from ... import config as model_config
from .. import linear, ops
from ..default import modeling_default
from ..lfm2 import modeling_lfm2


class Lfm3Attention(nn.Module):
    """Sliding or global GQA with a sigmoid output gate per query head."""

    def __init__(self, config: model_config.ModelConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.is_sliding = config.layer_types[layer_idx] == "sliding_attention"
        prefix = f"layers.{layer_idx}.self_attn"
        for name, heads in (("q_proj", config.num_attention_heads),
                            ("k_proj", config.num_key_value_heads),
                            ("v_proj", config.num_key_value_heads)):
            self.add_module(
                name,
                linear.make_linear(config,
                                   config.hidden_size,
                                   heads * config.head_dim,
                                   bias=False,
                                   module_name=f"{prefix}.{name}"))
        self.q_norm = modeling_default.RMSNorm(config.head_dim,
                                               config.rms_norm_eps)
        self.k_norm = modeling_default.RMSNorm(config.head_dim,
                                               config.rms_norm_eps)
        self.gate_proj = linear.make_linear(config,
                                            config.hidden_size,
                                            config.num_attention_heads,
                                            bias=False,
                                            module_name=f"{prefix}.gate_proj")
        self.o_proj = linear.make_linear(config,
                                         config.num_attention_heads *
                                         config.head_dim,
                                         config.hidden_size,
                                         bias=False,
                                         module_name=f"{prefix}.o_proj")

    def forward(self, hidden: torch.Tensor, state: torch.Tensor,
                metadata: dict) -> typing.Tuple[torch.Tensor, torch.Tensor]:
        cfg = self.config
        q = self.q_norm(
            self.q_proj(hidden).reshape(-1, cfg.num_attention_heads,
                                        cfg.head_dim)).flatten(1)
        k = self.k_norm(
            self.k_proj(hidden).reshape(-1, cfg.num_key_value_heads,
                                        cfg.head_dim)).flatten(1)
        qkv = torch.cat((q, k, self.v_proj(hidden)), dim=-1)
        sliding_rope, full_rope = metadata["rope_rotary_cos_sin"]
        output, present = ops.attention_plugin(
            qkv,
            state,
            metadata["query_lengths"],
            sliding_rope if self.is_sliding else full_rope,
            metadata["past_lengths"],
            metadata["kv_page_table"],
            num_q_heads=cfg.num_attention_heads,
            num_kv_heads=cfg.num_key_value_heads,
            head_size=cfg.head_dim,
            sliding_window_size=cfg.sliding_window_size
            if self.is_sliding else -1,
            enable_tree_attention=False,
            enable_fp8_kv_cache=False,
            attention_scale=cfg.attention_scaling,
            enable_context_mask_selector=False,
            enable_vision_block_attention=False,
            skip_softmax_prefill_input=0,
            qkv_scales=[1.0, 1.0, 1.0],
            query_start_offsets=metadata["query_start_offsets"],
            attention_sequence_lengths=metadata["attention_sequence_lengths"],
            execution_phase_marker=metadata["execution_phase_marker"],
            context_sequence_count_carrier=metadata[
                "context_sequence_count_carrier"])
        gate = torch.sigmoid(self.gate_proj(hidden)).unsqueeze(-1)
        output = output.reshape(-1, cfg.num_attention_heads, cfg.head_dim)
        return self.o_proj((output * gate).flatten(1)), present


class Lfm3DecoderLayer(nn.Module):
    """Exclusive attention/conv mixer and SwiGLU with sandwich normalization."""

    def __init__(self, config: model_config.ModelConfig, layer_idx: int):
        super().__init__()
        self.is_conv = config.layer_types[layer_idx] == model_config.LAYER_CONV
        if self.is_conv:
            self.conv = modeling_lfm2.Lfm2ShortConv(config, layer_idx)
        else:
            self.self_attn = Lfm3Attention(config, layer_idx)
        self.operator_norm = modeling_default.RMSNorm(config.hidden_size,
                                                      config.rms_norm_eps)
        self.ffn_norm = modeling_default.RMSNorm(config.hidden_size,
                                                 config.rms_norm_eps)
        self.feed_forward = modeling_lfm2.Lfm2MLP(config, layer_idx)
        self.post_operator_norm = (modeling_default.RMSNorm(
            config.hidden_size, config.rms_norm_eps) if
                                   config.use_sandwich_norm else nn.Identity())
        self.post_ffn_norm = (modeling_default.RMSNorm(config.hidden_size,
                                                       config.rms_norm_eps)
                              if config.use_sandwich_norm else nn.Identity())

    def forward(self, hidden: torch.Tensor, state: torch.Tensor,
                metadata: dict) -> typing.Tuple[torch.Tensor, torch.Tensor]:
        mixer = self.conv if self.is_conv else self.self_attn
        output, present = mixer(self.operator_norm(hidden), state, metadata)
        hidden = hidden + self.post_operator_norm(output)
        output = self.feed_forward(self.ffn_norm(hidden))
        return hidden + self.post_ffn_norm(output), present


class Lfm3Model(nn.Module):
    """Provider-named embeddings, ordered decoder stack, and final norm."""

    def __init__(self, config: model_config.ModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            Lfm3DecoderLayer(config, i)
            for i in range(config.num_hidden_layers)
        ])
        self.embedding_norm = modeling_default.RMSNorm(config.hidden_size,
                                                       config.rms_norm_eps)


class Lfm3ForCausalLM(modeling_lfm2.Lfm2ForCausalLM):
    """LFM3 FP16 ONNX frontend using the shared LFM convolution-state contract."""

    transformer_cls = Lfm3Model

    def __init__(self, config: model_config.ModelConfig):
        if not config.use_dual_rope:
            raise ValueError(
                "LFM3 requires explicit sliding and full RoPE configurations")
        for rope in (config.sliding_rope_config, config.full_rope_config):
            if rope["rope_scaling"].get("rope_type",
                                        "default") not in ("default",
                                                           "proportional"):
                raise ValueError(
                    "LFM3 ONNX supports default and proportional RoPE only")
        if config.sliding_window_size <= 0:
            raise ValueError(
                "LFM3 requires a positive sliding attention window")
        super().__init__(config)

    def onnx_export_spec(self) -> modeling_default.OnnxSpec:
        """Replace the shared LFM RoPE input with full-width sliding/global tables."""
        spec = super().onnx_export_spec()
        rope = torch.zeros(spec.args[0].shape[0],
                           self.config.head_dim,
                           dtype=torch.float32,
                           device=spec.args[0].device)
        rope_index = 1 + self.config.num_attn_layers + self.config.num_conv_layers
        return modeling_default.OnnxSpec(
            wrapped=self,
            args=(*spec.args[:3], rope, rope.clone(), *spec.args[4:]),
            input_names=(
                spec.input_names[:rope_index] +
                ["rope_rotary_cos_sin_sliding", "rope_rotary_cos_sin_full"] +
                spec.input_names[rope_index + 1:]),
            output_names=spec.output_names,
            dynamic_shapes=(spec.dynamic_shapes[:3] +
                            [spec.dynamic_shapes[3], spec.dynamic_shapes[3]] +
                            spec.dynamic_shapes[4:]))

    def forward(self, inputs_embeds, past_key_values, conv_states,
                rope_rotary_cos_sin_sliding, rope_rotary_cos_sin_full,
                positions, query_start_offsets, query_lengths, past_lengths,
                attention_sequence_lengths, state_indices,
                execution_phase_marker, context_sequence_count_carrier,
                kv_page_table, logits_indices, skip_softmax_prefill_scale,
                skip_softmax_decode_scale):
        """Run the shared packed state loop with per-layer RoPE selection."""
        return super().forward(
            inputs_embeds, past_key_values, conv_states,
            (rope_rotary_cos_sin_sliding, rope_rotary_cos_sin_full), positions,
            query_start_offsets, query_lengths, past_lengths,
            attention_sequence_lengths, state_indices, execution_phase_marker,
            context_sequence_count_carrier, kv_page_table, logits_indices,
            skip_softmax_prefill_scale, skip_softmax_decode_scale)
