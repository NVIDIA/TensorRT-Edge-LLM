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
"""LFM2 token-major decoder with independent short-convolution state."""

from __future__ import annotations

from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F

from ... import config as model_config
from .. import linear, ops
from ..default import modeling_default as default


class Lfm2ShortConv(nn.Module):
    """Provider B*x convolution followed by the C gate and output projection."""

    def __init__(self, config: model_config.ModelConfig, layer_idx: int):
        super().__init__()
        self.geometry = config.short_conv_cfg
        prefix = f"layers.{layer_idx}.conv"
        self.in_proj = linear.make_linear(config,
                                          config.hidden_size,
                                          3 * config.hidden_size,
                                          bias=self.geometry.bias,
                                          module_name=f"{prefix}.in_proj")
        self.out_proj = linear.make_linear(config,
                                           config.hidden_size,
                                           config.hidden_size,
                                           bias=self.geometry.bias,
                                           module_name=f"{prefix}.out_proj")
        self.conv = nn.Conv1d(self.geometry.dim,
                              self.geometry.dim,
                              self.geometry.kernel,
                              groups=self.geometry.dim,
                              bias=True)
        if not self.geometry.bias:
            nn.init.zeros_(self.conv.bias)

    def forward(self, hidden: torch.Tensor, state: torch.Tensor,
                metadata: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c, x = self.in_proj(hidden).chunk(3, dim=-1)
        output, present, _ = ops.causal_conv1d(
            b * x,
            self.conv.weight,
            self.conv.bias,
            state,
            metadata["query_lengths"],
            stride=1,
            padding=self.geometry.kernel - 1,
            dilation=1,
            groups=self.geometry.dim,
            query_start_offsets=metadata["query_start_offsets"],
            state_indices=metadata["state_indices"],
            execution_phase_marker=metadata["execution_phase_marker"],
            context_sequence_count_carrier=metadata[
                "context_sequence_count_carrier"])
        return self.out_proj(c * output), present


class Lfm2Attention(nn.Module):
    """GQA with provider-named per-head RMSNorm before rotary embedding."""

    def __init__(self, config: model_config.ModelConfig, layer_idx: int):
        super().__init__()
        self.config = config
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
        self.out_proj = linear.make_linear(config,
                                           config.num_attention_heads *
                                           config.head_dim,
                                           config.hidden_size,
                                           bias=False,
                                           module_name=f"{prefix}.out_proj")
        self.q_layernorm = default.RMSNorm(config.head_dim,
                                           config.rms_norm_eps)
        self.k_layernorm = default.RMSNorm(config.head_dim,
                                           config.rms_norm_eps)

    def forward(self, hidden: torch.Tensor, state: torch.Tensor,
                metadata: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        cfg = self.config
        q = self.q_layernorm(
            self.q_proj(hidden).reshape(-1, cfg.num_attention_heads,
                                        cfg.head_dim)).flatten(1)
        k = self.k_layernorm(
            self.k_proj(hidden).reshape(-1, cfg.num_key_value_heads,
                                        cfg.head_dim)).flatten(1)
        qkv = torch.cat((q, k, self.v_proj(hidden)), dim=-1)
        output, present = ops.attention_plugin(
            qkv,
            state,
            metadata["query_lengths"],
            metadata["rope_rotary_cos_sin"],
            metadata["past_lengths"],
            metadata["kv_page_table"],
            num_q_heads=cfg.num_attention_heads,
            num_kv_heads=cfg.num_key_value_heads,
            head_size=cfg.head_dim,
            sliding_window_size=-1,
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
        return self.out_proj(
            output.reshape(-1,
                           cfg.num_attention_heads * cfg.head_dim)), present


class Lfm2MLP(nn.Module):
    """Provider-named dense SwiGLU projections."""

    def __init__(self, config: model_config.ModelConfig, layer_idx: int):
        super().__init__()
        prefix = f"layers.{layer_idx}.feed_forward"
        self.w1 = linear.make_linear(config,
                                     config.hidden_size,
                                     config.intermediate_size,
                                     bias=False,
                                     module_name=f"{prefix}.w1")
        self.w3 = linear.make_linear(config,
                                     config.hidden_size,
                                     config.intermediate_size,
                                     bias=False,
                                     module_name=f"{prefix}.w3")
        self.w2 = linear.make_linear(config,
                                     config.intermediate_size,
                                     config.hidden_size,
                                     bias=False,
                                     module_name=f"{prefix}.w2")

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(hidden)) * self.w3(hidden))


class Lfm2DecoderLayer(nn.Module):
    """An exclusive attention or short-conv mixer followed by the dense MLP."""

    def __init__(self, config: model_config.ModelConfig, layer_idx: int):
        super().__init__()
        self.is_conv = config.layer_types[layer_idx] == model_config.LAYER_CONV
        if self.is_conv:
            self.conv = Lfm2ShortConv(config, layer_idx)
        else:
            self.self_attn = Lfm2Attention(config, layer_idx)
        self.operator_norm = default.RMSNorm(config.hidden_size,
                                             config.rms_norm_eps)
        self.ffn_norm = default.RMSNorm(config.hidden_size,
                                        config.rms_norm_eps)
        self.feed_forward = Lfm2MLP(config, layer_idx)

    def forward(self, hidden: torch.Tensor, state: torch.Tensor,
                metadata: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        mixer = self.conv if self.is_conv else self.self_attn
        output, present = mixer(self.operator_norm(hidden), state, metadata)
        hidden = hidden + output
        return hidden + self.feed_forward(self.ffn_norm(hidden)), present


class Lfm2Model(nn.Module):
    """Provider-compatible parameter ownership and ordered decoder stack."""

    def __init__(self, config: model_config.ModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            Lfm2DecoderLayer(config, i)
            for i in range(config.num_hidden_layers)
        ])
        self.embedding_norm = default.RMSNorm(config.hidden_size,
                                              config.rms_norm_eps)


class Lfm2ForCausalLM(default.CausalLM):
    """FP16 ONNX frontend for attention/short-convolution LFM2 checkpoints."""

    transformer_cls = Lfm2Model
    CONV_STATE_DTYPE = torch.float16

    def __init__(self, config: model_config.ModelConfig):
        family = config.model_type.upper()
        if config.short_conv_cfg is None:
            raise ValueError(f"{family} requires short-convolution geometry")
        if config.quant.is_quantized or config.quant.layer_overrides:
            raise ValueError(
                f"{family} ONNX supports only unquantized weights and lm_head")
        if config.quant.kv_cache_quant:
            raise ValueError(f"{family} ONNX supports only FP16 KV cache")
        if config.tp_size != 1:
            raise ValueError(
                f"{family} ONNX does not support tensor parallelism")
        if any(
                getattr(config, name, False)
                for name in ("eagle_base", "mtp_base", "dflash_base",
                             "jetspec_base", "dspark_base")):
            raise ValueError(
                "Speculative decoding is unsupported for convolution-only layers"
            )
        super().__init__(config)

    def materialize_checkpoint_defaults(self, device: str) -> None:
        """Supply the plugin's zero bias for bias-free provider convolutions."""
        if not self.config.short_conv_cfg.bias:
            for layer in self.model.layers:
                if layer.is_conv:
                    layer.conv.conv.bias = nn.Parameter(torch.zeros(
                        self.config.hidden_size,
                        device=device,
                        dtype=torch.float16),
                                                        requires_grad=False)

    def onnx_export_spec(self) -> default.OnnxSpec:
        """Extend the common token-major inputs with standalone conv pools."""
        if self.model.embed_tokens.weight.dtype != torch.float16:
            raise ValueError(
                f"{self.config.model_type.upper()} ONNX supports only FP16 activations"
            )
        spec = super().onnx_export_spec()
        na = self.config.num_attn_layers
        original_na = self.config.num_hidden_layers
        keep = [0, *range(1, na + 1), *range(original_na + 1, len(spec.args))]
        args = [spec.args[i] for i in keep]
        shapes = [spec.dynamic_shapes[i] for i in keep]
        names = [spec.input_names[i] for i in keep]
        cfg = self.config.short_conv_cfg
        device = args[0].device
        states = tuple(
            torch.zeros(4,
                        cfg.dim,
                        cfg.kernel,
                        dtype=self.CONV_STATE_DTYPE,
                        device=device)
            for _ in range(self.config.num_conv_layers))
        pool = torch.export.Dim("conv_pool_rows", min=1, max=256)
        return default.OnnxSpec(
            wrapped=self,
            args=(args[0], tuple(args[1:na + 1]), states, *args[na + 1:]),
            input_names=(names[:na + 1] +
                         [f"conv_state_{i}"
                          for i in range(len(states))] + names[na + 1:]),
            output_names=(
                ["logits"] + [f"present_key_values_{i}" for i in range(na)] +
                [f"present_conv_state_{i}" for i in range(len(states))]),
            dynamic_shapes=[
                shapes[0],
                tuple(shapes[1:na + 1]),
                tuple({0: pool} for _ in states), *shapes[na + 1:]
            ])

    def forward(self, inputs_embeds, past_key_values, conv_states,
                rope_rotary_cos_sin, positions, query_start_offsets,
                query_lengths, past_lengths, attention_sequence_lengths,
                state_indices, execution_phase_marker,
                context_sequence_count_carrier, kv_page_table, logits_indices,
                skip_softmax_prefill_scale, skip_softmax_decode_scale):
        """Execute packed requests while preserving separate KV and conv state."""
        metadata = dict(
            rope_rotary_cos_sin=rope_rotary_cos_sin,
            query_start_offsets=query_start_offsets,
            query_lengths=query_lengths,
            past_lengths=past_lengths,
            attention_sequence_lengths=attention_sequence_lengths,
            state_indices=state_indices,
            execution_phase_marker=execution_phase_marker,
            context_sequence_count_carrier=context_sequence_count_carrier,
            kv_page_table=kv_page_table)
        hidden = inputs_embeds
        present_kv, present_conv = [], []
        for layer in self.model.layers:
            states, outputs = ((conv_states,
                                present_conv) if layer.is_conv else
                               (past_key_values, present_kv))
            hidden, present = layer(hidden, states[len(outputs)], metadata)
            outputs.append(present)
        hidden = self.model.embedding_norm(hidden)
        logits = self.lm_head(torch.index_select(hidden, 0,
                                                 logits_indices)).float()
        return (logits, *present_kv, *present_conv)
