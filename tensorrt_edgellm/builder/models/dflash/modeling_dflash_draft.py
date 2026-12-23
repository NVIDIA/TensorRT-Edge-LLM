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
"""DFlash checkpoint-direct draft graph."""

from typing import Dict

import numpy as np
import tensorrt as trt

from tensorrt_edgellm.dflash import DFlashVersion

from ...core import config as core_config
from ...core import quantization
from ...ops import (GatedMLP, Linear, Module, NetworkModule, RMSNorm,
                    TreeAttention)
from ...ops import functional as F
from ...ops import pack_qkv
from ...ops.ragged import RaggedDecoderInputs, add_ragged_decoder_inputs
from .. import registry as model_registry
from ..gemma4.modeling_gemma4_text import Gemma4RMSNorm, Gemma4TextMLP


def _draft_rotary_dim(cfg) -> int:
    rope_config = {
        "rope_scaling": cfg.rope_scaling,
        "partial_rotary_factor": cfg.partial_rotary_factor,
    }
    return cfg.rope_rotary_dim(rope_config, cfg.head_dim)


def _shift_rows_down(hidden, width: int):
    """Return ``[hidden[0], hidden[0:N-1]]`` for token-major ``[N, width]``.

    Shift-label drafts predict token i + 1 at block row i; moving each row down
    one makes row i carry token i, and the shifted-in row lands on the anchor
    row 0 that the runtime ignores.
    """
    rows = F.shape_of(hidden)[0:1]
    zero = F.constant(np.asarray([0], dtype=np.int32), "shift_zero")
    one = F.constant(np.asarray([1], dtype=np.int32), "shift_one")
    first = F.dynamic_slice(hidden, (zero, 0), (one, width))
    rest = F.dynamic_slice(hidden, (zero, 0), (rows - one, width))
    return F.concatenate([first, rest], dim=0)


class DFlashFP32MLP(GatedMLP):

    def forward(self, hidden_states):
        if self.down_proj.quant_type() != "fp16":
            return super().forward(hidden_states)
        gate = self.gate_proj(hidden_states).cast(trt.float32).activation(
            self.activation)
        up = self.up_proj(hidden_states).cast(trt.float32)
        return self.down_proj.forward_f32(gate * up)


class DFlashProposalAttention(TreeAttention):
    """Proposal attention after inserting target-hidden K/V deltas."""

    def __init__(self,
                 ctx,
                 prefix: str,
                 layer_index: int,
                 overflow_guard: bool = False) -> None:
        super().__init__(ctx, prefix)
        cfg = ctx.cfg
        self.fp32_output = (overflow_guard
                            and layer_index == cfg.num_hidden_layers - 1)
        self.attention_type = cfg.attention_type(layer_index)
        self.head_dim = cfg.layer_head_dim(layer_index)
        self.num_kv_heads = cfg.layer_num_kv_heads(layer_index)
        self.k_eq_v = (cfg.attention_k_eq_v
                       and self.attention_type == "full_attention")
        self.sliding_window_size = (cfg.sliding_window_size
                                    if self.attention_type
                                    == "sliding_attention" else -1)
        if self.k_eq_v:
            self.v_proj = None
        if str(cfg.model_type).startswith("gemma4"):
            self.q_norm = Gemma4RMSNorm(ctx, self.key("q_norm"),
                                        cfg.rms_norm_eps)
            self.k_norm = Gemma4RMSNorm(ctx, self.key("k_norm"),
                                        cfg.rms_norm_eps)

    def _normalize_value(self, value):
        value = value.reshape((0, self.num_kv_heads, self.head_dim))
        if self.cfg.has_value_norm:
            value = F.rms_norm(value, np.ones(self.head_dim, dtype=np.float16),
                               self.cfg.rms_norm_eps, 3)
        return value

    def project_delta_kv(self, hidden_delta):
        key_raw = self.k_proj(hidden_delta)
        value_raw = key_raw if self.k_eq_v else self.v_proj(hidden_delta)
        key = self.k_norm(
            key_raw.reshape((0, self.num_kv_heads, self.head_dim)), 3)
        return key, self._normalize_value(value_raw)

    def project_qkv(self, hidden):
        cfg = self.cfg
        query = self.q_norm(
            self.q_proj(hidden).reshape(
                (0, cfg.num_attention_heads, self.head_dim)), 3).reshape(
                    (0, cfg.num_attention_heads * self.head_dim))
        key_raw = self.k_proj(hidden)
        value_raw = key_raw if self.k_eq_v else self.v_proj(hidden)
        key = self.k_norm(
            key_raw.reshape((0, self.num_kv_heads, self.head_dim)), 3).reshape(
                (0, self.num_kv_heads * self.head_dim))
        value = self._normalize_value(value_raw).reshape(
            (0, self.num_kv_heads * self.head_dim))
        scales = list(self.weights.qkv_scales(self.prefix))
        if self.k_eq_v:
            scales[2] = scales[1]
        return pack_qkv(query, key, value, self.v_proj or self.k_proj), scales

    def forward(self, hidden, hidden_delta, past, rope, ragged, delta_rope,
                delta_positions, delta_token_to_sequence, attention_mask,
                attention_pos_id):
        cfg = self.cfg
        key_delta, value_delta = self.project_delta_kv(hidden_delta)
        updated = F.update_dflash_target_cache(key_delta, value_delta, past,
                                               delta_rope, delta_positions,
                                               delta_token_to_sequence,
                                               ragged.kv_page_table)

        qkv, qkv_scales = self.project_qkv(hidden)
        is_causal = (cfg.dflash2_is_causal if cfg.dflash_version
                     == DFlashVersion.V2 else cfg.dflash_is_causal)
        attention, present = F.attention(
            qkv,
            updated,
            rope,
            ragged,
            num_q_heads=cfg.num_attention_heads,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            sliding_window_size=self.sliding_window_size,
            enable_fp8_kv_cache=False,
            attention_scale=cfg.attention_scaling,
            qkv_scales=qkv_scales,
            attention_mask=attention_mask,
            attention_pos_id=attention_pos_id,
            enable_contiguous_query_swa=(self.sliding_window_size > 0
                                         and is_causal),
        )
        attention = attention.reshape(
            (0, cfg.num_attention_heads * self.head_dim))
        if self.fp32_output and self.o_proj.quant_type() == "fp16":
            return self.o_proj.forward_f32(attention), present
        return self.o_proj(attention), present


class DFlashDecoderLayer(Module):
    """DFlash decoder layer with target-cache update and proposal attention."""

    attention_class = DFlashProposalAttention

    def __init__(self,
                 ctx,
                 prefix: str,
                 layer_index: int,
                 overflow_guard: bool = False) -> None:
        super().__init__(ctx, prefix)
        cfg = ctx.cfg
        self.is_gemma4 = str(cfg.model_type).startswith("gemma4")
        self.overflow_guard = overflow_guard
        norm_class = Gemma4RMSNorm if self.is_gemma4 else RMSNorm
        self.input_norm = norm_class(ctx, self.key("input_layernorm"),
                                     cfg.rms_norm_eps)
        self.attention = (self.attention_class(ctx, self.key("self_attn"),
                                               layer_index, True)
                          if overflow_guard else self.attention_class(
                              ctx, self.key("self_attn"), layer_index))
        self.post_norm = norm_class(ctx, self.key("post_attention_layernorm"),
                                    cfg.rms_norm_eps)
        if self.is_gemma4:
            mlp_class = Gemma4TextMLP
        elif overflow_guard and layer_index == cfg.num_hidden_layers - 1:
            mlp_class = DFlashFP32MLP
        else:
            mlp_class = GatedMLP
        self.mlp = mlp_class(ctx, self.key("mlp"))
        if self.is_gemma4:
            self.pre_feedforward_norm = Gemma4RMSNorm(
                ctx, self.key("pre_feedforward_layernorm"), cfg.rms_norm_eps)
            self.post_feedforward_norm = Gemma4RMSNorm(
                ctx, self.key("post_feedforward_layernorm"), cfg.rms_norm_eps)
            self.layer_scalar = (ctx.weights.f16(self.key("layer_scalar"))
                                 if ctx.weights.has(self.key("layer_scalar"))
                                 else np.ones(1, dtype=np.float16))

    def forward(self, hidden, hidden_delta, past, rope, ragged, delta_rope,
                delta_positions, delta_token_to_sequence, attention_mask,
                attention_pos_id):
        attention, present = self.attention(self.input_norm(hidden),
                                            hidden_delta, past, rope, ragged,
                                            delta_rope, delta_positions,
                                            delta_token_to_sequence,
                                            attention_mask, attention_pos_id)
        if not self.is_gemma4:
            if self.overflow_guard:
                hidden = hidden.cast(trt.float32) + attention.cast(trt.float32)
                feed_forward = self.mlp(
                    self.post_norm(hidden).cast(hidden_delta.dtype))
                return hidden + feed_forward.cast(hidden.dtype), present
            hidden = hidden + attention
            feed_forward = self.mlp(self.post_norm(hidden))
            return hidden + feed_forward, present

        hidden = hidden + self.post_norm(attention)
        residual = hidden
        feed_forward = self.mlp(self.pre_feedforward_norm(hidden))
        hidden = residual + self.post_feedforward_norm(feed_forward)
        hidden = hidden * F.constant(self.layer_scalar.reshape(1, 1),
                                     "layer_scalar")
        return hidden, present


class DFlashTargetProjection(Module):
    """Project concatenated target states before proposal decoding.

    ``widen_at_load`` binds an external FP16 weight as an FP32 engine input that the runtime widens once at load,
    instead of casting it inside the engine on every run.
    """

    def __init__(self, ctx, prefix: str, widen_at_load: bool = False) -> None:
        super().__init__(ctx, prefix)
        self.widen_at_load = widen_at_load

    def forward(self, hidden):
        descriptor = self.weights.linear_descriptor(self.prefix,
                                                    quantization.QUANT_FP16)
        return F.linear_f32_from_weights(hidden,
                                         descriptor,
                                         self.prefix,
                                         hidden.ndim,
                                         widen_at_load=self.widen_at_load)


class DFlashDraftModel(NetworkModule):
    """DFlash draft model with target-cache update and proposal attention."""

    @classmethod
    def from_config(cls, ctx):
        args = ctx.args
        if (ctx.weights.has("lm_head.weight")
                or ctx.weights.has("lm_head.qweight")):
            return cls(ctx)

        base_cfg = core_config.DeviceConfig.from_pretrained(
            args.target_model_dir, tp_size=args.tp_size, tp_rank=args.tp_rank)
        target_bundle = core_config.BundleConfig.from_pretrained(
            args.target_model_dir)
        conversion = model_registry.weight_conversion_for(
            target_bundle.root_model_type)

        base_weights = ctx.open_weights(
            args.target_model_dir,
            group_size=base_cfg.group_size,
            quant=base_cfg.quant,
            component="llm",
            vocab_map=ctx.weights.vocab_map,
            conversion=conversion,
            int4_gemm_plugin_version=(args.int4_gemm_plugin_version),
            checkpoint_source="target",
            tie_word_embeddings=base_cfg.tie_word_embeddings)
        try:
            base_context = ctx.with_checkpoint(base_cfg, base_weights)
            model = cls(ctx,
                        lm_head=Linear(base_context,
                                       base_weights.causal_lm_head_prefix()))
        except Exception:
            base_weights.close()
            raise
        model._base_weights = base_weights
        return model

    def __init__(self, ctx, lm_head=None) -> None:
        super().__init__(ctx)
        self._base_weights = None
        target_type = core_config.DeviceConfig.from_pretrained(
            ctx.args.target_model_dir).model_type
        overflow_guard = (target_type.startswith("gemma4")
                          and ctx.cfg.model_type == "qwen3")
        norm_class = (Gemma4RMSNorm if str(
            ctx.cfg.model_type).startswith("gemma4") else RMSNorm)
        # A quantized fc runs at the checkpoint's precision like the other
        # projections; a dense fc keeps the FP32 projection.
        self.fc = (Linear(ctx, "fc") if ctx.weights.is_nvfp4("fc") else
                   DFlashTargetProjection(ctx, "fc"))
        self.hidden_norm = norm_class(ctx, "hidden_norm", ctx.cfg.rms_norm_eps)
        self.layers = [
            DFlashDecoderLayer(ctx, f"layers.{index}", index, overflow_guard)
            for index in range(ctx.cfg.num_hidden_layers)
        ]
        self.norm = norm_class(ctx, "norm", ctx.cfg.rms_norm_eps)
        self.lm_head = lm_head or Linear(ctx, "lm_head")

    def input_tensors(self) -> Dict[str, object]:
        cfg = self.cfg
        kv_dtype = (trt.DataType.FP8
                    if cfg.kv_cache_quant == "fp8" else trt.float16)
        target_layers = cfg.dflash_target_layer_ids or [1, 8, 15, 22, 29]
        io = {
            "inputs_embeds":
            self.add_input("inputs_embeds", trt.float16,
                           (-1, cfg.hidden_size)),
            "past_key_values": [
                self.add_input(
                    f"past_key_values_{index}", kv_dtype,
                    (2, -1, F.KV_PAGE_SIZE, cfg.layer_num_kv_heads(index),
                     cfg.layer_head_dim(index)))
                for index in range(cfg.num_hidden_layers)
            ],
            "rope":
            self.add_input("rope_rotary_cos_sin", trt.float32,
                           (-1, _draft_rotary_dim(cfg))),
            "base_hidden":
            self.add_input("dflash_target_hidden_concat", trt.float16,
                           (-1, len(target_layers) * cfg.hidden_size)),
            "attention_pos_id":
            self.add_input("attention_position_ids", trt.int32, (-1, )),
            "attention_mask":
            self.add_input("packed_attention_mask", trt.int32, (-1, -1)),
            "delta_rope":
            self.add_input("dflash_delta_rope_cos_sin", trt.float32,
                           (-1, _draft_rotary_dim(cfg))),
            "delta_positions":
            self.add_input("dflash_delta_positions", trt.int32, (-1, )),
            "delta_token_to_sequence":
            self.add_input("dflash_delta_token_to_sequence", trt.int32,
                           (-1, )),
        }
        io.update(
            add_ragged_decoder_inputs(self.add_input,
                                      include_logits_indices=False).as_dict())
        return io

    def forward(self, **io):
        hidden = io["inputs_embeds"]
        delta = self.hidden_norm(self.fc(io["base_hidden"]))
        present = []
        for index, layer in enumerate(self.layers):
            hidden, cache = layer(hidden, delta,
                                  io["past_key_values"][index], io["rope"],
                                  RaggedDecoderInputs.from_dict(io),
                                  io["delta_rope"], io["delta_positions"],
                                  io["delta_token_to_sequence"],
                                  io["attention_mask"], io["attention_pos_id"])
            present.append(cache)
        if self.cfg.dflash_shift_label:
            hidden = _shift_rows_down(hidden, self.cfg.hidden_size)
        logits = self.lm_head(self.norm(hidden)).cast(trt.float32)
        if self.cfg.final_logit_softcapping is not None:
            cap = np.float32(self.cfg.final_logit_softcapping)
            logits = (logits / cap).tanh() * cap
        outputs = {"logits": logits}
        for index, tensor in enumerate(present):
            outputs[f"present_key_values_{index}"] = tensor
        return outputs

    def close(self) -> None:
        if self._base_weights is not None:
            self._base_weights.close()
            self._base_weights = None
