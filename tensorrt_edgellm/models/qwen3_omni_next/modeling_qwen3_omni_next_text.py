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
"""Qwen3-Next Omni Thinker text backbone.

A Qwen3.5 hybrid decoder whose Talker projects the pre-norm output of decoder
layer ``accept_hidden_layer - 1`` (HF ``outputs.hidden_states[k]``). As in the
MoE Thinker (:mod:`.modeling_qwen3_omni_next_moe_text`), the export carries
that tensor as its ``hidden_states`` output.
"""
from typing import Tuple

import torch
import torch.nn as nn

from ...config import ModelConfig
from ..linear import make_linear
from ..qwen3_5.modeling_qwen3_5_text import (Qwen3_5Backbone, Qwen3_5CausalLM,
                                             _is_recurrent_spec_base_export)
from .modeling_qwen3_omni_next_moe_text import _emit_accept_hidden

__all__ = ["Qwen3OmniNextLanguageModel"]


class Qwen3OmniNextBackbone(Qwen3_5Backbone):
    """Qwen3.5 hybrid backbone that keeps the Talker's mid-stack hidden states.

    ``emitted_hidden_states`` is the pre-norm output of decoder layer
    ``accept_hidden_layer - 1``, or the post-norm output when
    ``accept_hidden_layer`` is unset or beyond the layer count.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.accept_hidden_layer: int = int(
            getattr(config, "accept_hidden_layer", -1))
        self.emitted_hidden_states: "torch.Tensor | None" = None
        self._ragged_captured_hidden: "torch.Tensor | None" = None

    def _capture_ragged_layer_output(self, layer_idx: int,
                                     hidden_states: torch.Tensor) -> None:
        if (self.accept_hidden_layer >= 1
                and layer_idx == self.accept_hidden_layer - 1):
            self._ragged_captured_hidden = hidden_states

    def forward_ragged(self, *args, **kwargs) -> Tuple:
        outputs = super().forward_ragged(*args, **kwargs)
        captured = self._ragged_captured_hidden
        self.emitted_hidden_states = (captured
                                      if captured is not None else outputs[0])
        return outputs


class Qwen3OmniNextLanguageModel(Qwen3_5CausalLM):
    """Qwen3-Omni Next Thinker causal LM exporting the Talker's hidden states."""

    emit_hidden_states: bool = True

    def __init__(self, config: ModelConfig) -> None:
        # Assembled directly, so the parent does not build a backbone only to
        # discard it.
        nn.Module.__init__(self)
        self.config = config
        self.emit_accept_hidden_states = _emit_accept_hidden(config)
        self.model = Qwen3OmniNextBackbone(config)
        self.lm_head = make_linear(config,
                                   config.hidden_size,
                                   config.vocab_size,
                                   bias=False,
                                   module_name="lm_head")

    def forward_ragged(self, *args, **kwargs) -> Tuple:
        outputs = list(super().forward_ragged(*args, **kwargs))
        if _is_recurrent_spec_base_export(self.config):
            # Slot 1 stays the draft's feed; the Talker's tensor takes slot 2.
            if self.emit_accept_hidden_states:
                outputs.insert(2, self.model.emitted_hidden_states)
        else:
            outputs[1] = self.model.emitted_hidden_states
        return tuple(outputs)
