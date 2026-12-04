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
"""DFlash2 target feedback of a Qwen4-Exp (Qwen3.8-Flash-Next) ONNX base."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tensorrt_edgellm.models.qwen4_exp import modeling_qwen4_exp_text

HC_COUNT, HIDDEN, TOKENS = 4, 64, 5


def _provider_reference(hyper_states: np.ndarray) -> np.ndarray:
    """The provider's capture: ``unflatten(-1, (hc_count, hidden)).mean(-2)``."""
    return hyper_states.reshape(-1, HC_COUNT,
                                HIDDEN).astype(np.float32).mean(axis=1)


def _streams() -> np.ndarray:
    # Streams with distinct offsets make a stream-major/feature-major layout mix-up visible.
    rng = np.random.default_rng(842)
    streams = [
        rng.standard_normal((TOKENS, HIDDEN)) + 4.0 * index
        for index in range(HC_COUNT)
    ]
    return np.concatenate(streams, axis=1).astype(np.float16)


def test_onnx_feedback_averages_hyper_connection_streams():
    """Given a multi-stream layer output, when the ONNX frontend emits the DFlash2
    feedback, then each token gets the mean of its hc_count streams, as the provider's
    capture computes it."""
    hyper_states = _streams()

    feedback = modeling_qwen4_exp_text.dflash_stream_mean(
        torch.from_numpy(hyper_states), HC_COUNT, HIDDEN)

    assert feedback.dtype == torch.float16
    np.testing.assert_allclose(feedback.float().numpy(),
                               _provider_reference(hyper_states),
                               rtol=1e-3,
                               atol=1e-3)


def test_onnx_qwen4_exp_next_mix_taps_next_layer_attn_mixed_and_exit_mixer():
    """Given a Qwen4-Exp ONNX backbone with dflash_hc_tap_mode='next_mix',
    when forward_ragged runs, then intermediate target layers emit the next
    layer's attn_hyper_connection mixed tensor and the final layer emits
    hyper_connection_mixer."""
    from tensorrt_edgellm.config import LAYER_ATTN, LAYER_GDN

    class _FakeLayer(torch.nn.Module):

        def __init__(self, idx):
            super().__init__()
            self.idx = idx
            self.ple = None

        def forward_gdn(self,
                        hyper_states,
                        conv_state,
                        recurrent_state,
                        ragged,
                        return_attn_mixed=False):
            attn_mixed = torch.full((TOKENS, HIDDEN),
                                    float(self.idx + 10),
                                    dtype=torch.float16)
            out = hyper_states + float(self.idx + 1)
            res = (out, conv_state, recurrent_state, conv_state,
                   recurrent_state)
            return (*res, attn_mixed) if return_attn_mixed else res

        def forward_attention(self,
                              hyper_states,
                              past_kv,
                              ragged,
                              return_attn_mixed=False):
            attn_mixed = torch.full((TOKENS, HIDDEN),
                                    float(self.idx + 10),
                                    dtype=torch.float16)
            out = hyper_states + float(self.idx + 1)
            res = (out, past_kv)
            return (*res, attn_mixed) if return_attn_mixed else res

    backbone = object.__new__(modeling_qwen4_exp_text.Qwen4ExpBackbone)
    torch.nn.Module.__init__(backbone)
    backbone.hc_count = HC_COUNT
    backbone.hidden_size = HIDDEN
    backbone.ple_layers = []
    backbone.layer_types = [LAYER_GDN, LAYER_ATTN, LAYER_GDN]
    backbone.layers = torch.nn.ModuleList([_FakeLayer(i) for i in range(3)])
    exit_tensor = torch.full((TOKENS, HIDDEN), 99.0, dtype=torch.float16)
    backbone.hyper_connection_mixer = lambda hs: exit_tensor

    dummy = torch.zeros(TOKENS, HIDDEN, dtype=torch.float16)
    out = backbone.forward_ragged(
        dummy,
        past_key_values=(dummy, ),
        rope_rotary_cos_sin=dummy,
        positions=dummy,
        query_start_offsets=dummy,
        query_lengths=dummy,
        past_lengths=dummy,
        attention_sequence_lengths=dummy,
        state_indices=dummy,
        execution_phase_marker=dummy,
        context_sequence_count_carrier=dummy,
        kv_page_table=dummy,
        conv_states=(dummy, dummy),
        recurrent_states=(dummy, dummy),
        dflash_target_layer_ids=[0, 1, 2],
        dflash_hc_tap_mode="next_mix",
    )
    dflash_hidden = out[-1]
    expected = torch.cat([
        torch.full((TOKENS, HIDDEN), 11.0, dtype=torch.float16),
        torch.full((TOKENS, HIDDEN), 12.0, dtype=torch.float16),
        exit_tensor,
    ],
                         dim=-1)
    assert torch.equal(dflash_hidden, expected)

    with pytest.raises(ValueError, match="hc_tap_mode"):
        backbone.forward_ragged(
            dummy,
            past_key_values=(dummy, ),
            rope_rotary_cos_sin=dummy,
            positions=dummy,
            query_start_offsets=dummy,
            query_lengths=dummy,
            past_lengths=dummy,
            attention_sequence_lengths=dummy,
            state_indices=dummy,
            execution_phase_marker=dummy,
            context_sequence_count_carrier=dummy,
            kv_page_table=dummy,
            conv_states=(dummy, dummy),
            recurrent_states=(dummy, dummy),
            dflash_target_layer_ids=[0],
            dflash_hc_tap_mode="invalid",
        )
