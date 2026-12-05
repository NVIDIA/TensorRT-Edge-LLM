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
"""DFlash2 target feedback of a Qwen4-Exp (Qwen3.8-Flash-Next) direct-builder base."""

from types import SimpleNamespace

import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")
torch = pytest.importorskip("torch")

from tensorrt_edgellm.builder.models.qwen4_exp import modeling_qwen4_exp
from tensorrt_edgellm.builder.ops import functional as F
from tensorrt_edgellm.builder.ops.backend import Net
from tensorrt_edgellm.builder.ops.module import BuildContext, BuildOptions
from tensorrt_edgellm.builder.ops.scope import build_scope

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


def _run_builder_mean(hyper_states: np.ndarray) -> np.ndarray:
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    context = BuildContext(net=Net(builder, network),
                           cfg=SimpleNamespace(),
                           weights=SimpleNamespace(),
                           options=BuildOptions(),
                           bundle=SimpleNamespace(),
                           args=SimpleNamespace())
    width = HC_COUNT * HIDDEN
    source = network.add_input("hyper_states", trt.float16, (-1, width))
    with build_scope(context):
        out = F.unwrap(
            modeling_qwen4_exp.dflash_stream_mean(F.tensor(source), HC_COUNT,
                                                  HIDDEN))
    out.name = "feedback"
    network.mark_output(out)
    config = builder.create_builder_config()
    profile = builder.create_optimization_profile()
    profile.set_shape("hyper_states", (1, width), (TOKENS, width),
                      (2 * TOKENS, width))
    config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    assert engine.get_tensor_dtype("feedback") == trt.float16
    execution = engine.create_execution_context()
    source_gpu = torch.from_numpy(hyper_states).cuda()
    result = torch.empty((TOKENS, HIDDEN), dtype=torch.float16, device="cuda")
    assert execution.set_input_shape("hyper_states", tuple(hyper_states.shape))
    assert execution.set_tensor_address("hyper_states", source_gpu.data_ptr())
    assert execution.set_tensor_address("feedback", result.data_ptr())
    stream = torch.cuda.current_stream()
    assert execution.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return result.cpu().numpy()


@pytest.mark.skipif(not torch.cuda.is_available(),
                    reason="CUDA not available for torch")
def test_builder_feedback_averages_hyper_connection_streams():
    """Given a multi-stream layer output, when the direct builder emits the DFlash2
    feedback, then each token gets the mean of its hc_count streams, as the provider's
    capture computes it."""
    hyper_states = _streams()

    feedback = _run_builder_mean(hyper_states)

    np.testing.assert_allclose(feedback.astype(np.float32),
                               _provider_reference(hyper_states),
                               rtol=1e-3,
                               atol=1e-3)


def test_builder_qwen4_exp_next_mix_taps_next_layer_attn_mixed_and_exit_mixer(
        monkeypatch):
    """Given a Qwen4-Exp direct-builder base with dflash_hc_tap_mode='next_mix',
    when forward runs, then intermediate target layers emit the next layer's
    attn_hyper_connection mixed tensor and the final layer emits the exit mixer."""
    from tensorrt_edgellm.builder.core import config as core_config

    class _FakeLayer:

        def __init__(self, idx, layer_type):
            self.idx = idx
            self.layer_type = layer_type
            self.ple = None

        def __call__(self, hyper_states, ragged, **kwargs):
            attn_mixed = f"attn_mixed_L{self.idx}"
            present = (f"conv_{self.idx}", f"rec_{self.idx}", f"ic_{self.idx}",
                       f"ir_{self.idx}"
                       ) if self.layer_type == core_config.LAYER_GDN else (
                           f"kv_{self.idx}", )
            result = (f"out_L{self.idx}", present, (None, None))
            return (*result,
                    attn_mixed) if kwargs.get("return_attn_mixed") else result

    captured_feedback = {}
    monkeypatch.setattr(modeling_qwen4_exp.F, "concatenate",
                        lambda items, axis: "tiled_input")
    monkeypatch.setattr(modeling_qwen4_exp.F, "gather_token_rows",
                        lambda x, idx: x)
    monkeypatch.setattr(modeling_qwen4_exp.F, "cast", lambda x, dt: x)

    def _fake_feedback(hidden_states, layer_outputs, cfg, allow_eagle3=True):
        captured_feedback["layer_outputs"] = list(layer_outputs)
        return tuple(layer_outputs[i] for i in cfg.dflash_target_layer_ids)

    monkeypatch.setattr(modeling_qwen4_exp.F, "hidden_state_feedback",
                        _fake_feedback)

    model = object.__new__(modeling_qwen4_exp.Qwen4ExpForCausalLM)
    model.ctx = SimpleNamespace(cfg=SimpleNamespace(
        engine_role="base",
        spec_decode_type="dflash",
        hc_count=4,
        hidden_size=64,
        dflash_target_layer_ids=[0, 1, 2],
        dflash_hc_tap_mode="next_mix",
    ))
    model.layers = [
        _FakeLayer(0, core_config.LAYER_GDN),
        _FakeLayer(1, core_config.LAYER_ATTN),
        _FakeLayer(2, core_config.LAYER_GDN),
    ]
    model.hyper_connection_mixer = lambda hs: f"exit_mix({hs})"
    model.lm_head = lambda x: x

    io = {
        "inputs_embeds": "emb",
        "past_key_values": ["past_kv_0"],
        "rope": "rope",
        "conv_states": ["c0", "c1"],
        "recurrent_states": ["r0", "r1"],
        "ple_cache_pool": None,
        "ple_row_map": None,
        "ngram_conv_states": [],
        "positions": "p",
        "query_start_offsets": "qso",
        "query_lengths": "ql",
        "past_lengths": "pl",
        "attention_sequence_lengths": "asl",
        "state_indices": "si",
        "execution_phase_marker": "epm",
        "context_sequence_count_carrier": "cscc",
        "kv_page_table": "kpt",
        "logits_indices": "li",
        "tree_parent_ids": "tpi",
        "tree_depths": "td",
    }
    outputs = model.forward(**io)

    assert outputs["hidden_states"] == ("attn_mixed_L1", "attn_mixed_L2",
                                        "exit_mix(out_L2)")
    assert captured_feedback["layer_outputs"] == [
        "attn_mixed_L1", "attn_mixed_L2", "exit_mix(out_L2)"
    ]
