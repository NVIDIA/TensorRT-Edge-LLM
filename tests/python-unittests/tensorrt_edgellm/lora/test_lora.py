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
"""Dynamic-LoRA insertion contracts for token-major ONNX Gemm nodes."""

import json

import numpy as np
import onnx
import onnx_graphsurgeon as gs
import pytest
from onnx import helper, numpy_helper, reference

from tensorrt_edgellm.lora.lora import (_match_fp8_gemm, _match_fp16_gemm,
                                        _process_tensor_name,
                                        insert_lora_and_save)


def _gemm_graph(weight_name="_model.layers.0.mlp.up_proj.weight", **attrs):
    hidden = gs.Variable("hidden", dtype=np.float16, shape=["tokens", 16])
    weight = gs.Constant(weight_name,
                         values=np.zeros((32, 16), dtype=np.float16))
    output = gs.Variable("output", dtype=np.float16, shape=["tokens", 32])
    gemm_attrs = {"alpha": 1.0, "transA": 0, "transB": 1}
    gemm_attrs.update(attrs)
    node = gs.Node(op="Gemm",
                   name="node_Gemm_0",
                   attrs=gemm_attrs,
                   inputs=[hidden, weight],
                   outputs=[output])
    return gs.Graph(nodes=[node], inputs=[hidden], outputs=[output])


def _fp8_gemm_graph():
    hidden = gs.Variable("hidden", dtype=np.float16, shape=["tokens", 16])
    activation_scale = gs.Constant("activation_scale",
                                   values=np.array(1.0, dtype=np.float16))
    hidden_fp8 = gs.Variable("hidden_fp8", shape=["tokens", 16])
    hidden_dq = gs.Variable("hidden_dq",
                            dtype=np.float16,
                            shape=["tokens", 16])
    weight = gs.Constant("_model.layers.0.mlp.up_proj.weight",
                         values=np.zeros((32, 16), dtype=np.uint8))
    weight_scale = gs.Constant("weight_scale",
                               values=np.array(1.0, dtype=np.float16))
    weight_dq = gs.Variable("weight_dq", dtype=np.float16, shape=[32, 16])
    output = gs.Variable("output", dtype=np.float16, shape=["tokens", 32])
    nodes = [
        gs.Node(op="QuantizeLinear",
                attrs={"output_dtype": 17},
                inputs=[hidden, activation_scale],
                outputs=[hidden_fp8]),
        gs.Node(op="DequantizeLinear",
                inputs=[hidden_fp8, activation_scale],
                outputs=[hidden_dq]),
        gs.Node(op="DequantizeLinear",
                inputs=[weight, weight_scale],
                outputs=[weight_dq]),
        gs.Node(op="Gemm",
                name="node_Gemm_0",
                attrs={
                    "alpha": 1.0,
                    "transA": 0,
                    "transB": 1
                },
                inputs=[hidden_dq, weight_dq],
                outputs=[output]),
    ]
    return gs.Graph(nodes=nodes, inputs=[hidden], outputs=[output])


def test_fp16_gemm_match_preserves_transposed_weight_semantics():
    hidden = gs.Variable("hidden", dtype=np.float16, shape=["tokens", 16])
    weight = gs.Constant("_model.layers.0.mlp.up_proj.weight",
                         values=np.zeros((32, 16), dtype=np.float16))
    bias = gs.Constant("bias", values=np.zeros((32, ), dtype=np.float16))
    output = gs.Variable("output", dtype=np.float16, shape=["tokens", 32])
    node = gs.Node(op="Gemm",
                   name="node_Gemm_0",
                   attrs={
                       "alpha": 1.0,
                       "beta": 1.0,
                       "transA": 0,
                       "transB": 1
                   },
                   inputs=[hidden, weight, bias],
                   outputs=[output])
    graph = gs.Graph(nodes=[node], inputs=[hidden], outputs=[output])

    matches = _match_fp16_gemm(graph)

    assert len(matches) == 1
    assert matches[0].input is hidden
    assert matches[0].output is output
    assert matches[0].weight_shape == (16, 32)
    assert matches[0].name == "/layers/0/mlp/up_proj/MatMul"
    assert node.attrs == {"alpha": 1.0, "beta": 1.0, "transA": 0, "transB": 1}


def test_fp8_gemm_match_supports_token_major_gemm_export():
    matches = _match_fp8_gemm(_fp8_gemm_graph())

    assert len(matches) == 1
    assert matches[0].input.name == "hidden"
    assert matches[0].output.name == "output"
    assert matches[0].weight_shape == (16, 32)
    assert matches[0].name == "/layers/0/mlp/up_proj/MatMul"


def test_insert_lora_rejects_graph_without_eligible_linear(tmp_path):
    value = onnx.helper.make_tensor_value_info("value",
                                               onnx.TensorProto.FLOAT16,
                                               ["tokens", 16])
    output = onnx.helper.make_tensor_value_info("output",
                                                onnx.TensorProto.FLOAT16,
                                                ["tokens", 16])
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("Identity", ["value"], ["output"])],
        "no-linear", [value], [output])
    onnx.save(onnx.helper.make_model(graph), tmp_path / "model.onnx")

    with pytest.raises(ValueError, match="no eligible linear layers"):
        insert_lora_and_save(str(tmp_path))


def test_fp16_gemm_match_skips_scaled_base_output():
    assert _match_fp16_gemm(_gemm_graph(alpha=0.5)) == []


def test_fp16_gemm_match_skips_noncanonical_weight_initializer():
    assert _match_fp16_gemm(_gemm_graph(weight_name="weight")) == []


def test_canonical_lm_head_is_excluded_actionably(tmp_path):
    graph = _gemm_graph(weight_name="_model.lm_head.weight")
    assert [match.name
            for match in _match_fp16_gemm(graph)] == ["/lm_head/MatMul"]
    onnx.save(gs.export_onnx(graph), tmp_path / "model.onnx")

    with pytest.raises(ValueError, match="no eligible linear layers"):
        insert_lora_and_save(str(tmp_path))


@pytest.mark.parametrize("graph", [
    _gemm_graph(alpha=0.5),
    _gemm_graph(weight_name="weight"),
])
def test_insert_lora_rejects_when_every_gemm_is_skipped(tmp_path, graph):
    onnx.save(gs.export_onnx(graph), tmp_path / "model.onnx")

    with pytest.raises(ValueError, match="no eligible linear layers"):
        insert_lora_and_save(str(tmp_path))


@pytest.mark.parametrize("key", [
    "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
    "base_model.model.language_model.model.layers.0.self_attn.q_proj.lora_A.weight",
    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
    "base_model.model.vlm.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
])
def test_adapter_names_match_exported_llm_bindings(key):
    """VLM adapter keys map onto the exported text decoder's LoRA bindings."""
    assert (_process_tensor_name(key) ==
            "model.layers.0.self_attn.q_proj.lora_A.weight")


def _save_scoped_matmul(onnx_dir, scopes, k, n, config=None):
    """Write one FP16 MatMul as the dynamo exporter emits it: the weight is an
    anonymous folded constant and the module path lives only in node metadata
    (``scopes`` runs from the outermost module to the linear op)."""
    hidden = helper.make_tensor_value_info("hidden", onnx.TensorProto.FLOAT16,
                                           ["tokens", k])
    output = helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT16,
                                           ["tokens", n])
    weight = numpy_helper.from_array(np.zeros((k, n), dtype=np.float16),
                                     "val_0")
    node = helper.make_node("MatMul", ["hidden", "val_0"], ["linear_0"],
                            name="node_linear_0")
    node.metadata_props.add(key="pkg.torch.onnx.name_scopes",
                            value=repr(["", *scopes, "linear_0"]))
    consumer = helper.make_node("Identity", ["linear_0"], ["output"])
    graph = helper.make_graph([node, consumer],
                              "scoped", [hidden], [output],
                              initializer=[weight])
    onnx.save(helper.make_model(graph), onnx_dir / "model.onnx")
    if config is not None:
        (onnx_dir / "config.json").write_text(json.dumps(config))


def test_fp16_matmul_lora_bindings_use_exporter_module_scope(tmp_path):
    """An FP16 MatMul's LoRA inputs carry its innermost module path, which
    adapters use."""
    _save_scoped_matmul(
        tmp_path,
        ["_model.model.layers.0.mlp", "_model.model.layers.0.mlp.gate_proj"],
        16, 32)

    insert_lora_and_save(str(tmp_path))

    model = onnx.load(tmp_path / "lora_model.onnx")
    stem = "model.layers.0.mlp.gate_proj"
    assert {i.name
            for i in model.graph.input if "lora" in i.name
            } == {f"{stem}.lora_A.weight", f"{stem}.lora_B.weight"}


def test_fused_qkv_lora_binds_each_projection_in_fused_order(tmp_path):
    """A fused QKV GEMM exposes q/k/v adapter inputs whose deltas land on the
    Q, K and V slices of the fused output, in that order."""
    _save_scoped_matmul(tmp_path,
                        ["_model.model.layers.0.self_attn.qkv_proj_fused"],
                        8,
                        16,
                        config={
                            "num_attention_heads": 2,
                            "num_key_value_heads": 1,
                            "head_dim": 4,
                        })

    insert_lora_and_save(str(tmp_path))

    attn = "model.layers.0.self_attn"
    feeds = {"hidden": np.ones((1, 8), dtype=np.float16)}
    for scale, (proj, width) in enumerate(
        (("q_proj", 8), ("k_proj", 4), ("v_proj", 4)), start=1):
        feeds[f"{attn}.{proj}.lora_A.weight"] = np.ones((8, 1),
                                                        dtype=np.float16)
        feeds[f"{attn}.{proj}.lora_B.weight"] = np.full((1, width),
                                                        scale,
                                                        dtype=np.float16)
    model = onnx.load(tmp_path / "lora_model.onnx")
    (output, ) = reference.ReferenceEvaluator(model).run(None, feeds)
    np.testing.assert_array_equal(
        output[0],
        np.concatenate([np.full(8, 8.0),
                        np.full(4, 16.0),
                        np.full(4, 24.0)]).astype(np.float16))


@pytest.mark.parametrize("config", [
    None, {
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 2
    }
])
def test_fused_qkv_lora_rejects_unresolvable_qkv_widths(tmp_path, config):
    """Fused QKV insertion fails loudly when config.json Q/K/V widths are absent
    or do not sum to the fused output width."""
    _save_scoped_matmul(tmp_path,
                        ["_model.model.layers.0.self_attn.qkv_proj_fused"],
                        8,
                        16,
                        config=config)
    with pytest.raises(ValueError, match="fused QKV"):
        insert_lora_and_save(str(tmp_path))
