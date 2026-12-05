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
"""Model tokenizer contracts for Gemma4 checkpoint conversion."""

import json
import types

import pytest

from experimental.checkpoint_converters import schema, writer
from experimental.checkpoint_converters.models.gemma4 import (flax_adapter,
                                                              tokenizer,
                                                              variant)
from experimental.checkpoint_converters.models.gemma4 import \
    writer as gemma_writer

from ... import tokenizer_fixtures


def _custom_assets():
    assets = tokenizer_fixtures._compatible_tokenizer_assets()
    value = assets["tokenizer.json"]
    remap = {
        token["id"]: index + 10
        for index, token in enumerate(value["added_tokens"])
    }
    for token in value["added_tokens"]:
        token["id"] = remap[token["id"]]
        if token["content"] == "<bos>":
            token["content"] = "<model_bos>"
    vocab = {
        f"token_{index}": index
        for index in range(512) if index not in remap.values()
    }
    vocab.update(
        {token["content"]: token["id"]
         for token in value["added_tokens"]})
    value["model"]["vocab"] = vocab
    assets["tokenizer_config.json"]["bos_token"] = "<model_bos>"
    generation = assets["generation_config.json"]
    for key, ids in generation.items():
        generation[key] = [remap[token_id] for token_id in ids] if isinstance(
            ids, list) else remap[ids]
    value["post_processor"] = {
        "type": "TemplateProcessing",
        "special_tokens": {
            "<model_bos>": {
                "tokens": ["<model_bos>"],
                "ids": [12]
            }
        },
    }
    return assets


@pytest.mark.parametrize("spec",
                         list(variant.VARIANTS.values()),
                         ids=lambda spec: spec.name)
def test_custom_tokenizer_controls_config_and_embedding_shapes(spec):
    """Both architectures propagate custom vocab capacity and model token IDs."""
    metadata = tokenizer.ModelTokenizer.from_assets(_custom_assets())
    shape = (512, spec.dimensions["hidden_size"])
    source = {
        "embedder": {
            "input_embedding": types.SimpleNamespace(shape=shape)
        }
    }
    adapter = flax_adapter.Gemma4FlaxAdapter.from_checkpoint(
        source, spec, metadata)
    config = adapter.build_config()
    text = config["text_config"]
    assert text["vocab_size"] == text["vocab_size_per_layer_input"] == 512
    assert [
        text[f"{role}_token_id"] for role in ("bos", "eos", "pad", "mask")
    ] == [12, 11, 10, 14]
    assert [
        config[f"{role}_token_id"]
        for role in ("audio", "boa", "boi", "eoa", "eoi", "image", "video")
    ] == [30, 28, 27, 32, 31, 29, 33]
    assert config["eoa_token_index"] == 32
    assert config["eos_token_id"] == [11, 26, 19]
    rule = adapter.select_rule(("embedder", "input_embedding"), shape)[0]
    assert rule.target_shapes == (shape, )
    if spec.ple is not None:
        rule = adapter.select_rule(("embedder", "per_layer_embeddings"),
                                   (512, 35, 256))[0]
        assert rule.target_shapes == ((512, 8960), )
        with pytest.raises(schema.ShapeMismatch):
            adapter.select_rule(("embedder", "per_layer_embeddings"),
                                (513, 35, 256))


@pytest.mark.parametrize("shape", [(513, 1536), (512, 8)])
def test_checkpoint_tokenizer_mismatch_is_rejected(shape):
    """Embedding capacity and hidden width must match the bound model."""
    metadata = tokenizer.ModelTokenizer.from_assets(_custom_assets())
    source = {
        "embedder": {
            "input_embedding": types.SimpleNamespace(shape=shape)
        }
    }
    with pytest.raises(schema.ShapeMismatch):
        flax_adapter.Gemma4FlaxAdapter.from_checkpoint(source,
                                                       variant.E2B_IT_VARIANT,
                                                       metadata)


@pytest.mark.parametrize(
    "defect", ["added_token", "eos", "decoder_special", "post_processor"])
def test_cross_file_token_id_conflicts_are_rejected(defect):
    """Tokenizer files must agree on token identity, classification and stop IDs."""
    assets = _custom_assets()
    if defect == "added_token":
        assets["tokenizer.json"]["added_tokens"].append({
            "id": 401,
            "content": "token_400",
            "special": False
        })
    elif defect == "eos":
        assets["generation_config.json"]["eos_token_id"].append(512)
    elif defect == "decoder_special":
        assets["tokenizer_config.json"]["added_tokens_decoder"] = {
            "400": {
                "content": "token_400",
                "special": True
            }
        }
    else:
        assets["tokenizer.json"]["post_processor"]["special_tokens"][
            "<model_bos>"]["ids"] = [2]
    with pytest.raises(schema.ConversionError):
        tokenizer.ModelTokenizer.from_assets(assets)


def test_generation_allows_scalar_eos_and_added_only_vocabulary():
    """Generation may use a scalar EOS and vocabulary may include added-only tokens."""
    assets = _custom_assets()
    assets["generation_config.json"]["eos_token_id"] = 11
    assets["tokenizer.json"]["added_tokens"].append({
        "id": 512,
        "content": "<new_token>",
        "special": True
    })
    metadata = tokenizer.ModelTokenizer.from_assets(assets)
    assert metadata.vocab_size == 513
    assert metadata.eos_token_ids == (11, )


def test_publication_rejects_tokenizer_changed_after_resolution(tmp_path):
    """Writer refuses assets that no longer match the generated configuration."""
    _, tokenizer_path, output = tokenizer_fixtures.create_conversion_paths(
        tmp_path)
    metadata = tokenizer.validate_tokenizer_assets(tokenizer_path)
    generation = json.loads(
        (tokenizer_path / "generation_config.json").read_text())
    generation["eos_token_id"] = 1
    (tokenizer_path / "generation_config.json").write_text(
        json.dumps(generation))
    output.mkdir()
    policy = gemma_writer.Gemma4CheckpointWritePolicy(tokenizer=metadata)
    with pytest.raises(schema.ConversionError):
        writer.HFCheckpointWriter(output, 1024,
                                  policy).copy_required_tokenizer_files(
                                      tokenizer_path, output)
