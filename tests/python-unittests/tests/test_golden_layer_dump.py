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
"""Exercise the numeric golden with a real CPU checkpoint and tokenizer."""

import json
import subprocess
import sys

import tokenizers
import torch
import transformers
from safetensors import torch as safetensors_torch


def test_golden_tokenizer_reuses_native_model_config(tmp_path, repo_root):
    """A native golden must not execute checkpoint remote config while tokenizing."""
    checkpoint = tmp_path / "checkpoint"
    config = transformers.LlamaConfig(vocab_size=8,
                                      hidden_size=16,
                                      intermediate_size=32,
                                      num_hidden_layers=1,
                                      num_attention_heads=2,
                                      num_key_value_heads=1,
                                      max_position_embeddings=64)
    transformers.LlamaForCausalLM(config).save_pretrained(checkpoint)
    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({
            "<unk>": 0,
            "hello": 1
        },
                                    unk_token="<unk>"))
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="<unk>",
        pad_token="<unk>").save_pretrained(checkpoint)
    tokenizer_config = checkpoint / "tokenizer_config.json"
    metadata = json.loads(tokenizer_config.read_text())
    metadata.pop("tokenizer_class", None)
    tokenizer_config.write_text(json.dumps(metadata))
    model_config = checkpoint / "config.json"
    metadata = json.loads(model_config.read_text())
    metadata["auto_map"] = {"AutoConfig": "remote_config.RejectRemoteConfig"}
    model_config.write_text(json.dumps(metadata))
    (checkpoint / "remote_config.py").write_text(
        "from transformers import PreTrainedConfig\n"
        "class RejectRemoteConfig(PreTrainedConfig):\n"
        "    def __init__(self, *args, **kwargs):\n"
        "        raise KeyError('conv')\n")
    inputs = tmp_path / "requests.json"
    inputs.write_text(
        json.dumps({
            "apply_chat_template":
            False,
            "max_generate_length":
            2,
            "requests": [{
                "messages": [{
                    "role": "user",
                    "content": "hello"
                }]
            }],
        }))
    output = tmp_path / "golden.safetensors"
    result = subprocess.run([
        sys.executable,
        str(repo_root / "tests" / "golden_layer_dump.py"), "--ckpt",
        str(checkpoint), "--input-file",
        str(inputs), "--num-layers", "1", "--device", "cpu", "--out",
        str(output)
    ],
                            text=True,
                            capture_output=True,
                            check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    dumps = safetensors_torch.load_file(output)
    assert torch.isfinite(dumps["round_0.logits"]).all()
