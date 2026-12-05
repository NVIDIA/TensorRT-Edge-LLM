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
"""Writes the runtime's own files of an engine directory for a non-TensorRT backend.

    python write_runtime_files.py --hf-dir HF_CHECKPOINT --out ENGINE_DIR --backend NAME \
        [--max-batch-size 4] [--max-input-len 1024] [--max-kv-cache-capacity 4096] [--max-kv-pool-pages P]

Writes config.json, embedding.safetensors, tokenizer files, chat_template.jinja and backend.json from a
HuggingFace checkpoint of a dense decoder-only attention model (Qwen3, Llama and similar), FP16 KV cache. It does
not write the backend's own artifact. Run it from the repository root with PYTHONPATH=$PWD and a Python that has
torch, safetensors and transformers, so that it imports this checkout's tensorrt_edgellm.
"""
import argparse
import json
import math
import os

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tensorrt_edgellm import __version__
from tensorrt_edgellm.builder.core.artifacts.tokenizer import (
    copy_tokenizer_artifacts, write_tokenizer_json_if_missing)
from tensorrt_edgellm.chat_template import write_chat_template

TOKENS_PER_PAGE = 128


def _eos_ids(hf_dir, hf_config):
    ids = []
    for source in (hf_config,
                   _read_json(os.path.join(hf_dir, "generation_config.json"))):
        value = source.get("eos_token_id")
        for token in (value if isinstance(value, list) else [value]):
            if isinstance(token, int) and token not in ids:
                ids.append(token)
    return ids


def _read_json(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def _embedding(hf_dir):
    index = _read_json(os.path.join(hf_dir, "model.safetensors.index.json"))
    files = sorted(set(
        index["weight_map"].values())) if index else ["model.safetensors"]
    for name in files:
        with safe_open(os.path.join(hf_dir, name), framework="pt") as f:
            for key in f.keys():
                if key.endswith("embed_tokens.weight"):
                    return f.get_tensor(key).to(torch.float16).contiguous()
    raise SystemExit(f"no *embed_tokens.weight tensor in {hf_dir}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend",
                    required=True,
                    help="name the backend is registered under")
    ap.add_argument("--max-batch-size", type=int, default=4)
    ap.add_argument("--max-input-len", type=int, default=1024)
    ap.add_argument("--max-kv-cache-capacity", type=int, default=4096)
    ap.add_argument(
        "--max-kv-pool-pages",
        type=int,
        default=0,
        help=
        "pages per layer pool; default and minimum is max-batch-size * ceil(capacity / 128). "
        "Context reuse needs more, to retain pages across requests")
    args = ap.parse_args()

    hf = _read_json(os.path.join(args.hf_dir, "config.json"))
    if not hf:
        raise SystemExit(f"no config.json in {args.hf_dir}")
    if args.max_input_len > args.max_kv_cache_capacity:
        raise SystemExit(
            "--max-input-len must not exceed --max-kv-cache-capacity")
    os.makedirs(args.out, exist_ok=True)

    heads = hf["num_attention_heads"]
    pages_per_sequence = math.ceil(args.max_kv_cache_capacity /
                                   TOKENS_PER_PAGE)
    min_pages = args.max_batch_size * pages_per_sequence
    pool_pages = args.max_kv_pool_pages or min_pages
    if pool_pages < min_pages:
        raise SystemExit(f"--max-kv-pool-pages must be at least {min_pages}")
    rope_scaling = hf.get("rope_scaling") or {"type": "default"}
    config = {
        "edgellm_version":
        __version__,
        "model":
        hf.get("model_type", ""),
        "engine_role":
        "llm",
        "spec_decode_type":
        "none",
        "num_hidden_layers":
        hf["num_hidden_layers"],
        "hidden_size":
        hf["hidden_size"],
        "num_attention_heads":
        heads,
        "num_key_value_heads":
        hf.get("num_key_value_heads", heads),
        "head_dim":
        hf.get("head_dim", hf["hidden_size"] // heads),
        "vocab_size":
        hf["vocab_size"],
        "max_position_embeddings":
        hf.get("max_position_embeddings", args.max_kv_cache_capacity),
        "rope_theta":
        float(hf.get("rope_theta", 10000.0)),
        "rope_scaling":
        rope_scaling,
        "partial_rotary_factor":
        hf.get("partial_rotary_factor", 1.0),
        "kv_cache_dtype":
        "fp16",
        "eos_token_id":
        _eos_ids(args.hf_dir, hf),
        "builder_config": {
            "max_batch_size": args.max_batch_size,
            "max_input_len": args.max_input_len,
            "max_kv_cache_capacity": args.max_kv_cache_capacity,
            "max_kv_pool_pages": pool_pages,
            "max_lora_rank": 0,
            "ragged_backend": "entry_padded_compatibility",
        },
    }
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    save_file({"embedding": _embedding(args.hf_dir)},
              os.path.join(args.out, "embedding.safetensors"))
    copy_tokenizer_artifacts(args.hf_dir, args.out)
    write_tokenizer_json_if_missing(args.hf_dir, args.out)
    write_chat_template(args.hf_dir, args.out)
    with open(os.path.join(args.out, "backend.json"), "w") as f:
        json.dump({"backend": args.backend}, f)
    print(f"wrote runtime files for backend '{args.backend}' to {args.out}")


if __name__ == "__main__":
    main()
