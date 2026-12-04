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
"""Export the InternVL Safety decoder and visual encoder."""

import dataclasses
import json
import logging
import re
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)


def _image_token_id(model_dir: Path, config: dict):
    if config.get("image_token_id") is not None:
        return config["image_token_id"]
    tokenizer_path = model_dir / "tokenizer.json"
    if tokenizer_path.is_file():
        with tokenizer_path.open() as stream:
            tokenizer = json.load(stream)
        for entry in tokenizer.get("added_tokens", []):
            if entry.get("content") == "<IMG_CONTEXT>":
                return int(entry["id"])
        for token_id, entry in tokenizer.get("added_tokens_decoder",
                                             {}).items():
            if entry.get("content") == "<IMG_CONTEXT>":
                return int(token_id)
    for name in ("added_tokens.json", "vocab.json"):
        path = model_dir / name
        if path.is_file():
            with path.open() as stream:
                tokens = json.load(stream)
            if "<IMG_CONTEXT>" in tokens:
                return int(tokens["<IMG_CONTEXT>"])
    logger.warning("Could not resolve <IMG_CONTEXT> in %s", model_dir)
    return None


def _load_visual_weights(model_dir: Path) -> dict:
    import torch
    from safetensors import torch as safetensors_torch

    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        shards = sorted(model_dir.glob("pytorch_model*.bin")) or sorted(
            model_dir.glob("*.bin"))
    if not shards:
        raise ValueError(f"No checkpoint weights found in {model_dir}")
    weights = {}
    for shard in shards:
        tensors = (safetensors_torch.load_file(str(shard), device="cpu")
                   if shard.suffix == ".safetensors" else torch.load(
                       shard, map_location="cpu", weights_only=True))
        weights.update({
            key: value
            for key, value in tensors.items()
            if key.removeprefix("model.").startswith((
                "vision_model.", "mlp1.", "vision_tower.",
                "multi_modal_projector."))
        })
    return weights


def _map_hf_visual_name(name: str) -> str:
    name = name.removeprefix("model.")
    if name.startswith("multi_modal_projector."):
        part, separator, suffix = name[len("multi_modal_projector."
                                           ):].partition(".")
        projector = {"layer_norm": "0", "linear_1": "1", "linear_2": "3"}
        return f"mlp1.{projector[part]}{separator}{suffix}"
    if not name.startswith("vision_tower."):
        return name
    name = name.replace("vision_tower.", "vision_model.", 1)
    for source, target in (
        ("embeddings.cls_token", "embeddings.class_embedding"),
        ("embeddings.patch_embeddings.projection.",
         "embeddings.patch_embedding."),
        ("embeddings.position_embeddings", "embeddings.position_embedding"),
        ("encoder.layer.", "encoder.layers."),
        (".attention.projection_layer", ".attn.proj"),
        (".attention.", ".attn."),
        (".layernorm_before", ".norm1"),
        (".layernorm_after", ".norm2"),
        (".lambda_1", ".ls1"),
        (".lambda_2", ".ls2"),
    ):
        name = name.replace(source, target)
    return name


def _visual_model_config(model_config, weights: dict):
    from .... import config as config_module

    # Resolve exclusions and mixed precision in the checkpoint namespace before
    # renaming modules; wildcard exclusions need not survive a name translation.
    overrides = {}
    for key in weights:
        if not key.endswith(".weight"):
            continue
        source_name = key[:-len(".weight")]
        name = config_module._normalize_module_name(source_name)
        quant_type = config_module.module_quant_type(name, model_config)
        if (source_name + ".weight_scale" not in weights
                and name not in model_config.quant.layer_overrides):
            quant_type = "fp16"
        overrides[_map_hf_visual_name(name)] = quant_type
    return dataclasses.replace(model_config,
                               quant=dataclasses.replace(
                                   model_config.quant,
                                   excluded=[],
                                   layer_overrides=overrides))


def _map_hf_visual_weights(weights: dict) -> dict:

    mapped = {}
    qkv_groups = {}
    for key, tensor in weights.items():
        match = re.fullmatch(
            r"vision_tower\.encoder\.layer\.(\d+)\.attention\.([qkv])_proj\.(weight|bias)",
            key.removeprefix("model."))
        if match:
            layer, projection, suffix = match.groups()
            qkv_groups.setdefault((layer, suffix), set()).add(projection)
        name = _map_hf_visual_name(key)
        if name in mapped:
            raise ValueError(f"Duplicate Safety visual tensor: {name}")
        mapped[name] = tensor
    for (layer, suffix), projections in qkv_groups.items():
        if projections != {"q", "k", "v"}:
            raise ValueError(f"Incomplete HF visual QKV at layer {layer}")
    return mapped


def _normalize_hf_visual_config(config: dict) -> dict:
    config = dict(config, vision_config=dict(config["vision_config"]))
    vision = config["vision_config"]
    if (vision.get("use_qk_norm", False)
            or config.get("projector_hidden_act", "gelu") != "gelu"
            or not vision.get("attention_bias", True)
            or not vision.get("use_mean_pooling", True)
            or config.get("vision_feature_layer", -1) != -1 or config.get(
                "vision_feature_select_strategy", "default") != "default"):
        raise ValueError(
            "Unsupported native HF InternVL Safety visual configuration")
    for name in ("image_size", "patch_size"):
        value = vision[name]
        if isinstance(value, list):
            if len(value) != 2 or value[0] != value[1]:
                raise ValueError(
                    f"Safety visual export requires square {name}")
            vision[name] = value[0]
    return config


def _export_visual(model_dir: Path, output_dir: Path, config: dict,
                   model_config, image_token_id) -> None:
    import torch

    from .. import onnx_export
    from . import modeling_visual, onnx_translation

    weights = _load_visual_weights(model_dir)
    model_config = _visual_model_config(model_config, weights)
    if config.get("model_type") == "internvl":
        weights = _map_hf_visual_weights(weights)
    model = modeling_visual.build_internvl_visual(config,
                                                  weights,
                                                  model_config,
                                                  dtype=torch.float16)
    output_dir.mkdir(parents=True, exist_ok=True)
    inputs, input_names, output_names, shapes = model.get_onnx_export_args(
        config, "cpu")
    onnx_export.export_visual(
        model,
        inputs,
        output_dir / "model.onnx",
        input_names,
        output_names,
        shapes,
        translation_table=onnx_translation.get_custom_translation_table())

    vision_config = dict(config["vision_config"], model_type="internvl")
    for name in ("image_size", "patch_size"):
        if isinstance(vision_config.get(name), int):
            vision_config[name] = [vision_config[name], vision_config[name]]
    runtime_config = {
        "model_type": "internvl",
        "vision_config": vision_config,
        "text_config": config.get("text_config") or config["llm_config"],
        "downsample_ratio": config["downsample_ratio"],
    }
    if image_token_id is not None:
        runtime_config["image_token_id"] = image_token_id
    with (output_dir / "config.json").open("w") as stream:
        json.dump(runtime_config, stream, indent=2)

    preprocessor = model_dir / "preprocessor_config.json"
    processor = model_dir / "processor_config.json"
    if preprocessor.is_file():
        shutil.copy2(preprocessor, output_dir)
    elif processor.is_file():
        with processor.open() as stream:
            image_processor = json.load(stream).get("image_processor")
        if image_processor:
            with (output_dir / "preprocessor_config.json").open("w") as stream:
                json.dump(image_processor, stream, indent=2)


def _write_llm_runtime_config(model_dir: Path, llm_dir: Path, config: dict,
                              image_token_id) -> None:
    config_path = llm_dir / "config.json"
    with config_path.open() as stream:
        llm_config = json.load(stream)
    if image_token_id is not None:
        llm_config["image_token_id"] = image_token_id
    if config["model_type"] == "internvl_chat":
        import transformers

        # The original chat provider stops at the tokenizer's conversation EOS,
        # not the nested decoder's base-model EOS.
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            str(model_dir), local_files_only=True, trust_remote_code=False)
        if (tokenizer.eos_token_id is None
                or tokenizer.eos_token_id == tokenizer.unk_token_id
                or not 0 <= tokenizer.eos_token_id < llm_config["vocab_size"]):
            raise ValueError(
                "InternVL chat tokenizer requires a valid EOS token")
        llm_config["eos_token_id"] = [tokenizer.eos_token_id]
    with config_path.open("w") as stream:
        json.dump(llm_config, stream, indent=2)


def export_model(model_dir: Path,
                 output_dir: Path,
                 config: dict,
                 *,
                 skip_visual=False,
                 num_decoder_layers=None,
                 reduced_vocab_dir="") -> None:
    """Export InternVL components and their runtime configuration."""
    if config.get("model_type") not in ("internvl_chat", "internvl"):
        raise ValueError("Expected an InternVL checkpoint")
    if config.get("model_type") == "internvl":
        config = _normalize_hf_visual_config(config)
    config.setdefault("downsample_ratio", 0.5)

    from .. import onnx_export
    from . import modeling_internvl, onnx_translation

    model = modeling_internvl.load_safety_llm(
        str(model_dir),
        num_decoder_layers=num_decoder_layers,
        reduced_vocab_dir=reduced_vocab_dir or None)
    model_config = model.config
    llm_dir = output_dir / "llm"
    onnx_export.export_decoder(
        model,
        llm_dir / "model.onnx",
        model_dir=str(model_dir),
        reduced_vocab_dir=reduced_vocab_dir,
        translation_table=onnx_translation.get_custom_translation_table())
    del model
    image_token_id = _image_token_id(model_dir, config)
    _write_llm_runtime_config(model_dir, llm_dir, config, image_token_id)
    if not skip_visual:
        _export_visual(model_dir, output_dir / "visual", config, model_config,
                       image_token_id)
