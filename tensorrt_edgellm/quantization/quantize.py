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
"""Quantize a HuggingFace LLM and export a unified checkpoint.

Loads a model via ``AutoModelForCausalLM`` (with ``AutoModelForImageTextToText``
fallback for VLMs), runs ModelOpt quantization, and writes a unified safetensors
checkpoint consumable by the checkpoint-based ``tensorrt_edgellm`` exporter.
"""

import gc
import json
import os
import shutil
import time
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from types import MethodType
from typing import Any, Iterable, Optional, Union

import modelopt.torch.quantization as mtq
import torch
from modelopt.torch.export import export_hf_checkpoint
from modelopt.torch.quantization.utils import is_quantized
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (AutoConfig, AutoModel, AutoModelForCausalLM,
                          AutoModelForImageTextToText,
                          AutoModelForTextToWaveform, AutoProcessor,
                          AutoTokenizer)

from ..chat_template import provider_compat_dir
from ..checkpoint.checkpoint_utils import _MOE_COUNT_KEYS, _MOE_SIZING_KEYS
from ..checkpoint.component_prefixes import VISUAL_PREFIXES
from ..checkpoint.model_types import canonical_config
from ..config import _MTP_CONFIG_MODEL_TYPES
from .datasets import (AudioDataset, ImageDataset, TextDataset, dataset_name,
                       resolve_dataset)
from .quantization_configs import (append_quant_cfg_entries,
                                   build_quant_config,
                                   split_lm_head_calibration)
from .qwen3_asr_loader import (asr_calibration_dataloader, is_qwen3_asr_model,
                               load_qwen3_asr_joint_for_calibration,
                               postprocess_qwen3_asr_checkpoint)
from .qwen3_cp_loader import (has_code_predictor, is_qwen3_next_omni,
                              qwen3_cp_calibration_loop,
                              qwen3_next_cp_calibration_loop)
from .qwen3_omni import (_copy_vocoder_dir, _load_omni_model,
                         is_omni_model_dir, quantize_and_export_omni)

_ALPAMAYO_SPECIAL_TOKEN_NAMES = (
    "prompt_start",
    "prompt_end",
    "image_start",
    "image_pre_tkn",
    "image_end",
    "traj_history_start",
    "traj_history_pre_tkn",
    "traj_history_end",
    "cot_start",
    "cot_end",
    "meta_action_start",
    "meta_action_end",
    "traj_future_start",
    "traj_future_pre_tkn",
    "traj_future_end",
    "traj_history",
    "traj_future",
    "image_pad",
    "vectorized_wm",
    "vectorized_wm_start",
    "vectorized_wm_end",
    "vectorized_wm_pre_tkn",
    "route_start",
    "route_pad",
    "route_end",
    "question_start",
    "question_end",
    "answer_start",
    "answer_end",
)

_ALPAMAYO_TRAJECTORY_TOKENS = {
    "history": "<|traj_history|>",
    "future": "<|traj_future|>",
    "history_start": "<|traj_history_start|>",
    "future_start": "<|traj_future_start|>",
    "history_end": "<|traj_history_end|>",
    "future_end": "<|traj_future_end|>",
}

# transformers 5.17 builds these tokenizers from the Hub's tokenizer_class
# (Qwen2Tokenizer), whose pre-tokenizer regex drops \p{M}. Each value is a
# tokenizer_type that 5.17 maps to Qwen3_5Tokenizer.
# TODO: Remove once the pinned transformers is 5.18+, which builds them by
# model type.
_TOKENIZER_BY_MODEL_TYPE = {
    "qwen3_5": "qwen3_5",
    "qwen3_5_moe": "qwen3_5_moe",
    "qwen3_5_moe_text": "qwen3_5_moe",
    "qwen4_exp": "qwen4_exp",
}

_GEMMA4_E2B_TEXT_GEOMETRY = (1536, 35)  # Hidden size and decoder layer count.


def _text_calib_dataloader(tokenizer,
                           text_dataset: TextDataset,
                           batch_size=1,
                           num_samples=512,
                           max_length=512):
    """Return a DataLoader of tokenised ``input_ids`` for calibration.

    ``text_dataset`` is a text generator function; the first ``num_samples``
    non-empty strings it yields are tokenized.
    """
    texts = list(islice(text_dataset(), num_samples))
    if not texts:
        raise ValueError(
            f"Text calibration dataset {dataset_name(text_dataset)!r} yielded "
            f"no samples. Check dataset access / fields.")

    enc = tokenizer(texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length)
    return DataLoader(enc["input_ids"], batch_size=batch_size, shuffle=False)


def _is_nemotron_h_model(model_dir: str) -> bool:
    """True if ``<model_dir>/config.json`` declares ``model_type == "nemotron_h"``."""
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.exists(config_path):
        return False
    try:
        with open(config_path) as f:
            return json.load(f).get("model_type") == "nemotron_h"
    except (OSError, ValueError):
        return False


def _is_phi4mm_model(model_dir: str) -> bool:
    """True if ``<model_dir>/config.json`` declares a Phi-4MM checkpoint."""
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.exists(config_path):
        return False
    try:
        with open(config_path) as f:
            model_type = json.load(f).get("model_type")
        return model_type in ("phi4mm", "phi4_multimodal")
    except (OSError, ValueError):
        return False


def _is_qwen3_tts_model(model_dir: str) -> bool:
    """True if ``<model_dir>/config.json`` declares a Qwen3-TTS checkpoint."""
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.exists(config_path):
        return False
    try:
        with open(config_path) as f:
            return json.load(f).get("model_type") == "qwen3_tts"
    except (OSError, ValueError):
        return False


def _is_dense_qwen4_exp_model(model_dir: str) -> bool:
    """True if ``<model_dir>/config.json`` declares Qwen4-Exp without experts.

    Reads the raw JSON because ``AutoConfig`` fills in 512 experts. A dense
    checkpoint whose config.json transformers 5.19 re-saved carries that
    default and is not handled here.
    """
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.exists(config_path):
        return False
    try:
        with open(config_path) as f:
            config = canonical_config(json.load(f))
    except (OSError, ValueError):
        return False
    if config.get("model_type") not in ("qwen4_exp", "qwen4_exp_text"):
        return False
    text_config = config.get("text_config") or config
    return not any(text_config.get(key) for key in _MOE_COUNT_KEYS)


def _alpamayo_config(model_dir: str) -> Optional[dict[str, Any]]:
    """Return the Alpamayo root config, or ``None`` for another family."""
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(config_path):
        return None
    try:
        with open(config_path, encoding="utf-8") as config_file:
            config = json.load(config_file)
    except (OSError, ValueError):
        return None
    return config if config.get("model_type") == "alpamayo_r1" else None


def _load_alpamayo_tokenizer(config: dict[str, Any]):
    """Build the runtime tokenizer used by Alpamayo's extended embedding."""
    reference = config.get("vlm_name_or_path", "Qwen/Qwen3-VL-8B-Instruct")
    tokenizer = AutoTokenizer.from_pretrained(reference,
                                              trust_remote_code=True)
    # Leave chat_template unset so the exporter selects the native Alpamayo
    # renderer, which inserts the trajectory-history tokens; a provider Jinja
    # would take precedence over it.
    tokenizer.chat_template = None
    trajectory_start = int(config.get("traj_token_start_idx", len(tokenizer)))
    if len(tokenizer) != trajectory_start:
        raise ValueError("Alpamayo base tokenizer length does not match "
                         f"traj_token_start_idx: {len(tokenizer)} != "
                         f"{trajectory_start}")

    tokenizer.add_tokens([
        f"<i{value}>" for value in range(int(config.get("traj_vocab_size", 0)))
    ])
    tokenizer.add_tokens(
        [f"<|{name}|>" for name in _ALPAMAYO_SPECIAL_TOKEN_NAMES],
        special_tokens=True)

    expected_vocabulary = int(config.get("vocab_size", len(tokenizer)))
    if len(tokenizer) != expected_vocabulary:
        raise ValueError("Alpamayo runtime tokenizer size does not match "
                         f"vocab_size: {len(tokenizer)} != "
                         f"{expected_vocabulary}")
    for name, expected in (config.get("traj_token_ids") or {}).items():
        token = _ALPAMAYO_TRAJECTORY_TOKENS.get(name)
        if token is None:
            continue
        actual = int(tokenizer.convert_tokens_to_ids(token))
        if actual != int(expected):
            raise ValueError(f"Alpamayo token {token!r} has ID {actual}, "
                             f"expected {expected}")
    return tokenizer


def _forward_alpamayo_vlm(model, *args, **kwargs):
    """Expose Alpamayo's VLM as its generic forward for ModelOpt tracing."""
    return model.vlm(*args, **kwargs)


def _pre_register_phi4mm_attention_for_kv_quant(
        model: torch.nn.Module) -> None:
    # ModelOpt's register_hf_attentions_on_the_fly short-circuits when ANY
    # attention in the model uses the new ALL_ATTENTION_FUNCTIONS interface
    # (SiglipAttention in the visual encoder), so Phi4MMAttention (text
    # decoder, older-style trust_remote_code module) is never registered for
    # KV-cache BMM quantization.  Pre-register it explicitly before mtq.quantize.
    import logging

    from modelopt.torch.quantization.conversion import QuantModuleRegistry
    from modelopt.torch.quantization.plugins.attention import \
        register_attention_for_kv_quant
    logger = logging.getLogger(__name__)
    registered: set[type] = set()
    for _, module in model.named_modules():
        attn_type = type(module)
        # Match Phi4MMAttention by class name: the Phi4MM text decoder fuses
        # q/k/v into a single qkv_proj, so a ``hasattr(module, "k_proj")`` gate
        # never fires for it and it is left unregistered (hf_quant_config.json
        # is then omitted). Keep a generic trust_remote_code fallback for other
        # custom attentions that expose separate q/k/v projections.
        is_phi4mm_attn = attn_type.__name__ == "Phi4MMAttention"
        is_trc_kv_attn = (getattr(attn_type, "__module__",
                                  "").startswith("transformers_modules")
                          and hasattr(module, "k_proj"))
        if ((is_phi4mm_attn or is_trc_kv_attn) and attn_type not in registered
                and QuantModuleRegistry.get(attn_type) is None):
            register_attention_for_kv_quant(attn_type)
            registered.add(attn_type)
    if not registered:
        logger.warning(
            "_pre_register_phi4mm_attention_for_kv_quant: no trust_remote_code "
            "attention modules found; KV-cache pre-registration skipped")


def _copy_phi4mm_processor_files(model_dir: str, output_dir: str) -> None:
    for name in ("preprocessor_config.json", "processor_config.json",
                 "processing_phi4mm.py"):
        src = os.path.join(model_dir, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_dir, name))


def _keep_source_tokenizer_json(model_dir: str, output_dir: str) -> None:
    """Copy the source tokenizer.json when the saved tokenizer wrote none.

    The C++ tokenizer reads only tokenizer.json; a remote tokenizer class may
    save just its own vocabulary file. A source without a root tokenizer.json
    falls back to the one in its provider compatibility directory.
    """
    dst = os.path.join(output_dir, "tokenizer.json")
    compat_dir = provider_compat_dir(model_dir)
    sources = [os.path.join(model_dir, "tokenizer.json")]
    if compat_dir is not None:
        sources.append(str(compat_dir / "tokenizer.json"))
    for src in sources:
        if os.path.isfile(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)


def _copy_provider_compat_dir(model_dir: str, output_dir: str) -> None:
    """Carry the provider compatibility directory, whose chat template the
    exporters read, into the quantized checkpoint."""
    compat_dir = provider_compat_dir(model_dir)
    if compat_dir is not None:
        shutil.copytree(compat_dir,
                        os.path.join(output_dir, compat_dir.name),
                        dirs_exist_ok=True)


def _multimodal_calib_dataloader(processor,
                                 image_dataset: ImageDataset,
                                 num_samples: int = 128,
                                 max_length: int = 512,
                                 is_phi4mm: bool = False):
    """Yield ``BatchFeature`` dicts with ``input_ids`` + ``pixel_values``.

    Streams ``(image, question)`` pairs from ``image_dataset`` through the
    model's own ``AutoProcessor`` chat template so the visual tower receives
    real activations.  Used when ``visual_quantization`` is set — text-only
    calibration would leave visual quantizers with uninitialised scales.

    Drops down to 128 samples at batch_size=1 — VLM calibration is
    GPU-memory bound; small batches are safest.
    """
    batches: list[dict[str, Any]] = []
    for image, question in image_dataset():
        messages = [{
            "role":
            "user",
            "content": [
                {
                    "type": "image",
                    "image": image
                },
                {
                    "type": "text",
                    "text": question
                },
            ],
        }]

        try:
            inputs = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
        except TypeError:
            if not is_phi4mm:
                raise
            # Phi-4MM's remote processor has a custom chat-template signature
            # that rejects ``tokenize`` / ``return_dict`` / ``return_tensors``.
            # It also uses textual image placeholders, so keep this fallback
            # Phi-4MM-only instead of applying ``<|image_1|>`` to other VLMs.
            fallback_messages = [{
                "role": "user",
                "content": f"<|image_1|>{question}",
            }]
            template_owner = processor if hasattr(
                processor, "apply_chat_template") else processor.tokenizer
            text = template_owner.apply_chat_template(
                fallback_messages, add_generation_prompt=True, tokenize=False)
            inputs = processor(text=text,
                               images=[image],
                               return_tensors="pt",
                               padding=True,
                               truncation=True,
                               max_length=max_length)

        batches.append({
            k: v
            for k, v in inputs.items() if v is not None
            and not (isinstance(v, torch.Tensor) and v.numel() == 0)
        })
        if len(batches) >= num_samples:
            break

    if not batches:
        raise RuntimeError(
            f"No usable multimodal samples from "
            f"{dataset_name(image_dataset)!r}. Check dataset access, fields, "
            "and the processor chat template.")
    return batches


def _tokenizer_kwargs(model_dir: str) -> dict[str, str]:
    """``tokenizer_type`` for AutoTokenizer / AutoProcessor, if overridden."""
    from ..chat_template import _read_json

    # Look up the checkpoint's own model_type, never its alias: a qwen4_moe
    # checkpoint ships its own tokenizer class.
    model_type = _read_json(Path(model_dir) / "config.json").get("model_type")
    tokenizer_type = _TOKENIZER_BY_MODEL_TYPE.get(model_type)
    return {"tokenizer_type": tokenizer_type} if tokenizer_type else {}


def _aliased_config_kwargs(model_dir: str) -> dict[str, Any]:
    """``config`` for ``from_pretrained`` when the checkpoint names its model
    type by an alias the installed Transformers may not know."""
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(config_path):
        return {}
    with open(config_path, encoding="utf-8") as f:
        source = json.load(f)
    renamed = canonical_config(source)
    if renamed is source:
        return {}
    return {"config": AutoConfig.for_model(**renamed)}


def _restore_source_model_types(model_dir: str, output_dir: str) -> None:
    """Write the source model types back over the aliased names that
    ``save_pretrained`` wrote, so the quantized checkpoint keeps the
    published names."""
    source_path = os.path.join(model_dir, "config.json")
    output_path = os.path.join(output_dir, "config.json")
    if not (os.path.isfile(source_path) and os.path.isfile(output_path)):
        return
    with open(source_path, encoding="utf-8") as f:
        source = json.load(f)
    if canonical_config(source) is source:
        return
    with open(output_path, encoding="utf-8") as f:
        exported = json.load(f)
    exported["model_type"] = source["model_type"]
    for key in ("text_config", "vision_config"):
        source_sub, exported_sub = source.get(key), exported.get(key)
        if (isinstance(source_sub, dict) and isinstance(exported_sub, dict)
                and "model_type" in source_sub):
            exported_sub["model_type"] = source_sub["model_type"]
    with open(output_path + ".tmp", "w", encoding="utf-8") as output:
        json.dump(exported, output, indent=2)
    os.replace(output_path + ".tmp", output_path)


def _load_model(model_dir, dtype="fp16", device="cuda"):
    """Load model + tokenizer + optional processor via Auto* classes."""
    torch_dtype = torch.float16 if dtype == "fp16" else torch.bfloat16
    alpamayo_config = _alpamayo_config(model_dir)
    if alpamayo_config is not None:
        # The provider root intentionally has no tokenizer files. Its VLM
        # tokenizer is extended with trajectory tokens whose IDs must match
        # the enlarged Alpamayo embedding and LM head exactly.
        tokenizer = _load_alpamayo_tokenizer(alpamayo_config)
        processor = None
    else:
        tokenizer_kwargs = _tokenizer_kwargs(model_dir)
        tokenizer = AutoTokenizer.from_pretrained(model_dir,
                                                  trust_remote_code=True,
                                                  **tokenizer_kwargs)
        # AutoProcessor builds its own tokenizer and saves it over this one.
        try:
            processor = AutoProcessor.from_pretrained(model_dir,
                                                      trust_remote_code=True,
                                                      min_pixels=128 * 28 * 28,
                                                      max_pixels=2048 * 32 *
                                                      32,
                                                      **tokenizer_kwargs)
        except Exception:
            processor = None

    # NemotronH (hybrid Mamba+Attention): the custom modeling code imports
    # ``mamba_ssm.ops.triton.layernorm_gated`` and (when available)
    # ``causal_conv1d``. Apply the in-package patch BEFORE
    # AutoModelForCausalLM.from_pretrained so the modeling import resolves
    # against pure-PyTorch substitutes. This mirrors the
    # tensorrt-edgellm-quantize flow, which applies the same patch before
    # model loading.
    if _is_phi4mm_model(model_dir):
        from tensorrt_edgellm.lora import load_phi4mm_model
        model = load_phi4mm_model(model_dir, torch_dtype)
        model.to(device)
    elif alpamayo_config is not None:
        # Alpamayo's registered HF class is provided by the official
        # ``alpamayo_r1`` package, not Transformers itself.
        from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1
        model = AlpamayoR1.from_pretrained(model_dir,
                                           dtype=torch_dtype).to(device)
        # The provider intentionally exposes task-specific ``sample_actions``
        # rather than a generic top-level forward. ModelOpt's unified exporter
        # traces a dummy forward to recover shared LLM inputs, so route that
        # introspection through the VLM only. Action modules remain untouched.
        model.forward = MethodType(_forward_alpamayo_vlm, model)
    elif _is_qwen3_tts_model(model_dir):
        # No released transformers registers model_type="qwen3_tts" and the
        # checkpoint ships no modeling code, so the AutoModel factories below
        # cannot build it.
        from .models.qwen3_tts import Qwen3TTSForCalibration
        model = Qwen3TTSForCalibration.from_pretrained(model_dir, torch_dtype,
                                                       device)
    elif is_qwen3_asr_model(model_dir):
        # Qwen3-ASR HF ckpt declares model_type="qwen3_asr" but ships no
        # modeling code, so the AutoModel factories below would fail. We
        # build a *joint* calibration model: a vanilla Qwen3ForCausalLM
        # text decoder with the from-scratch Qwen3ASRAudioEncoder attached
        # as an ``audio_tower`` submodule plus a custom forward that
        # splices audio embeddings into the text input embedding stream
        # at <|audio_pad|> positions. ModelOpt's mtq.quantize walks the
        # joint module tree, so the same forward_loop drives both halves
        # under realistic ASR-shaped activations -- the equivalent of
        # _calibrate_multimodal for VLMs.
        model, tokenizer, processor = load_qwen3_asr_joint_for_calibration(
            model_dir, torch_dtype, device)
    else:
        if _is_nemotron_h_model(model_dir):
            from .nemotron_h_patch import apply as _apply_nemotron_h_patch
            _apply_nemotron_h_patch()
        # transformers builds Qwen4-Exp decoder layers as MoE only.
        if _is_dense_qwen4_exp_model(model_dir):
            from .qwen4_exp_dense_patch import \
                apply as _apply_qwen4_exp_dense_patch
            _apply_qwen4_exp_dense_patch()

        # Try ImageTextToText, then CausalLM, then the generic AutoModel.
        # ImageTextToText goes first because Qwen3.5 / Qwen3-VL register both
        # a CausalLM (text-only) and an ImageTextToText (multimodal)
        # architecture for the same checkpoint; AutoModelForCausalLM happily
        # resolves to the text-only entry and silently drops the visual tower
        # from the loaded model, breaking visual quantization downstream.
        # Some VLMs (e.g. InternVL3) are custom architectures registered only
        # under ``AutoModel``; the more specific factories raise
        # ``ValueError: Unrecognized configuration class``.  We only fall back
        # for *recognition* failures — not for ImportError or other runtime
        # errors, which would otherwise be silently masked by a misleading
        # "Unrecognized configuration class" exception.
        # Most-specific factory first: TextToWaveform > ImageTextToText >
        # CausalLM > AutoModel (fallback for custom architectures).
        factories = [
            f
            for f in (AutoModelForTextToWaveform, AutoModelForImageTextToText,
                      AutoModelForCausalLM, AutoModel) if f is not None
        ]
        last_err: Optional[Exception] = None
        for factory in factories:
            try:
                model = factory.from_pretrained(
                    model_dir,
                    torch_dtype=torch_dtype,
                    trust_remote_code=True,
                    low_cpu_mem_usage=True,
                    **_aliased_config_kwargs(model_dir),
                ).to(device)
                gc.collect(
                )  # release safetensor mmap handles after GPU transfer
                break
            except (ValueError, KeyError) as e:
                last_err = e
        else:
            raise RuntimeError(
                f"Could not load {model_dir} via any AutoModel factory"
            ) from last_err

    model.to(torch_dtype)

    # modelopt export_hf_checkpoint crashes when architectures is None
    # (e.g. Qwen3.5 resolves to text_config with architectures=None).
    if getattr(model.config, "architectures", None) is None:
        model.config.architectures = [type(model).__name__]

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer, processor


def _collect_mtp_weight_map(
        weight_map: dict[str, str]) -> dict[str, list[str]]:
    """Group MTP tensor names by safetensors shard from an HF weight map."""
    mtp_weight_map: dict[str, list[str]] = {}
    for key, filename in weight_map.items():
        if "mtp" in key or "mtp" in filename:
            mtp_weight_map.setdefault(filename, []).append(key)
    return {
        filename: sorted(keys)
        for filename, keys in sorted(mtp_weight_map.items())
    }


def _extract_mtp_layer_prefixes(keys: Iterable[str]) -> list[str]:
    """Return MTP prefixes for the unquantized export fallback."""
    prefixes: set[str] = set()
    for key in keys:
        parts = key.split(".")
        if parts:
            prefixes.add(parts[0])
        for idx, part in enumerate(parts[:-1]):
            if part == "layers" and parts[idx + 1].isdigit():
                prefixes.add(".".join(parts[:idx + 2]))
                break
    return sorted(prefixes)


def _untie_lm_head(model) -> None:
    """Give a quantized lm_head its own weight tensor.

    With tied embeddings, AWQ smoothing rewrites the tensor shared with
    embed_tokens in place, so the exported embedding table would no longer
    match the original checkpoint.
    """
    get_output = getattr(model, "get_output_embeddings", None)
    get_input = getattr(model, "get_input_embeddings", None)
    if get_output is None or get_input is None:
        return
    output_embeddings = get_output()
    input_embeddings = get_input()
    if (output_embeddings is None or input_embeddings is None
            or output_embeddings.weight is not input_embeddings.weight):
        return
    output_embeddings.weight = torch.nn.Parameter(
        output_embeddings.weight.detach().clone())
    for cfg in (model.config, getattr(model.config, "text_config", None)):
        if cfg is not None and hasattr(cfg, "tie_word_embeddings"):
            cfg.tie_word_embeddings = False


def _load_mtp_weights_for_unified_export(
        model: torch.nn.Module,
        model_dir: str) -> "tuple[list[str], dict[str, torch.Tensor]]":
    """Load unquantized Qwen3.5 MTP tensors for unified export fallback.

    This mirrors ModelOpt's ``load_mtp_weights`` + ``export_hf_checkpoint``
    usage while keeping the checkpoint parsing deterministic and explicit:
    tensors already present on the loaded HF model are copied into the model
    state, and tensors absent from ``model.state_dict()`` are returned for
    ``export_hf_checkpoint(extra_state_dict=...)``.
    """
    ckpt_dir = Path(model_dir)
    index_path = ckpt_dir / "model.safetensors.index.json"
    if not index_path.exists():
        return [], {}

    with index_path.open(encoding="utf-8") as f:
        weight_map = json.load(f).get("weight_map", {})

    mtp_weight_map = _collect_mtp_weight_map(weight_map)
    if not mtp_weight_map:
        return [], {}

    mtp_keys = [key for keys in mtp_weight_map.values() for key in keys]
    mtp_layer_prefixes = _extract_mtp_layer_prefixes(mtp_keys)
    model_state_keys = set(model.state_dict())
    extra_state_dict: dict[str, torch.Tensor] = {}
    loaded_count = 0

    for filename, keys in mtp_weight_map.items():
        path = ckpt_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"MTP shard referenced by index not found: "
                f"{path}")
        print(f"Loading {len(keys)} MTP tensor(s) from {filename}...")
        key_set = set(keys)
        tensors = load_file(str(path), device="cpu")
        tensors = {
            key: tensor
            for key, tensor in tensors.items() if key in key_set
        }
        in_state_dict = {
            key: tensor
            for key, tensor in tensors.items() if key in model_state_keys
        }
        if in_state_dict:
            model.load_state_dict(in_state_dict, strict=False)
            loaded_count += len(in_state_dict)
        extra_state_dict.update({
            key: tensor
            for key, tensor in tensors.items() if key not in model_state_keys
        })

    if loaded_count or extra_state_dict:
        print("Loaded MTP tensors for unified export: "
              f"{loaded_count} in model state, "
              f"{len(extra_state_dict)} via extra_state_dict.")
    if mtp_layer_prefixes:
        print(f"Detected unquantized MTP prefixes for quantization ignore: "
              f"{mtp_layer_prefixes}")

    return mtp_layer_prefixes, extra_state_dict


def _mtp_num_hidden_layers(model: torch.nn.Module) -> int:
    """Return the number of dense MTP draft layers declared by a HF config."""
    text_config = getattr(model.config, "text_config", model.config)
    declared = int(getattr(text_config, "mtp_num_hidden_layers", 0) or 0)
    if declared:
        return declared
    # Dense Qwen3 heads only declare the DeepSeek-style module count. Hybrid
    # families (Nemotron-H) also use that key but quantize their MTP stack
    # elsewhere, so the fallback is restricted to the MTP model-type set.
    if getattr(text_config, "model_type", "") in _MTP_CONFIG_MODEL_TYPES:
        return int(getattr(text_config, "num_nextn_predict_layers", 0) or 0)
    return 0


def _has_mtp_weights(model_dir: str) -> Optional[bool]:
    """Whether *model_dir* ships ``mtp.*`` draft tensors, or None if unknowable.

    ``mtp_num_hidden_layers`` describes the architecture, not the file: an Omni
    checkpoint can declare the head and ship none of its weights. Quantizing on
    the config alone would then calibrate a randomly initialised draft.

    None means the tensor names could not be read at all — no safetensors in the
    directory. That is not the same as "no MTP": the weights may arrive by some
    other route (a caller that patches loading, a non-safetensors format), so
    callers must not treat it as absence.
    """
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index, encoding="utf-8") as f:
            keys = json.load(f).get("weight_map", {})
        return any(".mtp." in k or k.startswith("mtp.") for k in keys)

    single = os.path.join(model_dir, "model.safetensors")
    if os.path.isfile(single):
        from safetensors import safe_open
        with safe_open(single, framework="pt") as f:
            return any(".mtp." in k or k.startswith("mtp.") for k in f.keys())
    return None


def _resolve_mtp_dir(mtp_draft_dir: Optional[str],
                     model_dir: str) -> Optional[str]:
    """Return the directory holding the MTP weights, or None to skip.

    An explicit ``--mtp_draft_dir`` is the caller asserting the weights are
    there, so a missing head is a user error and raises. Falling back to
    *model_dir* only means the config declared a head, which checkpoints do
    without shipping one, so that case skips with a diagnostic instead.
    """
    mtp_dir = mtp_draft_dir or model_dir
    present = _has_mtp_weights(mtp_dir)
    if mtp_draft_dir is not None:
        # The caller named this directory, so anything short of a confirmed
        # ``mtp.*`` set — including an unreadable or mistyped path — is theirs
        # to fix.
        if present:
            return mtp_dir
        raise ValueError(
            f"--mtp_draft_dir: {mtp_dir} ships no readable 'mtp.*' weights")
    if present is False:
        print(f"Skipping MTP quantization: {mtp_dir} declares an MTP head "
              "but ships no 'mtp.*' weights.")
        return None
    return mtp_dir


def _calibrate(model, dataloader):
    """Forward-loop calibration pass."""
    for data in tqdm(dataloader, desc="Calibrating"):
        data = data.to(model.device)
        if getattr(getattr(model, "config", None), "model_type",
                   "") in ("phi4mm", "phi4_multimodal"):
            model(input_ids=data, input_mode=0, use_cache=False)
        else:
            model(data)


def _image_to_chw_tensor(image) -> torch.Tensor:
    """Load a calibration image (PIL, path or URL) as a uint8 CHW tensor."""
    import numpy as np
    from transformers import image_utils

    return torch.from_numpy(np.asarray(image_utils.load_image(image))).permute(
        2, 0, 1)


def _alpamayo_calib_batches(model, image_dataset: ImageDataset,
                            num_samples: int):
    """Build image + trajectory-history prompts for Alpamayo's VLM backbone.

    The runtime feeds the backbone camera frames and discretized ego-history
    tokens. Text-only calibration records activation ranges that are too
    narrow for those positions, so NVFP4 activation quantization clips them.
    Each prompt carries one dataset image and a stationary ego history; the
    runtime's 16-frame prompts and moving histories are not reproduced.
    """
    from alpamayo_r1 import helper

    processor = helper.get_processor(model.tokenizer)
    stationary_history = {
        "ego_history_xyz":
        torch.zeros(1, 1, 16, 3, device=model.device),
        "ego_history_rot":
        torch.eye(3, device=model.device).expand(1, 1, 16, 3, 3).clone(),
    }
    batches: list[dict[str, Any]] = []
    for image, _ in islice(image_dataset(), num_samples):
        inputs = processor.apply_chat_template(
            helper.create_message(_image_to_chw_tensor(image)[None]),
            tokenize=True,
            add_generation_prompt=False,
            continue_final_message=True,
            return_dict=True,
            return_tensors="pt",
        )
        input_ids = model.fuse_traj_tokens(
            inputs.pop("input_ids").to(model.device), stationary_history)
        batches.append({"input_ids": input_ids.cpu(), **inputs})

    if not batches:
        raise RuntimeError(f"No usable Alpamayo calibration samples from "
                           f"{dataset_name(image_dataset)!r}.")
    return batches


def _collect_attention_q_scales_for_export(
        model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Preserve calibrated FP8 Q-BMM scales in the exported checkpoint.

    ModelOpt retains the calibrated Q-BMM amax on the quantizer, but checkpoint
    export does not emit it as ``q_proj.q_scale``. Edge-LLM needs that scale to
    quantize prefill Q to E4M3 without saturation.
    """
    q_scales: dict[str, torch.Tensor] = {}
    for module_name, module in model.named_modules():
        quantizer = getattr(module, "q_bmm_quantizer", None)
        if quantizer is None or not getattr(quantizer, "is_enabled", False):
            continue
        if getattr(module, "q_proj", None) is None:
            continue

        amax = getattr(quantizer, "_amax", None)
        if amax is None:
            raise RuntimeError(
                f"Enabled Q-BMM quantizer {module_name}.q_bmm_quantizer "
                "has no calibrated amax")
        if amax.numel() != 1:
            raise RuntimeError(
                f"Q-BMM quantizer {module_name}.q_bmm_quantizer must use "
                f"a per-tensor scale, got shape {tuple(amax.shape)}")

        maxbound = float(quantizer.maxbound)
        if maxbound <= 0.0:
            raise RuntimeError(
                f"Invalid Q-BMM maxbound for {module_name}: {maxbound}")
        scale = amax.detach().float().reshape(1).cpu() / maxbound
        if not torch.isfinite(scale).all() or scale.item() <= 0.0:
            raise RuntimeError(
                f"Invalid calibrated Q-BMM scale for {module_name}: "
                f"amax={amax.item()}, maxbound={maxbound}")
        prefix = f"{module_name}." if module_name else ""
        q_scales[f"{prefix}q_proj.q_scale"] = scale

    return q_scales


def _normalize_tied_weights_keys(model) -> None:
    """WAR for transformers >= 5.x ``_tied_weights_keys`` format change.

    Newer transformers expects each submodule's ``_tied_weights_keys``
    attribute to be a *dict-like* (so ``modeling_utils._get_tied_weight_keys``
    can call ``.keys()``). Older custom modeling code (e.g. NemotronH's
    ``modeling_nemotron_h.py``) still declares it as a *list*, which
    crashes ``model.save_pretrained`` with::

        AttributeError: 'list' object has no attribute 'keys'

    Convert list-shaped attributes to ``{key: key}`` dicts in place. The
    dict's keys exactly match the original list, preserving behavior for
    downstream tied-weight tracking. No-op for modules that already use
    the dict format or have no ``_tied_weights_keys`` set.
    """
    for module in model.modules():
        attr = getattr(module, "_tied_weights_keys", None)
        if isinstance(attr, list):
            module._tied_weights_keys = {k: k for k in attr}


def _remove_stale_safetensors_index(output_dir: str) -> None:
    """Remove a stale shard index when export produced a single safetensors file."""
    index_path = os.path.join(output_dir, "model.safetensors.index.json")
    single_path = os.path.join(output_dir, "model.safetensors")
    if not (os.path.exists(index_path) and os.path.exists(single_path)):
        return
    try:
        with open(index_path, encoding="utf-8") as f:
            weight_map = json.load(f).get("weight_map", {})
    except (OSError, json.JSONDecodeError):
        return
    if any(not os.path.exists(os.path.join(output_dir, shard))
           for shard in set(weight_map.values())):
        os.remove(index_path)


def _restore_gemma4_attention_geometry(model_dir: str,
                                       output_dir: str) -> None:
    """Keep the source global head width when HF rewrites per-layer config."""
    source_path = os.path.join(model_dir, "config.json")
    output_path = os.path.join(output_dir, "config.json")
    with open(source_path, encoding="utf-8") as source:
        source_config = json.load(source)
    if not str(source_config.get("model_type", "")).startswith("gemma4"):
        return
    with open(output_path, encoding="utf-8") as output:
        exported = json.load(output)
    source_text = source_config.get("text_config", source_config)
    exported_text = exported.get("text_config", exported)
    for field in ("global_head_dim", "num_global_key_value_heads"):
        if field in source_text:
            exported_text[field] = source_text[field]
    if exported.get("tie_word_embeddings") is False:
        exported_text["tie_word_embeddings"] = False
    with open(output_path + ".tmp", "w", encoding="utf-8") as output:
        json.dump(exported, output, indent=2)
    os.replace(output_path + ".tmp", output_path)


def _restore_dense_qwen4_exp_layer_types(model_dir: str,
                                         output_dir: str) -> None:
    """Write the source ``layer_types`` back for a dense Qwen4-Exp checkpoint.

    ``save_pretrained`` renames the source ``full_attention`` layers to the
    running transformers' QSA name (5.17 ``qwen_sparse_attention``, 5.18+
    ``indexed_attention``), so the exported config would otherwise depend on
    the transformers version that quantized it.
    """
    if not _is_dense_qwen4_exp_model(model_dir):
        return
    source_path = os.path.join(model_dir, "config.json")
    output_path = os.path.join(output_dir, "config.json")
    with open(source_path, encoding="utf-8") as source:
        source_config = json.load(source)
    source_text = source_config.get("text_config") or source_config
    if "layer_types" not in source_text:
        return
    with open(output_path, encoding="utf-8") as output:
        exported = json.load(output)
    exported_text = exported.get("text_config") or exported
    exported_text["layer_types"] = source_text["layer_types"]
    with open(output_path + ".tmp", "w", encoding="utf-8") as output:
        json.dump(exported, output, indent=2)
    os.replace(output_path + ".tmp", output_path)


def _drop_undeclared_moe_defaults(model_dir: str, output_dir: str) -> None:
    """Drop MoE sizing keys that ``save_pretrained`` filled from HF class defaults.

    Mirrors the pruning in ``load_checkpoint_config_dicts``; no-op when the
    source config declares an expert count anywhere.
    TODO: remove once dense Qwen4 ships its own HF config class.
    """

    def sections(node):
        if isinstance(node, dict):
            yield node
            for value in node.values():
                yield from sections(value)

    source_path = os.path.join(model_dir, "config.json")
    exported_path = os.path.join(output_dir, "config.json")
    if not (os.path.isfile(source_path) and os.path.isfile(exported_path)):
        return
    with open(source_path, encoding="utf-8") as f:
        source = json.load(f)
    if any(
            section.get(key) for section in sections(source)
            for key in _MOE_COUNT_KEYS):
        return
    with open(exported_path, encoding="utf-8") as f:
        exported = json.load(f)
    for section in list(sections(exported)):
        for key in _MOE_SIZING_KEYS:
            section.pop(key, None)
    with open(exported_path, "w", encoding="utf-8") as f:
        json.dump(exported, f, indent=2)


def _surface_visual_q_scales(model: torch.nn.Module) -> None:
    """Save visual attention Q's calibrated scale as a top-level buffer.

    ModelOpt's ``postprocess_state_dict`` (``modelopt/torch/export/quant_utils.py``)
    renames ``k_bmm_quantizer._amax -> k_proj.k_scale`` (and v_bmm analogue) at
    save time, but has no Q rename — so ``q_bmm_quantizer._amax`` (matched by the
    ``_amax`` skip-key) is silently dropped from the saved state_dict. Register a
    ``q_scale = amax / 448`` buffer directly on the parent attention module so
    it survives ``save_pretrained -> safetensors -> load_state_dict``. The name
    "q_scale" contains none of modelopt's skip-keys, so it passes through
    ``postprocess_state_dict`` unchanged.

    LLM attention modules (whose ``q_bmm_quantizer`` is enabled by
    ``FP8_ATTN`` when ``--kv_cache_quantization fp8``) follow the legacy
    ``qScale=1.0`` convention, so we filter by visual prefix to avoid
    materializing buffers the LLM loader doesn't expect.
    """
    FP8_E4M3_MAX = 448.0
    for name, module in model.named_modules():
        if not any(p in name for p in VISUAL_PREFIXES):
            continue
        q_q = getattr(module, "q_bmm_quantizer", None)
        if q_q is None:
            continue
        amax = getattr(q_q, "_amax", None)
        if amax is None:
            continue
        scale = (amax.detach().float() / FP8_E4M3_MAX).reshape(())
        module.register_buffer("q_scale", scale)


def _fix_generation_config_for_strict_validate(model) -> None:
    """WAR for transformers >= 5.x ``GenerationConfig.validate(strict=True)``.

    ModelOpt's ``export_hf_checkpoint`` -> ``model.save_pretrained`` ->
    ``generation_config.save_pretrained`` runs ``validate(strict=True)``
    which rejects HF model checkpoints whose ``generation_config.json``
    sets sampling-only kwargs (``top_p`` / ``top_k`` / ``temperature``)
    without setting ``do_sample = True``. NVIDIA-Nemotron-3-Nano-* and
    similar checkpoints ship that exact mismatch.

    Force ``do_sample = True`` when any sampling kwarg is present. This
    only changes the saved ``generation_config.json``; the C++ runtime
    (llm_inference / llm_bench) reads its own runtime params and does
    not depend on this file.
    """
    gc = getattr(model, "generation_config", None)
    if gc is None:
        return
    sampling_set = (getattr(gc, "top_p", None) not in (None, 1.0)
                    or getattr(gc, "top_k", None) not in (None, 0, 50)
                    or getattr(gc, "temperature", None) not in (None, 1.0))
    if sampling_set and not getattr(gc, "do_sample", False):
        gc.do_sample = True


def _is_moe_model(model):
    """Return True if the model has MoE (mixture-of-experts) layers."""
    config = model.config
    if hasattr(config, "text_config"):
        config = config.text_config
    if getattr(config, "num_experts", None) or getattr(
            config, "num_local_experts", None):
        return True
    return any("experts" in n for n, _ in model.named_modules())


def _is_hybrid_model(model):
    """Return True if the model has hybrid Mamba+Attention layers.

    Checks multiple signals: ``layers_block_type`` in config (NemotronH),
    ``mamba_ssm_dtype`` in config (Qwen3.5), or ``linear_attn`` submodules.
    """
    config = model.config
    if hasattr(config, "text_config"):
        config = config.text_config
    if getattr(config, "layers_block_type", None) is not None:
        return True
    if getattr(config, "mamba_ssm_dtype", None) is not None:
        return True
    if any("linear_attn" in n for n, _ in model.named_modules()):
        return True
    return False


def _share_gdn_qkvzba_scales(model) -> int:
    """Unify per-tensor scales across the 4 GDN input projections.

    Groups ``in_proj_qkv``/``z``/``b``/``a`` of every GDN mixer and runs
    ModelOpt's :func:`preprocess_linear_fusion` on the group — the same
    scale-unification ModelOpt export applies to fused layers (input and
    weight amax each unified to the group max).  Identical per-tensor
    scales are the precondition for the exporter to concatenate the four
    projections into a single NVFP4 GEMM.  ModelOpt's own shared-input
    detection cannot be used here: its dummy forward misgroups projections
    on hybrid Mamba/GDN models (see ``_skip_resmooth_for_hybrid``), so the
    groups are formed explicitly by module structure.  Returns the number
    of mixers updated.
    """
    from modelopt.torch.export.quant_utils import preprocess_linear_fusion

    shared = 0
    for _, module in model.named_modules():
        projs = [
            getattr(module, n, None)
            for n in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
        ]
        if any(p is None for p in projs):
            continue
        if not all(
                getattr(getattr(p, "weight_quantizer", None), "is_enabled",
                        False) for p in projs):
            continue
        preprocess_linear_fusion(projs)
        shared += 1
    return shared


@contextmanager
def _skip_resmooth_for_hybrid(model,
                              quantization: str = "",
                              already_resmoothed: bool = False):
    """WAR for ModelOpt resmoothing bugs on selected custom models.

    ``export_hf_checkpoint`` calls ``requantize_resmooth_fused_llm_layers``
    which averages AWQ pre_quant_scales across all linear modules that share
    the same input and re-quantizes their weights.  For hybrid models the
    dummy forward used to detect shared inputs does not propagate through
    Mamba layers correctly, and the Mamba projections (qkv, z, a, b) get
    incorrectly fused, corrupting the int4 weights.  For Phi-4 multimodal,
    the dummy forward is incompatible with the required ``input_mode``.

    For dense INT4-AWQ models resmoothing is lossy: replacing each linear's
    calibrated pre_quant_scale with the q/k/v (and gate/up) average and
    re-quantizing the int4 weights against it deviates from the calibrated
    model enough to collapse small-model accuracy (Qwen3-0.6B answers
    English prompts in Chinese; ROUGE-1 0.09 vs 0.42 without resmoothing).
    The exported checkpoint keeps each linear's own pre_quant_scale, which
    the Edge-LLM export/runtime path fully supports.  MoE INT4-AWQ models
    are exempt: expert weight stacking at export requires the shared scales
    that resmoothing produces.

    NVFP4 is exempt: resmoothing works correctly for NVFP4 and is required
    to equalise per-tensor scales across GDN input projections that share
    the same input activation, enabling fusion into a single GEMM.

    This context manager patches the resmoothing function to a no-op when the
    model needs it.  Standard transformer models are unaffected.

    TODO: Remove once ModelOpt fixes these model paths upstream.
    """
    model_type = getattr(getattr(model, "config", None), "model_type", "")
    quantization = quantization.lower()
    # NVFP4 on hybrid models: resmoothing is safe and required for GDN
    # input projection fusion — do NOT skip.
    is_nvfp4 = quantization in ("nvfp4", "fp4")
    is_int4_awq = quantization == "int4_awq"
    # Multimodal wrappers have no top-level ``forward``; resmooth's dummy
    # ``model(fake_input)`` crashes on them. Resmooth is a no-op without
    # AWQ pre_quant_scales, so skipping is safe here.
    should_skip = (already_resmoothed
                   or (_is_hybrid_model(model) and not is_nvfp4) or model_type
                   in ("phi4mm", "phi4_multimodal", "qwen3_omni",
                       "qwen3_omni_moe", "qwen3_omni_next", "qwen3_tts")
                   or (is_int4_awq and not _is_moe_model(model)))
    if not should_skip:
        yield
        return

    import modelopt.torch.export.unified_export_hf as _ueh
    _orig = _ueh.requantize_resmooth_fused_llm_layers

    def _noop(m):
        print("[WAR] Skipping requantize_resmooth_fused_llm_layers "
              "for this model (ModelOpt bug workaround)")

    _ueh.requantize_resmooth_fused_llm_layers = _noop
    try:
        yield
    finally:
        _ueh.requantize_resmooth_fused_llm_layers = _orig


@contextmanager
def _skip_fused_expert_amax_sync():
    """ModelOpt 0.45 registers a block type as sparse MoE once it sees per-expert
    Linears (the MTP draft's ``_ExpertBank``); the base's blocks of that type keep
    fused experts, which ``sync_moe_expert_amax`` cannot iterate."""
    import modelopt.torch.quantization.plugins.huggingface as _hf
    _orig = _hf.sync_moe_expert_amax

    def _sync(experts, sync_weight_amax=False):
        if hasattr(experts, "__iter__"):
            _orig(experts, sync_weight_amax=sync_weight_amax)

    _hf.sync_moe_expert_amax = _sync
    try:
        yield
    finally:
        _hf.sync_moe_expert_amax = _orig


def _is_image_blind_calibration(model,
                                quant_cfg: dict,
                                model_dir: str = "",
                                quantization: Optional[str] = None) -> bool:
    """Return True if a text-only calibration would miss image activations.

    Needs a visual tower, and either:

    * an algorithm that *reshapes* weights against the calibration data:
      ``awq_lite`` searches per-channel pre_quant_scales, so text-only data
      optimizes the image-token ranges away and the model degenerates on
      image input; or
    * FP8/NVFP4 on Gemma4 Unified (see
      ``_needs_gemma4_unified_image_calibration``).

    Otherwise ``max`` only records ranges and text calibration is enough.
    """
    has_visual_tower = any(
        any(p in name for p in VISUAL_PREFIXES)
        for name, _ in model.named_modules())
    if not has_visual_tower:
        return False
    if quant_cfg.get("algorithm") not in (None, "max"):
        return True
    return _needs_gemma4_unified_image_calibration(model_dir, quantization)


def _needs_gemma4_unified_image_calibration(
        model_dir: str, quantization: Optional[str]) -> bool:
    """Return True if FP8/NVFP4 quantizes a Gemma4 Unified backbone.

    Its language-model activations for image tokens exceed the ranges seen on
    text or audio (up to ~9x in the layer 4-10 MLPs). Calibrated without
    images, the FP8/NVFP4 input quantizers clip them and the model merges
    adjacent images. Runs that leave the weights unquantized
    (``quantization=None``: KV-cache- or embedding-only) and MXFP8 keep their
    text calibration.
    """
    if quantization not in ("fp8", "nvfp4") or not model_dir:
        return False
    return _is_gemma4_unified_model(model_dir)


def _is_qat_rtn_checkpoint(model_dir: str) -> bool:
    """Return True for a QAT-Q4_0 "unquantized" checkpoint that must be
    INT4-quantized with symmetric RTN (identity ``pre_quant_scale``), never AWQ.

    These checkpoints (e.g. ``gemma-4-E2B-it-qat-q4_0-unquantized``) ship as
    half-precision weights extracted from a Quantization-Aware-Training pipeline
    targeting the Q4_0 scheme (symmetric per-block round-to-nearest). The weights
    are pre-conditioned so symmetric RTN is near-lossless; AWQ's calibrated
    per-channel ``pre_quant_scale`` smoothing moves them off that manifold and
    inflates INT4 error. A genuinely pre-quantized checkpoint carries
    ``hf_quant_config.json`` and is excluded here.

    Detection is provenance-based: a ``qat`` + ``q4_0`` marker in the resolved
    path or the model-card README, with no ``hf_quant_config.json`` present.
    """
    if os.path.isfile(os.path.join(model_dir, "hf_quant_config.json")):
        return False
    hay = os.path.basename(os.path.normpath(model_dir)).lower()
    if "qat" in hay and "q4_0" in hay:
        return True
    readme = os.path.join(model_dir, "README.md")
    if os.path.isfile(readme):
        try:
            with open(readme, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read().lower()
        except OSError:
            return False
        if "quantization-aware training" in text and "q4_0" in text:
            return True
    return False


def _weight_block_size(quant_cfg: dict) -> Optional[int]:
    """Last-axis block size of the ``*weight_quantizer`` rule, or None."""
    rules = quant_cfg["quant_cfg"]
    if isinstance(rules, dict):
        cfgs = [rules.get("*weight_quantizer") or {}]
    else:
        cfgs = [
            rule.get("cfg") or {} for rule in rules
            if rule.get("quantizer_name") == "*weight_quantizer"
        ]
    # ModelOpt applies rules last-match-wins.
    for cfg in reversed(cfgs):
        block_sizes = cfg.get("block_sizes") or {}
        if -1 in block_sizes:
            return int(block_sizes[-1])
    return None


def _int4_awq_excludes(model: torch.nn.Module,
                       quant_cfg: dict) -> list[dict[str, Any]]:
    """Keep FP16 every Linear the INT4 path cannot carry.

    The cuteDSL GEMM repack needs N % 64 == 0 and K % 64 == 0 (e.g. GDN
    in_proj_a / in_proj_b). ModelOpt calibrates a K that is not a multiple of
    the weight block size against padded blocks but packs the export with
    ``K // num_blocks`` columns per block, which mis-groups or indexes past the
    scales (Qwen4-Exp hyper-connection ``input_mix_weight_up``, K=320).
    """
    block_size = _weight_block_size(quant_cfg)
    excludes = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        n, k = module.out_features, module.in_features
        if n % 64 == 0 and k % 64 == 0 and (block_size is None
                                            or k % block_size == 0):
            continue
        excludes.append({
            "quantizer_name": f"*{name}.weight_quantizer",
            "enable": False,
        })
        print(f"[int4] skipping {name}: weight [{n}, {k}] is not 64-aligned "
              f"or K is not a multiple of block {block_size} (kept fp16)")
    return excludes


def _is_gemma4_unified_model(model_dir: str) -> bool:
    from ..chat_template import _get_model_type
    return _get_model_type(model_dir) in ("gemma4_unified", )


def _gemma4_audio_calib_batches(
        processor,
        audio_dataset,
        num_samples: int,
        prompt: str = "Please transcribe the following audio."):
    """``BatchFeature`` dicts with raw-PCM ``input_features`` for Gemma4 Unified.

    Streams (audio bytes, transcript) pairs through the model's own processor
    with the ASR instruction so the language-model quantizers see the audio
    token activations they will meet at runtime (text-only calibration leaves
    the first layers' audio ranges 4-7x under-estimated).
    """
    import io

    import soundfile as sf
    batches: list[dict[str, Any]] = []
    for audio_bytes, _transcript in audio_dataset():
        wav, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != 16000:
            import librosa
            wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
        messages = [{
            "role":
            "user",
            "content": [{
                "type": "audio",
                "audio": wav
            }, {
                "type": "text",
                "text": prompt
            }],
        }]
        inputs = processor.apply_chat_template(messages,
                                               add_generation_prompt=True,
                                               tokenize=True,
                                               return_dict=True,
                                               return_tensors="pt")
        batches.append({
            k: v
            for k, v in inputs.items() if isinstance(v, torch.Tensor)
        })
        if len(batches) >= num_samples:
            break
    if not batches:
        raise ValueError(
            "No usable audio samples for Gemma4 Unified calibration.")
    return batches


def _calibrate_multimodal(model, batches):
    """Forward-loop calibration pass for multimodal ``BatchFeature`` dicts."""
    device = model.device
    valid_batches = 0
    skipped_nan_batches = 0
    for batch in tqdm(batches, desc="Calibrating (multimodal)"):
        kwargs = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                v = v.to(device)
                # Float inputs (pixel_values) inherit the model's dtype;
                # int inputs (input_ids, attention_mask) stay untouched.
                if v.dtype.is_floating_point:
                    v = v.to(next(model.parameters()).dtype)
            kwargs[k] = v
        kwargs.setdefault("use_cache", False)
        with torch.no_grad():
            try:
                model(**kwargs)
                valid_batches += 1
            except AssertionError as exc:
                # Some multimodal samples can produce non-finite activations
                # during calibrator collection. ModelOpt 0.44 reports this
                # through an internal assert on the calibrator amax value; skip
                # those samples so calibration can complete with valid batches.
                if "detected nan values in amax" in str(exc):
                    skipped_nan_batches += 1
                    continue
                raise
    if valid_batches == 0:
        raise RuntimeError(
            "All multimodal calibration batches were skipped due to NaN amax.")
    if skipped_nan_batches > 0:
        print(
            f"[WAR] Skipped {skipped_nan_batches} multimodal calibration batch(es) with NaN amax."
        )


def _calibrate_asr_multimodal(model, batch_iter):
    """Forward-loop calibration pass for joint ASR (audio + text) batches.

    Drives the joint Qwen3-ASR calibration model -- :func:`Qwen3ASR
    audio_tower` + vanilla ``Qwen3ForCausalLM`` text decoder + audio splice
    -- with real (audio, transcript) pairs so quantizers on both the audio
    and text paths see realistic activations. Mirror of
    :func:`_calibrate_multimodal` but consumes a generator (the LibriSpeech
    streaming dataloader is finite-but-streamed, not pre-materialised).
    """
    device = model.device
    model_dtype = next(model.parameters()).dtype
    for batch in tqdm(batch_iter, desc="Calibrating (ASR multimodal)"):
        kwargs = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                v = v.to(device)
                if v.dtype.is_floating_point:
                    v = v.to(model_dtype)
            kwargs[k] = v
        with torch.no_grad():
            model(**kwargs)


_REGISTERED_SCALED_EMBEDDINGS = set()


def _register_scaled_embedding(embedding):
    cls = type(embedding)
    if (cls.__name__ == "Gemma4TextScaledWordEmbedding"
            and cls not in _REGISTERED_SCALED_EMBEDDINGS):
        from modelopt.torch.quantization.nn.modules.quant_embedding import \
            QuantEmbedding
        mtq.register(original_cls=cls, quantized_cls=QuantEmbedding)
        _REGISTERED_SCALED_EMBEDDINGS.add(cls)


def _ngram_table_names(model):
    """Qwen4-Exp hashed n-gram tables, one ``nn.Embedding`` per PLE layer."""
    return [
        f"{name}.ngram_embedding"
        for name, module in model.named_modules() if isinstance(
            getattr(module, "ngram_embedding", None), torch.nn.Embedding)
    ]


def _gemma4_fp16_ple_projection_name(model: torch.nn.Module,
                                     opt_in: bool) -> Optional[str]:
    text_config = model.config.get_text_config()
    geometry = (text_config.hidden_size, text_config.num_hidden_layers)
    if not opt_in and geometry != _GEMMA4_E2B_TEXT_GEOMETRY:
        return None
    if not getattr(text_config, "hidden_size_per_layer_input", 0):
        if opt_in:
            raise ValueError(
                "--quantize-gemma4-ple-projection requires a model with a "
                "shared PLE projection")
        return None
    names = [
        name for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
        and name.rsplit(".", 1)[-1] == "per_layer_model_projection"
    ]
    if len(names) != 1:
        raise ValueError(
            "Gemma4 PLE is enabled but the shared projection could not be "
            "uniquely resolved")
    return None if opt_in else names[0]


def _validate_gemma4_ple_projection_fp16(model: torch.nn.Module,
                                         name: str) -> None:
    projection = model.get_submodule(name)
    for kind in ("weight", "input"):
        quantizer = getattr(projection, f"{kind}_quantizer", None)
        if quantizer is None or quantizer.is_enabled:
            raise RuntimeError(
                f"Expected the {name}.{kind}_quantizer to be disabled")


def _embedding_quant_cfg(model, token_method, ple_method):
    """Select the requested tables in one late ModelOpt embedding override."""
    selected = {}
    token_name = None
    ple_names = []

    def name_of(embedding, role):
        names = [
            name for name, module in model.named_modules()
            if module is embedding
        ]
        if len(names) != 1 or not isinstance(embedding, torch.nn.Embedding):
            raise ValueError(
                f"Could not uniquely resolve the {role} embedding")
        _register_scaled_embedding(embedding)
        return names[0]

    if token_method is not None:
        if token_method not in ("fp8", "nvfp4"):
            raise ValueError(
                f"Unsupported token embedding quantization: {token_method}")
        embedding = model.get_input_embeddings()
        token_name = name_of(embedding, "token")
        if token_method == "nvfp4" and embedding.embedding_dim % 16 != 0:
            raise ValueError(
                "ModelOpt NVFP4 token embedding requires a 16-aligned hidden dimension"
            )
        output_embedding = model.get_output_embeddings()
        if (output_embedding is not None
                and output_embedding.weight is embedding.weight):
            output_embedding.weight = torch.nn.Parameter(
                embedding.weight.detach().clone())
            model.config.tie_word_embeddings = False
            text_config = getattr(model.config, "text_config", None)
            if text_config is not None:
                text_config.tie_word_embeddings = False
        selected[token_name] = ({
            "num_bits": (4, 3),
        } if token_method == "fp8" else {
            "num_bits": (2, 1),
            "block_sizes": {
                -1: 16,
                "type": "dynamic",
                "scale_bits": (4, 3),
            },
        })

    if ple_method is not None:
        if ple_method != "fp8":
            raise ValueError("PLE tables support only per-tensor FP8")
        getter = getattr(model, "get_per_layer_input_embeddings", None)
        if getter is not None:
            ple_names = [name_of(getter(), "Gemma4 PLE")]
        else:
            ple_names = _ngram_table_names(model)
        if not ple_names:
            raise ValueError("The model has no per-layer input embedding")
        if any(name in selected for name in ple_names):
            raise ValueError("Token and PLE embeddings must be distinct")
        for name in ple_names:
            selected[name] = {"num_bits": (4, 3)}

    entries = [{
        "quantizer_name": f"{name}.weight_quantizer",
        "enable": False,
    } for name, module in model.named_modules()
               if name and isinstance(module, torch.nn.Embedding)
               and name not in selected]
    entries.extend({
        "quantizer_name": f"{name}.weight_quantizer",
        "cfg": cfg,
        "enable": True,
    } for name, cfg in selected.items())
    return token_name, ple_names, entries


def _export_ngram_table(table, num_shards):
    """Save an n-gram table in the released Qwen4-Exp layout: FP8
    ``shard_<i>.weight`` rows under one scalar ``weight_scale``."""
    from tensorrt_edgellm.checkpoint.embedding_quantization import \
        quantize_embedding_to_fp8

    packed, scale = quantize_embedding_to_fp8(table.weight.detach())
    shards = [shard.clone() for shard in packed.chunk(num_shards)]
    del packed

    def split(module, state_dict, prefix, local_metadata):
        state_dict.pop(prefix + "weight")
        for index, shard in enumerate(shards):
            state_dict[f"{prefix}shard_{index}.weight"] = shard
        state_dict[prefix + "weight_scale"] = scale.reshape(1)

    table.register_state_dict_post_hook(split)


def _validate_token_embedding_selection(model, expected_names):
    enabled = [
        name for name, module in model.named_modules()
        if (isinstance(module, torch.nn.Embedding)
            and module.weight_quantizer.is_enabled)
    ]
    if set(enabled) != set(expected_names):
        raise RuntimeError(
            f"Expected embeddings {expected_names}, got {enabled}")


def quantize_and_export(
    model_dir: str,
    output_dir: str,
    quantization: Optional[str] = None,
    lm_head_quantization: Optional[str] = None,
    token_embedding_quantization: Optional[str] = None,
    ple_embedding_quantization: Optional[str] = None,
    visual_quantization: Optional[str] = None,
    cp_quantization: Optional[str] = None,
    visual_mha_quantization: Optional[str] = None,
    kv_cache_quantization: Optional[str] = None,
    audio_quantization: Optional[str] = None,
    dtype: str = "fp16",
    device: str = "cuda",
    *,
    mtp_draft_dir: Optional[str] = None,
    text_dataset: Union[str, TextDataset, None] = None,
    image_dataset: Union[str, ImageDataset, None] = None,
    audio_dataset: Union[str, AudioDataset, None] = None,
    num_samples: int = 512,
    fuse_gdn_qkvzba_scales: bool = False,
    quantize_gemma4_down_proj: bool = False,
    quantize_gemma4_ple_projection: bool = False,
    keep_last_layer_fp16: bool = False,
) -> str:
    """Load a HuggingFace model, quantize it, and export a unified checkpoint.

    ``visual_quantization`` turns on quantization of the visual tower
    (``visual.*`` / ``vision_tower.*`` / ``multi_modal_projector.*``); when
    ``None`` (default) the visual tower stays in fp16.  Quantizing the visual
    tower with text-only calibration produces uninitialised activation scales
    on the visual path — a multimodal calibration loader is required for
    accurate visual stats (see ``A3``).

    Image calibration is selected automatically for a quantized backbone under
    an unquantized visual tower -- see ``_is_image_blind_calibration``.

    ``token_embedding_quantization`` independently quantizes the canonical
    runtime input table to ModelOpt-native block FP8 or NVFP4. Other embedding
    tables remain disabled by an exact late override.

    ``ple_embedding_quantization`` selects the per-layer table: Gemma4's packed
    PLE, or Qwen4-Exp's n-gram table saved as FP8 shards with one scalar scale.
    ``quantize_gemma4_ple_projection`` includes the shared Gemma4 E2B PLE
    linear in the backbone recipe. On E2B, it stays in FP16 by default.

    ``text_dataset`` / ``image_dataset`` / ``audio_dataset`` each accept a
    registered dataset name (str), a dataset generator function, or ``None``
    for that modality's default. Only the dataset for the modality a run
    actually calibrates is resolved, so an unknown name for an unused modality
    never fails the run; an unknown name for the modality in use fails out
    with a pointer to the customization guide.
    """
    from ..chat_template import _get_model_type
    from .models.eagle3_draft import _resolve_model_dir

    # ``model_dir`` may be a HuggingFace hub id; resolve it once so the
    # path-based consumers below (weight globs, processor-file copies, the
    # unified-export index probe) see a real directory.
    model_dir = _resolve_model_dir(model_dir)
    alpamayo_config = _alpamayo_config(model_dir)
    model_type = _get_model_type(model_dir)
    if quantize_gemma4_ple_projection and (not model_type.startswith("gemma4")
                                           or quantization is None):
        raise ValueError(
            "--quantize-gemma4-ple-projection requires a Gemma4 model and "
            "--quantization")
    if model_type == "internvl_chat":
        from .models import internvl_chat
        internvl_chat.validate_quantization(
            quantization, lm_head_quantization, token_embedding_quantization,
            ple_embedding_quantization, visual_quantization, cp_quantization,
            visual_mha_quantization, kv_cache_quantization, audio_quantization)

    if (token_embedding_quantization is not None and
        (model_type in ("qwen3_omni", "qwen3_omni_moe")
         or is_omni_model_dir(model_dir) or _is_qwen3_tts_model(model_dir)
         or is_qwen3_asr_model(model_dir))):
        raise ValueError(
            "--token_embedding_quantization is not supported for Omni/TTS/ASR "
            "checkpoint wrappers")

    # Qwen3-Omni needs a joint Thinker+Talker multimodal calibration chain
    # the generic single-model path below can't express; delegate the full
    # quant+export pipeline to the dedicated driver (auto-branches MoE vs
    # non-MoE from ``config.json``). ``qwen3_omni_next`` is deliberately
    # excluded: the shared chat-template tuple lumps all three variants,
    # which would send Next into this driver whose HF classes cannot load
    # a Next checkpoint — Next dispatches to its orchestrator below.
    if model_type in ("qwen3_omni", "qwen3_omni_moe"):
        from .qwen3_omni import quantize_qwen3_omni

        # Split num_samples across audio/image/text roughly evenly.
        third = max(1, num_samples // 3)
        quantize_qwen3_omni(
            model_dir=model_dir,
            output_dir=output_dir,
            quantization=quantization,
            lm_head_quantization=lm_head_quantization,
            kv_cache_quantization=kv_cache_quantization,
            visual_quantization=visual_quantization,
            audio_quantization=audio_quantization,
            cp_quantization=cp_quantization,
            dtype=dtype,
            device=device,
            text_dataset=text_dataset,
            num_samples=num_samples,
            talker_num_audio=third,
            talker_num_image=third,
            talker_num_text=num_samples - 2 * third,
        )
        return output_dir

    # Qwen3-Omni Next: dedicated orchestrator (transformers patch +
    # thinker/talker multimodal calib + amax backfill). Shares the ``llm``
    # flag surface; unsupported sub-encoder flags fail loudly there. EXCEPT
    # CP-only quantization (``--cp_quantization`` without ``--quantization``),
    # which the orchestrator doesn't support and the generic flow below does.
    omni_dir = is_omni_model_dir(model_dir)
    cp_only = cp_quantization is not None and quantization is None
    if omni_dir and not cp_only:
        if cp_quantization is not None:
            raise ValueError(
                "Joint --quantization + --cp_quantization on a "
                "Qwen3-Omni Next root is not supported. Run "
                "`--cp_quantization fp8` alone (CP-only checkpoint), and "
                "quantize the backbone in a separate pass.")
        kwargs = {}
        if text_dataset is not None:
            kwargs["text_dataset"] = text_dataset
        return quantize_and_export_omni(
            model_dir=model_dir,
            output_dir=output_dir,
            mtp_draft_dir=mtp_draft_dir,
            quantization=quantization,
            lm_head_quantization=lm_head_quantization,
            kv_cache_quantization=kv_cache_quantization,
            visual_quantization=visual_quantization,
            audio_quantization=audio_quantization,
            cp_quantization=cp_quantization,
            dtype=dtype,
            device=device,
            num_samples=num_samples,
            **kwargs,
        )

    t0 = time.time()
    if omni_dir:
        # CP-only on an Omni root: the ForConditionalGeneration classes need
        # the dedicated loader (transformers workarounds + delegating
        # forward for ModelOpt's dummy walk); it loads bf16-declared
        # checkpoints as bf16 regardless of the requested dtype.
        model, tokenizer, processor = _load_omni_model(model_dir, dtype,
                                                       device)
    else:
        model, tokenizer, processor = _load_model(model_dir, dtype, device)

    base_already_quantized = is_quantized(model)
    if quantize_gemma4_ple_projection and base_already_quantized:
        raise ValueError(
            "--quantize-gemma4-ple-projection requires an unquantized "
            "source checkpoint")
    fp16_ple_projection = None
    if (not base_already_quantized and quantization is not None
            and model_type.startswith("gemma4")):
        fp16_ple_projection = _gemma4_fp16_ple_projection_name(
            model, quantize_gemma4_ple_projection)
    if (token_embedding_quantization is not None or ple_embedding_quantization
            is not None) and base_already_quantized:
        raise ValueError(
            "--token_embedding_quantization requires an unquantized source "
            "checkpoint")
    quantized_embedding_names = []
    token_name = None
    ple_names: list[str] = []
    mtp_layers = _mtp_num_hidden_layers(model)
    mtp_quantized = False
    mtp_state_dict: dict[str, torch.Tensor] = {}
    mtp_dir = None
    if (mtp_layers > 0 and quantization is not None
            and not base_already_quantized):
        mtp_dir = _resolve_mtp_dir(mtp_draft_dir, model_dir)
    if mtp_dir is not None:
        text_ds = resolve_dataset(text_dataset, "text")
        from .models.mtp_draft import (export_quantized_mtp_state_dict,
                                       quantize_mtp_from_base)

        print(f"Detected {mtp_layers} MTP layer(s); quantizing MTP "
              f"draft (weights from {mtp_dir}) before base model.")
        quantized_mtp_draft = quantize_mtp_from_base(
            base_model=model,
            tokenizer=tokenizer,
            model_dir=mtp_dir,
            quantization=quantization,
            lm_head_quantization=lm_head_quantization,
            kv_cache_quantization=kv_cache_quantization,
            dtype=dtype,
            device=device,
            text_dataset=text_ds,
            num_samples=num_samples,
        )
        mtp_state_dict = export_quantized_mtp_state_dict(
            quantized_mtp_draft, dtype)
        print(f"Prepared {len(mtp_state_dict)} quantized MTP tensor(s) for "
              "unified export.")
        mtp_quantized = True
        del quantized_mtp_draft
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- Quantize base model ----------------------------------------------
    if base_already_quantized:
        print("Model already quantized — skipping.")
    else:
        # Fail fast when the user asks for CP quantization on a model that
        # has no CodePredictor — otherwise the cp_quantization argument
        # silently no-ops (build_quant_config still adds *code_predictor*
        # wildcards but they match nothing).
        if cp_quantization is not None and not has_code_predictor(model):
            raise ValueError(
                f"--cp_quantization={cp_quantization} requires a model with "
                "talker.code_predictor (Qwen3-Omni / Qwen3-TTS); the loaded "
                "checkpoint has none.")
        # The generic path can't dummy-walk a MoE thinker wrapper; joint
        # mode here would silently produce a Thinker-unquantized checkpoint.
        # (Qwen3-Omni never reaches here — it is delegated above.)
        if (cp_quantization is not None and quantization is not None
                and getattr(model, "thinker", None) is not None
                and "Moe" in type(model).__name__):
            raise ValueError(
                "Joint --quantization + --cp_quantization is not supported "
                "on this MoE thinker wrapper via the generic path.")
        # The joint loop prepends a backbone pass that calls ``model(...)``,
        # which the calibration model does not implement -- it is driven
        # through ``model.talker`` instead.
        if (cp_quantization is not None and quantization is not None
                and _is_qwen3_tts_model(model_dir)):
            raise ValueError(
                "Joint --quantization + --cp_quantization is not supported "
                "for Qwen3-TTS; the Talker stays FP16, so pass "
                "--cp_quantization fp8 on its own.")
        quant_cfg = build_quant_config(
            quantization,
            lm_head_quantization,
            kv_cache_quantization,
            visual_quantization=visual_quantization,
            visual_mha_quantization=visual_mha_quantization,
            audio_quantization=audio_quantization,
            cp_quantization=cp_quantization,
            fuse_gdn_qkvzba_scales=fuse_gdn_qkvzba_scales,
            exclude_action=alpamayo_config is not None,
            fp16_ple_projection=fp16_ple_projection,
            fp16_layer_index=(
                model.config.get_text_config().num_hidden_layers -
                1 if keep_last_layer_fp16 else None),
        )
        # QAT-Q4_0 checkpoints are pre-conditioned for symmetric per-block RTN;
        # AWQ's calibrated pre_quant_scale smoothing inflates INT4 error on them.
        # Force the range-only algorithm so pre_quant_scale stays identity (RTN),
        # matching the Q4_0 training recipe. Dense only: MoE expert stacking at
        # export relies on the shared resmoothed AWQ scales.
        if (quantization == "int4_awq" and not _is_moe_model(model)
                and _is_qat_rtn_checkpoint(model_dir)):
            quant_cfg["algorithm"] = "max"
            print(
                "Detected a QAT-Q4_0 checkpoint. Using range-based "
                "round-to-nearest quantization with an identity pre_quant_scale "
                "instead of AWQ activation smoothing, because smoothing lowers "
                "INT4 accuracy on weights that were already trained for "
                "per-block round-to-nearest.")
        if lm_head_quantization is not None:
            _untie_lm_head(model)
        if quantization == "int4_awq":
            append_quant_cfg_entries(quant_cfg,
                                     _int4_awq_excludes(model, quant_cfg))
        if (not quantize_gemma4_down_proj
                and quantization in ("int4_awq", "nvfp4", "nvfp4_a16_gptq")
                and model_type.startswith("gemma4")):
            # 4-bit down_proj loses precision on the clamped GeGLU intermediate.
            down_proj_names = [
                name for name, module in model.named_modules()
                if (isinstance(module, torch.nn.Linear)
                    and name.endswith("down_proj") and "vision" not in name
                    and "audio" not in name)
            ]
            append_quant_cfg_entries(quant_cfg, [{
                "quantizer_name": f"*{name}.{kind}_quantizer",
                "enable": False,
            } for name in down_proj_names for kind in ("weight", "input")])
        if (token_embedding_quantization is not None
                or ple_embedding_quantization is not None):
            token_name, ple_names, entries = _embedding_quant_cfg(
                model, token_embedding_quantization,
                ple_embedding_quantization)
            append_quant_cfg_entries(quant_cfg, entries)
            quantized_embedding_names.extend(name for name in (token_name,
                                                               *ple_names)
                                             if name is not None)

        lm_head_cfg = split_lm_head_calibration(quant_cfg,
                                                lm_head_quantization)

        if kv_cache_quantization is not None and _is_phi4mm_model(model_dir):
            _pre_register_phi4mm_attention_for_kv_quant(model)

        # Image calibration for a quantized visual tower, or for a backbone
        # whose image-token activations text-only data would miss.
        calibrate_on_images = (visual_quantization is not None
                               or _is_image_blind_calibration(
                                   model, quant_cfg, model_dir, quantization))

        if cp_quantization is not None and is_qwen3_next_omni(model):
            # Qwen3-Omni Next (dense + MoE share the class): the Talker fires
            # the CP inside its own generate loop, so calibration drives the
            # checkpoint's reference generation path with ChatML prompts
            # instead of the hand-built Thinker->Talker chain below.
            text_ds = resolve_dataset(text_dataset, "text")
            print(f"Text calibration dataset: {dataset_name(text_ds)}")
            cp_n = min(num_samples, 64)
            # 2x margin: samples can be skipped (short thinker replies).
            texts = list(islice(text_ds(), cp_n * 2))
            forward_loop = lambda m: qwen3_next_cp_calibration_loop(
                m, tokenizer, texts, num_cp_samples=cp_n)
            mtq.quantize(model, quant_cfg, forward_loop=forward_loop)
            if lm_head_cfg:
                mtq.quantize(model, lm_head_cfg, forward_loop=forward_loop)
        elif cp_quantization is not None and has_code_predictor(model):
            # CP is only reached via the Thinker->Talker->CP generation path,
            # so a dedicated loop drives that chain (bs=1: Talker uses 3D
            # RoPE, no batch-mixing). When backbone is co-quantized, prepend
            # a standard text pass; backbone forward doesn't fire CP
            # quantizers so CP amax matches standalone mode.
            text_ds = resolve_dataset(text_dataset, "text")
            print(f"Text calibration dataset: {dataset_name(text_ds)}")
            cp_loader = _text_calib_dataloader(tokenizer,
                                               text_ds,
                                               batch_size=1,
                                               num_samples=num_samples)
            cp_n = min(num_samples, 64)
            if quantization is not None:
                bb_loader = _text_calib_dataloader(tokenizer,
                                                   text_ds,
                                                   batch_size=16,
                                                   num_samples=num_samples)

                def _joint_cp_loop(m):
                    _calibrate(m, bb_loader)
                    qwen3_cp_calibration_loop(m,
                                              cp_loader,
                                              num_cp_samples=cp_n)

                mtq.quantize(model, quant_cfg, forward_loop=_joint_cp_loop)
                if lm_head_cfg:
                    mtq.quantize(model,
                                 lm_head_cfg,
                                 forward_loop=_joint_cp_loop)
            else:
                forward_loop = lambda m: qwen3_cp_calibration_loop(
                    m, cp_loader, num_cp_samples=cp_n)
                mtq.quantize(model, quant_cfg, forward_loop=forward_loop)
                if lm_head_cfg:
                    mtq.quantize(model, lm_head_cfg, forward_loop=forward_loop)
        elif is_qwen3_asr_model(model_dir):
            audio_ds = resolve_dataset(audio_dataset, "audio")
            print(f"Audio calibration dataset: {dataset_name(audio_ds)}")
            # ASR multimodal calibration: stream real (audio, transcript)
            # pairs through the joint audio_tower + text decoder so the
            # text quantizers see audio-embedding-spliced inputs (the
            # distribution they actually see at runtime). Mirror of the
            # visual_quantization branch below for VLMs.
            asr_samples = min(num_samples, 128)
            audio_n_window = int(model.audio_tower.config.get("n_window", 100))
            num_mel_bins = int(
                model.audio_tower.config.get("num_mel_bins", 128))
            audio_token_id = int(model._asr_audio_token_id)
            # Materialize the generator so ModelOpt can re-iterate
            # forward_loop (e.g. AutoQuantize algorithm selection).
            # Mirrors the visual path's _multimodal_calib_dataloader,
            # which returns a list for the same reason.
            batches = list(
                asr_calibration_dataloader(
                    tokenizer=tokenizer,
                    audio_token_id=audio_token_id,
                    audio_n_window=audio_n_window,
                    num_mel_bins=num_mel_bins,
                    audio_dataset=audio_ds,
                    num_samples=asr_samples,
                ))
            forward_loop = lambda m: _calibrate_asr_multimodal(m, batches)
            mtq.quantize(model, quant_cfg, forward_loop=forward_loop)
            if lm_head_cfg:
                mtq.quantize(model, lm_head_cfg, forward_loop=forward_loop)
        elif alpamayo_config is not None:
            if text_dataset is not None:
                print("[WAR] --text_dataset is ignored for Alpamayo; the "
                      "backbone is calibrated on --image_dataset.")
            image_ds = resolve_dataset(image_dataset, "image")
            print(f"Image calibration dataset (Alpamayo): "
                  f"{dataset_name(image_ds)}")
            batches = _alpamayo_calib_batches(model, image_ds,
                                              min(num_samples, 128))

            forward_loop = lambda m: _calibrate_multimodal(m.vlm, batches)
            with _skip_fused_expert_amax_sync():
                mtq.quantize(model, quant_cfg, forward_loop=forward_loop)
                if lm_head_cfg:
                    mtq.quantize(model, lm_head_cfg, forward_loop=forward_loop)
        elif calibrate_on_images:
            # Gemma4 Unified FP8/NVFP4 lands here too: the image batches below
            # are extended with (audio, ASR instruction) batches when an audio
            # dataset is given, so the backbone sees image, audio and text
            # token activations.
            image_ds = resolve_dataset(image_dataset, "image")
            print(f"Image calibration dataset: {dataset_name(image_ds)}")
            # Multimodal calibration: feed (image, text) pairs through the
            # whole VLM so visual + LLM quantizers both see real activations.
            _gemma4_patch_applied = False
            if visual_quantization is None:
                from .gemma4_patch import apply as _apply_gemma4_patch
                _gemma4_patch_applied = _apply_gemma4_patch(model, model_type)
            processor = AutoProcessor.from_pretrained(
                model_dir,
                trust_remote_code=True,
                **_tokenizer_kwargs(model_dir))
            mm_samples = min(num_samples, 128)
            batches = _multimodal_calib_dataloader(
                processor,
                image_dataset=image_ds,
                num_samples=mm_samples,
                is_phi4mm=_is_phi4mm_model(model_dir))
            # Mixing text batches in was tried and reverted: it wins back
            # some text accuracy but costs more on image benchmarks.
            if (audio_dataset is not None and audio_quantization is None
                    and quantization in ("fp8", "nvfp4")
                    and _is_gemma4_unified_model(model_dir)):
                audio_ds = resolve_dataset(audio_dataset, "audio")
                print(f"Audio calibration dataset (Gemma4 Unified): "
                      f"{dataset_name(audio_ds)}")
                batches = batches + _gemma4_audio_calib_batches(
                    processor, audio_ds, mm_samples)
            forward_loop = lambda m: _calibrate_multimodal(m, batches)
            with _skip_fused_expert_amax_sync():
                mtq.quantize(model, quant_cfg, forward_loop=forward_loop)
                if lm_head_cfg:
                    mtq.quantize(model, lm_head_cfg, forward_loop=forward_loop)
            if _gemma4_patch_applied:
                from .gemma4_patch import restore as _restore_gemma4_patch
                _restore_gemma4_patch(model)
        else:
            text_ds = resolve_dataset(text_dataset, "text")
            print(f"Text calibration dataset: {dataset_name(text_ds)}")
            batch_size = 16 if quantization in (None, "int4_awq") else 1
            loader = _text_calib_dataloader(tokenizer,
                                            text_ds,
                                            batch_size=batch_size,
                                            num_samples=num_samples)
            forward_loop = lambda m: _calibrate(m, loader)
            with _skip_fused_expert_amax_sync():
                mtq.quantize(model, quant_cfg, forward_loop=forward_loop)
                if lm_head_cfg:
                    mtq.quantize(model, lm_head_cfg, forward_loop=forward_loop)
        if fp16_ple_projection is not None:
            _validate_gemma4_ple_projection_fp16(model, fp16_ple_projection)
        if quantized_embedding_names:
            _validate_token_embedding_selection(model,
                                                quantized_embedding_names)
        if fuse_gdn_qkvzba_scales:
            n_shared = _share_gdn_qkvzba_scales(model)
            print(f"GDN qkvzba scale sharing: {n_shared} layer(s)")
        mtq.print_quant_summary(model)
        if visual_mha_quantization == "fp8":
            _surface_visual_q_scales(model)

    print(f"Quantization: {time.time() - t0:.1f}s")

    _fix_generation_config_for_strict_validate(model)
    _normalize_tied_weights_keys(model)

    # Per-tensor FP8 tables can be packed on CPU at checkpoint export.
    fp8_tables = [
        name for name, method in [(token_name, token_embedding_quantization)] +
        [(name, ple_embedding_quantization) for name in ple_names]
        if name and method == "fp8"
    ]
    offloaded_embeddings = fp8_tables if device != "cpu" else []
    if offloaded_embeddings:
        import modelopt.torch.export.unified_export_hf as _ueh
        with torch.inference_mode(), _skip_resmooth_for_hybrid(
                model, quantization or ""):
            _ueh.requantize_resmooth_fused_llm_layers(model)
        for name in offloaded_embeddings:
            model.get_submodule(name).to("cpu")
        torch.cuda.empty_cache()

    if mtp_layers > 0 and not mtp_quantized:
        mtp_layer_prefixes, mtp_state_dict = (
            _load_mtp_weights_for_unified_export(model, model_dir))
        if mtp_layer_prefixes:
            model._mtp_layer_prefixes = mtp_layer_prefixes

    attention_q_scales = _collect_attention_q_scales_for_export(model)
    extra_state_dict = dict(mtp_state_dict)
    extra_state_dict.update(attention_q_scales)
    # ModelOpt's scalar division can round in the source FP16/BF16 dtype.
    # Pack in FP32, exactly as export-time token and PLE quantization do.
    if fp8_tables:
        from tensorrt_edgellm.checkpoint.embedding_quantization import \
            quantize_embedding_to_fp8
        text_config = getattr(model.config, "text_config", model.config)
        for name in fp8_tables:
            table = model.get_submodule(name)
            if name.endswith(".ngram_embedding"):
                _export_ngram_table(table, text_config.split_ngram_parts)
                continue
            packed, scale = quantize_embedding_to_fp8(table.weight.detach())
            extra_state_dict[name + ".weight"] = packed
            extra_state_dict[name + ".weight_scale"] = scale.reshape(())

    os.makedirs(output_dir, exist_ok=True)
    # MoE wrapper has no top-level ``forward`` → ``export_hf_checkpoint``'s
    # dummy walk crashes. Route CP-only quantization on such wrappers through
    # ``qwen3_omni._export_submodel(model, "talker", ...)``.
    cp_only_moe_wrapper = (cp_quantization is not None and quantization is None
                           and has_code_predictor(model)
                           and getattr(model, "thinker", None) is not None
                           and ("Moe" in type(model).__name__
                                or is_qwen3_next_omni(model)))
    if cp_only_moe_wrapper:
        from .qwen3_omni import _export_submodel
        _export_submodel(model, "talker", output_dir)
        # HF Talker configs carry ``model_type=""`` and would fail component
        # dispatch. Patch in the Talker-root type — deliberately NOT the
        # full-root ``qwen3_omni_next``, which AutoConfig would default-fill
        # with the fork's non-JSON-serializable thinker/code2wav sections;
        # an unregistered type falls back to the raw config.json everywhere.
        # The CP exporter detects Talker-root via ``code_predictor_config``.
        if is_qwen3_next_omni(model):
            cfg_path = os.path.join(output_dir, "config.json")
            with open(cfg_path) as f:
                exported_cfg = json.load(f)
            if not exported_cfg.get("model_type"):
                exported_cfg["model_type"] = "qwen3_omni_next_talker"
                with open(cfg_path, "w") as f:
                    json.dump(exported_cfg, f, indent=2)
    else:
        with torch.inference_mode(), _skip_resmooth_for_hybrid(
                model, quantization or "", bool(offloaded_embeddings)):
            export_hf_checkpoint(model,
                                 export_dir=output_dir,
                                 extra_state_dict=extra_state_dict)
        if attention_q_scales:
            print("Exported calibrated Q-BMM scales for "
                  f"{len(attention_q_scales)} attention layer(s).")
    _remove_stale_safetensors_index(output_dir)
    _restore_gemma4_attention_geometry(model_dir, output_dir)
    _restore_dense_qwen4_exp_layer_types(model_dir, output_dir)
    _drop_undeclared_moe_defaults(model_dir, output_dir)
    _restore_source_model_types(model_dir, output_dir)
    if mtp_quantized:
        from .models.mtp_draft import list_quantized_mtp_layers
        list_quantized_mtp_layers(output_dir, mtp_state_dict)
    tokenizer.save_pretrained(output_dir)
    if processor is not None:
        if _is_phi4mm_model(model_dir):
            _copy_phi4mm_processor_files(model_dir, output_dir)
        else:
            processor.save_pretrained(output_dir)
    _keep_source_tokenizer_json(model_dir, output_dir)
    _copy_provider_compat_dir(model_dir, output_dir)

    # Copy preprocessor / processor configs so downstream tools (tensorrt_edgellm's
    # tensorrt-edgellm-export, the C++ visual builder) can find image preprocessing
    # parameters (patch_size, image_mean, image_std, ...).  ``export_hf_checkpoint``
    # only writes the model + hf_quant_config; processor metadata is part of the
    # source HF directory and must be carried over explicitly.
    for fname in ("preprocessor_config.json", "processor_config.json",
                  "video_preprocessor_config.json", "chat_template.jinja"):
        src = os.path.join(model_dir, fname)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(output_dir, fname))
    _copy_vocoder_dir(model_dir, output_dir)

    # Qwen3-ASR: convert the vanilla-Qwen3-shaped output back into the
    # qwen3_asr layout the runtime expects (re-prefix safetensors keys with
    # ``thinker.``, restore the qwen3_asr config.json + chat_template +
    # preprocessor). ``audio_tower.*`` weights are already in the exported
    # safetensors -- the joint calibration model carries them as a submodule.
    if is_qwen3_asr_model(model_dir):
        postprocess_qwen3_asr_checkpoint(model_dir, output_dir)

    print(f"Saved to {output_dir} (total {time.time() - t0:.1f}s)")
    return output_dir
