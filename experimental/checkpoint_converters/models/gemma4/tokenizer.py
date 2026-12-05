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
"""Model tokenizer metadata and cross-file consistency for Gemma4 conversion."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Mapping

from ... import schema

TOKENIZER_JSON_FILES: Final = (
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
CHAT_TEMPLATE_FILE: Final = "chat_template.jinja"
TOKENIZER_FILES: Final = TOKENIZER_JSON_FILES + (CHAT_TEMPLATE_FILE, )

_TOKEN_ROLES: Final = ("audio", "boa", "boi", "bos", "eoa", "eoi", "eos",
                       "image", "mask", "pad", "unk")


def _is_token_id(value: Any) -> bool:
    return isinstance(value,
                      int) and not isinstance(value, bool) and value >= 0


def _token_content(value: Any) -> str:
    if isinstance(value, dict):
        value = value.get("content")
    if not isinstance(value, str) or not value:
        raise schema.ConversionError(
            "model tokenizer has an invalid special-token declaration")
    return value


def _fingerprint(value: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True).encode("utf-8")).hexdigest()


def _vocabulary(
        value: dict[str, Any]) -> tuple[dict[str, int], dict[str, int]]:
    vocab = value["model"].get("vocab")
    if (not isinstance(vocab, dict) or not vocab
            or any(not token or not _is_token_id(token_id)
                   for token, token_id in vocab.items())
            or len(set(vocab.values())) != len(vocab)):
        raise schema.ConversionError(
            "tokenizer.json has an invalid vocabulary")
    tokens = dict(vocab)
    by_id = {token_id: token for token, token_id in tokens.items()}
    added_ids = set()
    special = {}
    for token in value["added_tokens"]:
        if not isinstance(token, dict) or not isinstance(
                token.get("special"), bool):
            raise schema.ConversionError(
                "tokenizer.json has an invalid added token")
        content = _token_content(token)
        token_id = token.get("id")
        if (not _is_token_id(token_id) or token_id in added_ids
                or (token_id in by_id and by_id[token_id] != content)
                or (content in tokens and tokens[content] != token_id)):
            raise schema.ConversionError(
                "tokenizer.json added token conflicts with the vocabulary")
        added_ids.add(token_id)
        by_id[token_id] = content
        tokens[content] = token_id
        if token.get("special") is True:
            special[content] = token_id
    if set(by_id) != set(range(len(by_id))):
        raise schema.ConversionError(
            "tokenizer.json vocabulary IDs must be contiguous from zero")
    return tokens, special


def validate_tokenizer_asset(name: str, value: dict[str, Any]) -> None:
    """Validate the supported serialization without imposing public-model IDs."""
    if name == "generation_config.json":
        eos = value.get("eos_token_id")
        eos = eos if isinstance(eos, list) else [eos]
        if (not _is_token_id(value.get("bos_token_id"))
                or not _is_token_id(value.get("pad_token_id")) or not eos
                or any(not _is_token_id(token_id)
                       for token_id in eos) or len(set(eos)) != len(eos)):
            raise schema.ConversionError(
                "generation_config.json has incompatible token IDs")
        return
    if name == "tokenizer_config.json":
        if (value.get("tokenizer_class") != "GemmaTokenizer"
                or value.get("backend") != "tokenizers"):
            raise schema.ConversionError(
                "tokenizer_config.json has an incompatible Gemma4 backend")
        for role in _TOKEN_ROLES:
            _token_content(value.get(f"{role}_token"))
        extra = value.get("extra_special_tokens")
        if not isinstance(extra, list) or len(extra) != 1:
            raise schema.ConversionError(
                "Gemma4 requires one video token in extra_special_tokens")
        _token_content(extra[0])
        return
    model = value.get("model")
    if (value.get("version") != "1.0" or not isinstance(model, dict)
            or model.get("type") != "BPE"
            or model.get("byte_fallback") is not True
            or not isinstance(model.get("merges"), list) or not model["merges"]
            or any(not isinstance(value.get(section), dict)
                   for section in ("normalizer", "pre_tokenizer",
                                   "post_processor", "decoder"))
            or not isinstance(value.get("added_tokens"), list)):
        raise schema.ConversionError(
            "tokenizer.json has an incompatible Gemma4 schema")
    _vocabulary(value)


def _validate_post_processor(processor: dict[str, Any],
                             tokens: Mapping[str, int]) -> None:
    if not isinstance(processor, dict):
        raise schema.ConversionError(
            "tokenizer.json has an invalid post_processor")
    processor_type = processor.get("type")
    if processor_type == "Sequence":
        children = processor.get("processors")
        if not isinstance(children, list):
            raise schema.ConversionError(
                "tokenizer.json has an invalid post_processor sequence")
        for child in children:
            _validate_post_processor(child, tokens)
    elif processor_type == "TemplateProcessing":
        entries = processor.get("special_tokens")
        if not isinstance(entries, dict):
            raise schema.ConversionError(
                "tokenizer.json has invalid post_processor special tokens")
        for entry in entries.values():
            if not isinstance(entry, dict):
                raise schema.ConversionError(
                    "tokenizer.json has an invalid post_processor token")
            contents, ids = entry.get("tokens"), entry.get("ids")
            if (not isinstance(contents, list) or not isinstance(ids, list)
                    or not contents or len(contents) != len(ids)
                    or any(not isinstance(content, str) or not _is_token_id(
                        token_id) or tokens.get(content) != token_id
                           for content, token_id in zip(contents, ids))):
                raise schema.ConversionError(
                    "post_processor special-token IDs conflict with the vocabulary"
                )
    elif processor_type in ("BertProcessing", "RobertaProcessing"):
        for key in ("cls", "sep"):
            entry = processor.get(key)
            if (not isinstance(entry, list) or len(entry) != 2
                    or not isinstance(entry[0], str)
                    or not _is_token_id(entry[1])
                    or tokens.get(entry[0]) != entry[1]):
                raise schema.ConversionError(
                    "post_processor special-token IDs conflict with the vocabulary"
                )


@dataclass(frozen=True)
class ModelTokenizer:
    """Validated token roles, stop IDs, vocabulary capacity, and asset identity."""

    vocab_size: int
    token_ids: Mapping[str, int]
    eos_token_ids: tuple[int, ...]
    asset_fingerprints: Mapping[str, str]

    @classmethod
    def from_assets(cls, assets: Mapping[str, dict[str,
                                                   Any]]) -> ModelTokenizer:
        """Resolve roles and reject disagreement between supplied model assets."""
        for name in TOKENIZER_JSON_FILES:
            validate_tokenizer_asset(name, assets[name])
        tokenizer = assets["tokenizer.json"]
        config = assets["tokenizer_config.json"]
        generation = assets["generation_config.json"]
        tokens, special = _vocabulary(tokenizer)
        roles = {
            role: _token_content(config[f"{role}_token"])
            for role in _TOKEN_ROLES
        }
        roles["video"] = _token_content(config["extra_special_tokens"][0])
        if any(content not in special for content in roles.values()):
            raise schema.ConversionError(
                "tokenizer_config.json references undeclared special tokens")
        token_ids = {role: special[content] for role, content in roles.items()}
        if tokenizer["model"].get("unk_token") != roles["unk"]:
            raise schema.ConversionError(
                "tokenizer.json has an incompatible unknown token")
        for role in ("bos", "pad"):
            if generation[f"{role}_token_id"] != token_ids[role]:
                raise schema.ConversionError(
                    f"generation_config.json has incompatible {role}_token_id")
        eos = generation["eos_token_id"]
        eos = tuple(eos) if isinstance(eos, list) else (eos, )
        if token_ids["eos"] not in eos or any(token_id not in special.values()
                                              for token_id in eos):
            raise schema.ConversionError(
                "generation_config.json has incompatible EOS stop IDs")
        decoder = config.get("added_tokens_decoder", {})
        if not isinstance(decoder, dict):
            raise schema.ConversionError(
                "tokenizer_config.json has an invalid added_tokens_decoder")
        for key, value in decoder.items():
            content = _token_content(value)
            if (key != str(tokens.get(content)) or not isinstance(value, dict)
                    or ("special" in value
                        and value["special"] is not (content in special))):
                raise schema.ConversionError(
                    "added_tokens_decoder conflicts with the vocabulary")
        _validate_post_processor(tokenizer["post_processor"], tokens)
        return cls(
            len(tokens), MappingProxyType(token_ids), eos,
            MappingProxyType({
                name: _fingerprint(value)
                for name, value in assets.items()
            }))

    def validate_asset(self, name: str, value: dict[str, Any]) -> None:
        """Prevent publication with assets different from the resolved config."""
        if _fingerprint(value) != self.asset_fingerprints[name]:
            raise schema.ConversionError(
                f"model tokenizer asset changed during conversion: {name}")


def validate_tokenizer_assets(tokenizer_path: Path) -> ModelTokenizer:
    """Load a safe exact asset set and resolve its model tokenizer contract."""
    actual_names = {entry.name for entry in tokenizer_path.iterdir()}
    expected_names = set(TOKENIZER_FILES)
    if actual_names != expected_names:
        raise schema.ConversionError(
            "tokenizer directory must contain exactly the required assets; "
            f"missing={sorted(expected_names - actual_names)}, "
            f"unexpected={sorted(actual_names - expected_names)}")
    assets = {}
    for name in TOKENIZER_JSON_FILES:
        asset = tokenizer_path / name
        if asset.is_symlink() or not asset.is_file():
            raise schema.ConversionError(
                f"tokenizer asset must be a regular non-symlink file: {asset}")
        assets[name], _ = schema.load_json_asset(asset)
    chat_template = tokenizer_path / CHAT_TEMPLATE_FILE
    if (chat_template.is_symlink() or not chat_template.is_file()
            or not chat_template.read_bytes()):
        raise schema.ConversionError(
            f"tokenizer asset must be a nonempty regular non-symlink file: {chat_template}"
        )
    return ModelTokenizer.from_assets(assets)
