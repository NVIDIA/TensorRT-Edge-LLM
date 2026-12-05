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
"""Shared cache outcome vocabulary, validation, and recording."""

import math
import re
import typing

from infra.telemetry import recording

ARTIFACTS = {"image", "ccache", "cutedsl", "onnx", "engine", "timing"}
OPERATIONS = {
    "key", "build", "deserialize", "lookup", "materialize", "prune", "publish",
    "pull", "push", "resolve", "restore", "serialize", "validate"
}
DECISIONS = {
    "built", "corruption", "descriptor-change", "deserialization-failure",
    "error", "forced-cold", "hit", "identical-publisher-race",
    "invalid-inventory", "invalid-manifest", "key-collision", "miss",
    "not-found", "oversized", "policy-disabled", "published", "quota-eviction",
    "restore-cost-gate", "schema-mismatch", "skipped", "unplanned-producer",
    "unrepresentable-input"
}
MISS_DECISIONS = DECISIONS - {
    "hit", "identical-publisher-race", "policy-disabled", "published",
    "skipped"
}
TOKEN = re.compile(r"^[a-z0-9][a-z0-9._:/-]{0,79}$")
KEY_PREFIX = re.compile(r"^[0-9a-f]{8,16}$")


def _token(value: typing.Any,
           name: str,
           allowed: typing.Optional[typing.Set[str]] = None,
           required: bool = True) -> str:
    text = "" if value is None else str(value)
    if not text and not required:
        return ""
    if not TOKEN.fullmatch(
            text) or allowed is not None and text not in allowed:
        raise ValueError(f"invalid cache event {name}")
    return text


def _number(value: typing.Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"invalid cache event {name}")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid cache event {name}") from error
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"invalid cache event {name}")
    return number


def normalize(
        payload: typing.Mapping[str,
                                typing.Any]) -> typing.Dict[str, typing.Any]:
    """Normalize common cache fields; preserve producer-normalized diagnostics."""
    result = {
        "elapsed_seconds":
        _number(payload.get("elapsed_seconds"), "elapsed_seconds"),
        "artifact":
        _token(payload.get("artifact"), "artifact", ARTIFACTS),
        "operation":
        _token(payload.get("operation"), "operation", OPERATIONS),
        "decision":
        _token(payload.get("decision"), "decision", DECISIONS),
        "reason":
        _token(payload.get("reason"), "reason"),
    }
    for name in ("namespace", "lane", "materialization", "field"):
        value = _token(payload.get(name), name, required=False)
        if value:
            result[name] = value
    key_prefix = str(payload.get("key_prefix") or "")
    if key_prefix:
        if not KEY_PREFIX.fullmatch(key_prefix):
            raise ValueError("invalid cache event key_prefix")
        result["key_prefix"] = key_prefix
    for name in ("files", "bytes_read", "bytes_written"):
        value = payload.get(name)
        if value is not None:
            number = _number(value, name)
            if not number.is_integer():
                raise ValueError(f"invalid cache event {name}")
            result[name] = int(number)
    for name in ("build_skipped", "inference_executed"):
        value = payload.get(name)
        if value is not None:
            if not isinstance(value, bool):
                raise ValueError(f"invalid cache event {name}")
            result[name] = value
    if payload.get("diagnostics"):
        result["diagnostics"] = payload["diagnostics"]
    return result


def record(event, recorder):
    """Validate cache-specific fields and submit a cache outcome event."""
    try:
        recorder.record("cache.outcome", normalize(event))
    except (ValueError, TypeError, AttributeError) as error:
        recording.warn(error)


def changed_field(previous, current):
    """Return a bounded category, never source paths or checkpoint identifiers."""
    groups = {
        "source": {"source", "exporter", "exporter_source", "sources"},
        "checkpoint": {
            "checkpoint", "checkpoint_identity", "draft_checkpoint",
            "tokenizer", "adapter", "calibration"
        },
        "options": {
            "commands", "options", "test_selection", "priority", "lane",
            "arguments"
        },
        "dependencies-image": {"dependencies", "image_digest", "environment"},
        "binaries": {"builders", "plugins"},
        "platform": {"platform"},
        "policy": {"epoch", "schema_version"},
    }
    changed = {
        key
        for key in set(previous) | set(current)
        if previous.get(key) != current.get(key)
    }
    matches = [name for name, fields in groups.items() if fields & changed]
    return matches[0] if len(
        matches) == 1 else "multiple" if matches else "descriptor"
