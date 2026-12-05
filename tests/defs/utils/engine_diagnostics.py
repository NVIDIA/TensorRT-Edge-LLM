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
"""Explain engine identity differences and prepare bounded, redacted diagnostics.

The coordinator normalizes diagnostic detail before recording it. These
explanations do not participate in cache reuse decisions.
"""

import hashlib
import json
import re

MAX_CANDIDATES = 4
MAX_CHANGES = 16
PUBLIC_PLATFORM = {
    "platform.system",
    "platform.machine",
    "platform.cuda_version",
    "platform.trt_version",
    "platform.trt_rtx_version",
    "platform.job_image",
    "platform.gpu.name",
    "platform.gpu.compute_capability",
    "platform.gpu.driver_version",
}


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value,
                                     sort_keys=True).encode()).hexdigest()


def _name(value):
    text = str(value)
    return text if re.fullmatch(r"[A-Za-z0-9_.+-]{1,80}",
                                text) else ("redacted-" +
                                            _fingerprint(value)[:12])


def _inputs(descriptor):
    result = {}
    for key, value in descriptor.items():
        if key == "builders":
            occurrences = {}
            for item in value:
                name = "builders." + _name(item.get("role")) + "." + _name(
                    item.get("name"))
                index = occurrences.get(name, 0)
                occurrences[name] = index + 1
                result[f"{name}.{index}"] = {
                    field: item[field]
                    for field in ("bytes", "sha256")
                }
        elif key == "platform":
            for field, content in value.items():
                if field == "gpu" and isinstance(content, dict):
                    for attribute, entry in content.items():
                        result["platform.gpu." + _name(attribute)] = entry
                else:
                    result["platform." + _name(field)] = content
        elif key == "commands":
            for index, command in enumerate(value):
                for field, content in command.items():
                    name = f"commands.{index}." + _name(field)
                    if field == "arguments":
                        for position, argument in enumerate(content):
                            flag = argument.partition("=")[0]
                            suffix = "." + _name(flag) if flag.startswith(
                                "--") else ""
                            result[f"{name}.{position}{suffix}"] = argument
                    else:
                        result[name] = content
        else:
            result[_name(key)] = value
    return result


def _value(field, value):
    if field.startswith("builders.") and isinstance(value, dict):
        return value
    if field in PUBLIC_PLATFORM and isinstance(value, (str, int)):
        if re.fullmatch(r"[A-Za-z0-9 ._:+-]{1,120}", str(value)):
            return {"value": value}
    return {"fingerprint": _fingerprint(value)}


def append(candidates,
           namespace,
           decision,
           entry=None,
           current=None,
           metadata=None):
    """Capture each lookup before publication can replace its old metadata."""
    if len(candidates) >= MAX_CANDIDATES:
        candidates[-1]["truncated"] = True
        return
    candidate = {"namespace": namespace, "decision": decision, "changes": []}
    try:
        if decision == "descriptor-change":
            if metadata is None:
                metadata = json.loads((entry / ".engine_meta").read_text())
            previous = metadata.get("key_descriptor", {})
            old, new = _inputs(previous), _inputs(current)
            fields = sorted(field for field in old.keys() | new.keys()
                            if field not in old or field not in new
                            or old[field] != new[field])
            for field in fields[:MAX_CHANGES]:
                change = {"field": field, "change": "changed"}
                for label, inputs in (("old", old), ("new", new)):
                    if field in inputs:
                        change[label] = _value(field, inputs[field])
                    else:
                        change[
                            "change"] = "added" if label == "old" else "removed"
                candidate["changes"].append(change)
            candidate["truncated"] = len(fields) > MAX_CHANGES
            if not fields:
                candidate["changes"].append({
                    "field": "descriptor-order-or-manifest",
                    "change": "changed",
                    "old": {
                        "fingerprint": _fingerprint(previous)
                    },
                    "new": {
                        "fingerprint": _fingerprint(current)
                    },
                })
    except Exception:
        # Diagnostic failures must not alter restore or publication decisions.
        candidate["diagnostic_error"] = True
    candidates.append(candidate)


def normalize(candidates):
    """Validate and bound engine diagnostic detail before telemetry submission."""
    result = []
    for candidate in candidates[:MAX_CANDIDATES]:
        row = {key: candidate[key] for key in ("namespace", "decision")}
        if not all(
                re.fullmatch(r"[a-z0-9._-]{1,100}", row[key]) for key in row):
            raise ValueError("invalid diagnostic lookup")
        row["changes"] = []
        row["truncated"] = bool(candidate.get("truncated"))
        row["diagnostic_error"] = bool(candidate.get("diagnostic_error"))
        for change in candidate["changes"][:MAX_CHANGES]:
            field = change["field"]
            if not re.fullmatch(r"[A-Za-z0-9._+-]{1,220}", field):
                raise ValueError("invalid diagnostic field")
            if change["change"] not in {"added", "removed", "changed"}:
                raise ValueError("invalid diagnostic change")
            item = {"field": field, "change": change["change"]}
            for label in ("old", "new"):
                if label not in change:
                    continue
                data = change[label]
                clean = {}
                for key in ("sha256", "fingerprint"):
                    if key in data:
                        if not re.fullmatch(r"[0-9a-f]{64}", data[key]):
                            raise ValueError("invalid diagnostic fingerprint")
                        clean[key] = data[key]
                if "bytes" in data and type(
                        data["bytes"]) is int and data["bytes"] >= 0:
                    clean["bytes"] = data["bytes"]
                if "value" in data and field in PUBLIC_PLATFORM:
                    if not re.fullmatch(r"[A-Za-z0-9 ._:+-]{1,120}",
                                        str(data["value"])):
                        raise ValueError("invalid diagnostic platform")
                    clean["value"] = data["value"]
                item[label] = clean
            row["changes"].append(item)
        result.append(row)
    if len(json.dumps(result)) > 24000:
        raise ValueError("diagnostic size limit")
    return result
