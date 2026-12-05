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
"""Bounded local event collection and atomic filesystem publication."""

import json
import os
import pathlib
import uuid

from infra.telemetry import recording

MAX_RECORDS = 1000
MAX_RECORD_BYTES = 65536
MAX_PORTABLE_BYTES = 1572864


def read_events(directory):
    """Read validated event envelopes, warning and skipping unusable records."""
    events = []
    invalid = 0
    try:
        paths = sorted(pathlib.Path(directory).glob("*.json"))
        if len(paths) > MAX_RECORDS:
            recording.warn("event count exceeds collection limit")
            invalid += len(paths) - MAX_RECORDS
        for path in paths[:MAX_RECORDS]:
            try:
                if path.is_symlink() or path.stat().st_size > MAX_RECORD_BYTES:
                    raise ValueError(f"unusable event file: {path}")
                events.append(
                    (path.name,
                     recording.validate_event(
                         json.loads(path.read_text(encoding="utf-8")))))
            except (OSError, ValueError, TypeError, RecursionError) as error:
                recording.warn(error)
                invalid += 1
    except OSError as error:
        recording.warn(error)
    return events, invalid


def publish_json(path, value):
    """Publish one complete JSON document; return false on delivery failure."""
    path = pathlib.Path(path)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        payload = json.dumps(value, allow_nan=False) + "\n"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(payload, encoding="utf-8")
        os.replace(temporary, path)
        return True
    except (OSError, ValueError, TypeError) as error:
        recording.warn(error)
        return False
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError as error:
            recording.warn(error)


def publish_events(events, directory):
    for name, event in events:
        publish_json(pathlib.Path(directory) / name, event)


def portable_events(events):
    """Bound embedded event data independently of raw shared publication."""
    size = sum(len(json.dumps(event).encode("utf-8")) for _, event in events)
    if size > MAX_PORTABLE_BYTES:
        recording.warn("portable event size limit exceeded")
        return []
    return [event for _, event in events]
