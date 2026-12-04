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
"""Record JSON events without making telemetry a prerequisite for useful work.

Context identifies the execution that produced an event (for example a local
run or a CI job). Setup supplies it; event producers need not understand its
keys. Timestamp is recording time; operation times belong in the payload.
"""

import dataclasses
import datetime
import json
import os
import pathlib
import sys
import typing
import uuid


def warn(error):
    print(f"WARNING: telemetry: {error}", file=sys.stderr)


def validate_event(event):
    """Validate the common envelope, without interpreting producer payloads."""
    if not isinstance(event, dict) or event.get("schema_version") != 1:
        raise ValueError("invalid telemetry envelope version")
    if not isinstance(event.get("event_type"), str) or not event["event_type"]:
        raise ValueError("event_type must be a nonempty string")
    if not isinstance(event.get("timestamp"), str):
        raise ValueError("timestamp must be an ISO timestamp")
    datetime.datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00"))
    if not isinstance(event.get("context"), dict) or not isinstance(
            event.get("data"), dict):
        raise ValueError("context and data must be JSON objects")
    json.dumps(event, allow_nan=False)
    return event


class EventSink(typing.Protocol):
    """Destination for a validated event; write failures are handled by Recorder."""

    def write(self, event: typing.Mapping[str, typing.Any]) -> None:
        ...


@dataclasses.dataclass
class FilesystemSink:
    """Publish complete event files into a local staging directory."""

    directory: pathlib.Path

    def write(self, event):
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / f"event-{uuid.uuid4().hex}.json"
        temporary = target.with_suffix(".tmp")
        try:
            temporary.write_text(json.dumps(event, allow_nan=False) + "\n",
                                 encoding="utf-8")
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)


@dataclasses.dataclass
class Recorder:
    """Attach execution context and record an event, warning on telemetry errors.

    Successful recording means the sink accepted the event, not that it has
    reached remote storage. Cancellation exceptions are not suppressed.
    """

    sink: typing.Optional[EventSink] = None
    context: dict = dataclasses.field(default_factory=dict)

    def record(self, event_type, data):
        if self.sink is None:
            return
        try:
            event = validate_event({
                "schema_version":
                1,
                "event_type":
                event_type,
                "timestamp":
                datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "context":
                self.context,
                "data":
                data,
            })
            self.sink.write(event)
        except (OSError, ValueError, TypeError, RecursionError) as error:
            warn(error)


@dataclasses.dataclass
class Settings:
    """Serializable recording settings; context correlates events with a run."""

    enabled: bool = False
    directory: typing.Optional[str] = None
    context: dict = dataclasses.field(default_factory=dict)

    def recorder(self):
        return Recorder(
            FilesystemSink(pathlib.Path(self.directory))
            if self.enabled else None, self.context)


def parse_settings(value):
    """Reject invalid configuration with a warning and disable recording."""
    try:
        if not isinstance(
                value,
                dict) or set(value) - {"enabled", "directory", "context"}:
            raise ValueError("invalid telemetry settings")
        enabled = value.get("enabled", False)
        directory = value.get("directory")
        context = value.get("context", {})
        if type(enabled) is not bool or not isinstance(context, dict):
            raise ValueError(
                "enabled must be boolean and context must be an object")
        if enabled and (not isinstance(directory, str) or not directory):
            raise ValueError("enabled telemetry requires a directory")
        json.dumps(context, allow_nan=False)
        return Settings(enabled, directory, context)
    except (ValueError, TypeError, RecursionError) as error:
        warn(error)
        return Settings()


def load_settings(path=None):
    """Read optional JSON configuration; absent means off, invalid warns."""
    if path is None:
        return Settings()
    try:
        return parse_settings(
            json.loads(pathlib.Path(path).read_text(encoding="utf-8")))
    except (OSError, ValueError) as error:
        warn(error)
        return Settings()
