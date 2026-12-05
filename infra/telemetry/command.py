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
"""Construct completion events for shell commands and Python phases."""

import argparse
import datetime

from infra.telemetry import recording


def record(recorder, label, status, exit_code, started, finished):
    try:
        if not isinstance(label, str) or status not in {
                "success", "failure", "timeout"
        }:
            raise ValueError("invalid command completion")
        started, finished = float(started), float(finished)
        if finished < started:
            raise ValueError("command finished before it started")
        recorder.record(
            "command.completed", {
                "label":
                label,
                "status":
                status,
                "exit_code":
                int(exit_code),
                "started_epoch":
                started,
                "finished_epoch":
                finished,
                "started_at":
                datetime.datetime.fromtimestamp(
                    started, datetime.timezone.utc).isoformat(),
                "finished_at":
                datetime.datetime.fromtimestamp(
                    finished, datetime.timezone.utc).isoformat(),
                "elapsed_seconds":
                finished - started,
            })
    except (ValueError, TypeError, OverflowError) as error:
        recording.warn(error)


class Parser(argparse.ArgumentParser):

    def error(self, message):
        raise ValueError(message)


def main():
    parser = Parser(description=__doc__)
    parser.add_argument("--config")
    for name in ("label", "status", "exit-code", "started", "finished"):
        parser.add_argument("--" + name, required=True)
    try:
        args = parser.parse_args()
        record(
            recording.load_settings(args.config).recorder(), args.label,
            args.status, args.exit_code, args.started, args.finished)
    except ValueError as error:
        recording.warn(error)


if __name__ == "__main__":
    main()
