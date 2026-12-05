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
"""Driver for TestHLAPI.test_server_dataset_eval_tts.

Launches the real `tensorrt-edgellm-serve` CLI as a subprocess, drives a
TTS dataset against the real `/v1/audio/speech` endpoint with concurrent
requests, and prints a `SERVER_DATASET_EVAL_SUMMARY: <json>` line followed
by `SERVER_DATASET_EVAL_PASSED` on success. Invoked by
test_server_pipeline.py, never imported.
"""
import argparse
import concurrent.futures
import http.client
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _server_driver_common import free_port, launch, stop, wait_ready  # noqa: E402  isort:skip


def _request_text(req):
    for message in req["messages"]:
        content = message.get("content")
        if isinstance(content, str):
            return content
    raise ValueError(f"no text content in request {req.get('id')}")


def _send_one(port, voice, gen, req, idx):
    body = {
        "input": _request_text(req),
        "voice": voice,
        "response_format": "pcm",
        **gen,
    }
    submit_ns = time.monotonic_ns()
    try:
        connection = http.client.HTTPConnection('127.0.0.1', port, timeout=600)
        connection.request('POST',
                           '/v1/audio/speech',
                           body=json.dumps(body).encode(),
                           headers={'content-type': 'application/json'})
        response = connection.getresponse()
        audio_bytes = response.read()
        connection.close()
        completion_ns = time.monotonic_ns()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {audio_bytes[:300]}")
        if not audio_bytes:
            raise RuntimeError("empty audio response")
        return {
            "idx": idx,
            "success": True,
            "audio_bytes": len(audio_bytes),
            "ttft_ms": None,
            "total_ms": (completion_ns - submit_ns) / 1e6,
        }
    except Exception as error:
        return {
            "idx": idx,
            "success": False,
            "audio_bytes": 0,
            "error": f"{type(error).__name__}: {error}",
            "ttft_ms": None,
            "total_ms": (time.monotonic_ns() - submit_ns) / 1e6,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--server-command-json', required=True)
    parser.add_argument('--dataset-file', required=True)
    parser.add_argument('--concurrency', type=int, required=True)
    parser.add_argument('--output-file', required=True)
    args = parser.parse_args()

    port = free_port()
    command = json.loads(args.server_command_json) + ['--port', str(port)]

    with open(args.dataset_file) as f:
        dataset = json.load(f)
    requests = dataset["requests"]
    voice = dataset.get("speaker", "")
    gen = {
        "talker_temperature": dataset.get("talker_temperature", 0.9),
        "talker_top_k": dataset.get("talker_top_k", 50),
        "talker_top_p": dataset.get("talker_top_p", 1.0),
        "repetition_penalty": dataset.get("repetition_penalty", 1.05),
    }

    # _server_cli_args's defaults are sized for a handful of fixed
    # requests, not a dataset with hundreds; raise the admission window.
    for flag, value in (('--max-queued-requests',
                         str(len(requests) + args.concurrency)),
                        ('--queue-timeout', '600')):
        try:
            command[command.index(flag) + 1] = value
        except ValueError:
            command += [flag, value]

    with tempfile.TemporaryFile(mode='w+') as server_log:
        process = launch(command, server_log)
        try:
            wait_ready(process, port, server_log)

            results = [None] * len(requests)
            wall_start = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(
                    max_workers=args.concurrency) as pool:
                futures = {
                    pool.submit(_send_one, port, voice, gen, req, idx): idx
                    for idx, req in enumerate(requests)
                }
                for future in concurrent.futures.as_completed(futures):
                    result = future.result()
                    results[result["idx"]] = result
            wall_ms = (time.monotonic() - wall_start) * 1000
        finally:
            stop(process, timeout=30)

    failed = [r for r in results if not r["success"]]
    summary = {
        "performance": {
            "num_requests": len(results),
            "num_failed": len(failed),
            "wall_clock_ms": wall_ms,
            "total_audio_bytes": sum(r["audio_bytes"] for r in results),
        },
        "accuracy": None,
        "failures_sample": [r["error"] for r in failed[:5]],
    }

    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
    with open(args.output_file, "w") as f:
        json.dump(summary, f)

    print('SERVER_DATASET_EVAL_SUMMARY: ' + json.dumps(summary))
    print('SERVER_DATASET_EVAL_PASSED')


if __name__ == '__main__':
    main()
