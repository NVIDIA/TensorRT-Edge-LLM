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
"""Driver for TestHLAPI.test_server_dataset_eval_asr.

Launches the real `tensorrt-edgellm-serve` CLI as a subprocess, drives an
ASR dataset against the real `/v1/audio/transcriptions` endpoint with
concurrent requests (audio uploaded as multipart file bytes, not
referenced by path), and prints a `SERVER_DATASET_EVAL_SUMMARY: <json>`
line followed by `SERVER_DATASET_EVAL_PASSED` on success. Invoked by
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


def _audio_rel_path(req):
    for message in req["messages"]:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if isinstance(item, dict) and item.get("type") == "audio":
                return item["audio"]
    raise ValueError(f"no audio content item in request {req.get('id')}")


def _send_one(port, audio_root, req, idx):
    audio_path = os.path.join(audio_root, _audio_rel_path(req))
    submit_ns = time.monotonic_ns()
    try:
        with open(audio_path, 'rb') as f:
            audio_bytes = f.read()
        filename = os.path.basename(audio_path)
        boundary = f'----EdgeLLMASRBoundary{idx}'
        body = (f'--{boundary}\r\n'
                f'Content-Disposition: form-data; name="file"; '
                f'filename="{filename}"\r\n'
                f'Content-Type: application/octet-stream\r\n\r\n'
                ).encode() + audio_bytes + (
                    f'\r\n--{boundary}\r\n'
                    f'Content-Disposition: form-data; name="response_format"'
                    f'\r\n\r\njson\r\n--{boundary}--\r\n').encode()
        connection = http.client.HTTPConnection('127.0.0.1', port, timeout=600)
        connection.request('POST',
                           '/v1/audio/transcriptions',
                           body=body,
                           headers={
                               'content-type':
                               f'multipart/form-data; boundary={boundary}'
                           })
        response = connection.getresponse()
        raw = response.read()
        connection.close()
        completion_ns = time.monotonic_ns()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {raw[:300]}")
        text = json.loads(raw).get("text", "")
        return {
            "idx": idx,
            "success": True,
            "output_text": text,
            "ttft_ms": None,
            "total_ms": (completion_ns - submit_ns) / 1e6,
            "completion_tokens": None,
        }
    except Exception as error:
        return {
            "idx": idx,
            "success": False,
            "output_text": "",
            "error": f"{type(error).__name__}: {error}",
            "ttft_ms": None,
            "total_ms": (time.monotonic_ns() - submit_ns) / 1e6,
            "completion_tokens": None,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--server-command-json', required=True)
    parser.add_argument('--dataset-file', required=True)
    parser.add_argument('--audio-root', required=True)
    parser.add_argument('--concurrency', type=int, required=True)
    parser.add_argument('--output-file', required=True)
    args = parser.parse_args()

    port = free_port()
    command = json.loads(args.server_command_json) + ['--port', str(port)]

    with open(args.dataset_file) as f:
        dataset = json.load(f)
    requests = dataset["requests"]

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
                    pool.submit(_send_one, port, args.audio_root, req, idx):
                    idx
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
        },
        "accuracy": None,
        "failures_sample": [r["error"] for r in failed[:5]],
    }

    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
    with open(args.output_file, "w") as f:
        json.dump(
            {
                **summary,
                "responses": [{
                    "output_text": r["output_text"],
                    "request_idx": r["idx"]
                } for r in results],
            }, f)

    print('SERVER_DATASET_EVAL_SUMMARY: ' + json.dumps(summary))
    print('SERVER_DATASET_EVAL_PASSED')


if __name__ == '__main__':
    main()
