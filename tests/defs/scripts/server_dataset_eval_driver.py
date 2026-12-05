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
"""Driver for TestHLAPI.test_server_dataset_eval.

Launches the real `tensorrt-edgellm-serve` CLI as a subprocess, drives a
text/VLM dataset against the real `/v1/chat/completions` endpoint with
concurrent streaming requests, scores MCQ accuracy when the dataset
carries an "answer" field, and prints a
`SERVER_DATASET_EVAL_SUMMARY: <json>` line followed by
`SERVER_DATASET_EVAL_PASSED` on success. Invoked by test_server_pipeline.py,
never imported.
"""
import argparse
import concurrent.futures
import http.client
import json
import os
import re
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _server_driver_common import free_port, get_json, launch, wait_ready  # noqa: E402  isort:skip


def _rewrite_media_refs(requests, media_root):
    """VLM datasets reference images by a path relative to the dataset
    tree; rewrite those to absolute paths under media_root before
    sending, since --allowed-local-media-path resolves a relative path
    against the server's own process cwd, not the dataset."""
    for req in requests:
        for message in req.get("messages", []):
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for item in content:
                if not isinstance(item, dict):
                    continue
                for key in ("image", "video", "image_url", "video_url"):
                    ref = item.get(key)
                    if isinstance(ref, str) and not ref.startswith(
                        ("data:", "http://", "https://", "file:")):
                        item[key] = os.path.join(media_root, ref)
                    elif isinstance(ref, dict) and isinstance(
                            ref.get("url"), str) and not ref["url"].startswith(
                                ("data:", "http://", "https://", "file:")):
                        ref["url"] = os.path.join(media_root, ref["url"])


def _send_one(port, gen, req, idx):
    # "model" is intentionally omitted: serving_chat.py only 404s when the
    # field is present AND mismatched (`if request.model and request.model
    # != self._client.model_name`), so leaving it unset works for every
    # checkpoint/model_name combination without us having to resolve it.
    body = {
        "messages": req["messages"],
        # Per-request "max_generate_length" takes precedence over the
        # dataset's document-level default, matching
        # _convert_openai_request's existing precedence for prepared
        # datasets that do set it per-request.
        "max_tokens": req.get("max_generate_length", gen["max_tokens"]),
        "temperature": gen["temperature"],
        "top_p": gen["top_p"],
        "apply_chat_template": gen["apply_chat_template"],
        "stream": True,
        "stream_options": {
            "include_usage": True
        },
    }
    submit_ns = time.monotonic_ns()
    first_token_ns = None
    text_parts = []
    completion_tokens = None
    try:
        connection = http.client.HTTPConnection('127.0.0.1', port, timeout=600)
        connection.request('POST',
                           '/v1/chat/completions',
                           body=json.dumps(body).encode(),
                           headers={'content-type': 'application/json'})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(
                f"HTTP {response.status}: {response.read()[:300]}")
        # readline(), not read(4096): read() blocks accumulating chunks
        # across many SSE frames, badly skewing first_token_ns; readline()
        # returns as soon as one line is on the wire.
        while True:
            raw_line = response.readline()
            if not raw_line:
                break
            line = raw_line.decode().strip()
            if not line or not line.startswith("data: "):
                continue
            payload = line[len("data: "):]
            if payload == "[DONE]":
                continue
            obj = json.loads(payload)
            # A ServerError mid-stream (after the HTTP 200 headers are
            # already sent) arrives as its own SSE event with no
            # "choices" field -- skipping it here as if it were just a
            # keepalive would mask a real inference failure as success.
            stream_error = obj.get("error")
            if stream_error:
                raise RuntimeError(f"server error: {stream_error}")
            usage = obj.get("usage")
            if usage:
                completion_tokens = usage.get("completion_tokens")
            choices = obj.get("choices") or []
            if not choices:
                continue
            fragment = choices[0].get("delta", {}).get("content")
            if fragment:
                if first_token_ns is None:
                    first_token_ns = time.monotonic_ns()
                text_parts.append(fragment)
        connection.close()
        completion_ns = time.monotonic_ns()
        return {
            "idx":
            idx,
            "success":
            True,
            "output_text":
            "".join(text_parts),
            "ttft_ms":
            ((first_token_ns - submit_ns) / 1e6 if first_token_ns else None),
            "total_ms": (completion_ns - submit_ns) / 1e6,
            "completion_tokens":
            completion_tokens,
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


def _score_accuracy(results, requests):
    correct = 0
    scored = 0
    for r, req in zip(results, requests):
        answer = req.get("answer")
        if answer is None or not r["success"]:
            continue
        scored += 1
        predicted = r["output_text"].strip()
        # Prefer an explicit "answer is X"/"answer: X" phrase over scanning
        # every character, which false-positives on the "A" in "answer".
        # Fall back to the first standalone A-J letter (word-bounded, so it
        # won't match inside "ANSWER").
        explicit = re.search(r"answer(?:\s+is)?[:\s]+\(?([A-J])\b", predicted,
                             re.IGNORECASE)
        if explicit:
            predicted_letter = explicit.group(1).upper()
        else:
            standalone = re.search(r"\b([A-J])\b", predicted.upper())
            predicted_letter = standalone.group(1) if standalone else ""
        if predicted_letter == str(answer).strip().upper():
            correct += 1
    return correct, scored


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--server-command-json', required=True)
    parser.add_argument('--dataset-file', required=True)
    parser.add_argument('--media-root', default=None)
    parser.add_argument('--concurrency', type=int, required=True)
    parser.add_argument('--output-file', required=True)
    args = parser.parse_args()

    port = free_port()
    command = json.loads(args.server_command_json) + ['--port', str(port)]

    with open(args.dataset_file) as f:
        dataset = json.load(f)
    requests = dataset["requests"]
    gen = {
        "max_tokens": dataset.get("max_generate_length", 64),
        "temperature": dataset.get("temperature", 0),
        "top_p": dataset.get("top_p", 1),
        "apply_chat_template": dataset.get("apply_chat_template", True),
    }

    if args.media_root:
        _rewrite_media_refs(requests, args.media_root)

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
                    pool.submit(_send_one, port, gen, req, i): i
                    for i, req in enumerate(requests)
                }
                for future in concurrent.futures.as_completed(futures):
                    r = future.result()
                    results[r["idx"]] = r
            wall_elapsed_s = time.monotonic() - wall_start

            _, health = get_json(port, '/health')
            scheduling = health.get('scheduling')
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=180)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            server_log.flush()
            server_log.seek(0)
            server_output = server_log.read()
            if process.returncode not in (0, None, -15):
                print(server_output)

    ok = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]
    ttfts = [r["ttft_ms"] for r in ok if r["ttft_ms"] is not None]
    totals = [r["total_ms"] for r in ok]
    comp_tokens = [
        r["completion_tokens"] for r in ok if r["completion_tokens"]
    ]
    total_gen_tokens = sum(comp_tokens) if comp_tokens else None

    correct, scored = _score_accuracy(results, requests)

    summary = {
        "performance": {
            "num_requests":
            len(requests),
            "num_success":
            len(ok),
            "num_failed":
            len(failed),
            "wall_clock_s":
            round(wall_elapsed_s, 3),
            "ttft_ms_mean":
            round(sum(ttfts) / len(ttfts), 1) if ttfts else None,
            "ttft_ms_max":
            round(max(ttfts), 1) if ttfts else None,
            "total_ms_mean":
            (round(sum(totals) / len(totals), 1) if totals else None),
            "total_completion_tokens":
            total_gen_tokens,
            "tokens_per_sec_aggregate":
            (round(total_gen_tokens /
                   wall_elapsed_s, 2) if total_gen_tokens else None),
            "scheduling":
            scheduling,
        },
        "accuracy":
        ({
            "overall_accuracy": round(correct / scored, 4) if scored else None,
            "scored": scored,
            "correct": correct,
        } if scored else None),
        "failures_sample": [r["error"] for r in failed[:5]],
    }

    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
    with open(args.output_file, "w") as f:
        json.dump(
            {
                **summary,
                "responses": [{
                    "output_text": r["output_text"]
                } for r in results],
            }, f)

    print('SERVER_DATASET_EVAL_SUMMARY: ' + json.dumps(summary))
    print('SERVER_DATASET_EVAL_PASSED')


if __name__ == '__main__':
    main()
