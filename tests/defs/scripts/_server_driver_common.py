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
"""Shared helpers for tests/defs/scripts/*_driver.py.

Launching the real `tensorrt-edgellm-serve` CLI as a subprocess, polling
it ready, and talking to its HTTP API is identical across every driver in
this directory; only the request payloads and response checks differ.
Not a test itself and never run directly -- each sibling driver is
invoked as a standalone script (`python3 <driver>.py --flag ...`, no
package context), so it imports this module via a `sys.path` insert of
its own directory rather than a package-relative import.
"""
import http.client
import json
import socket
import subprocess
import time


def free_port():
    """Bind an ephemeral port and release it for the server to claim."""
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


def request(port, path, *, payload=None, raw=None, method='POST', timeout=180):
    """One HTTP call to the server on `port`. Returns (status, headers
    dict with lower-cased keys, raw body bytes)."""
    body = raw
    if body is None and payload is not None:
        body = json.dumps(payload).encode()
    headers = {'content-type': 'application/json'} if body is not None else {}
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        return (response.status, {
            key.lower(): value
            for key, value in response.getheaders()
        }, response.read())
    finally:
        connection.close()


def get_json(port, path, timeout=60):
    """GET `path` and parse its body as JSON. Returns (status, parsed)."""
    status, _, body = request(port, path, method='GET', timeout=timeout)
    return status, json.loads(body)


def launch(command, log):
    return subprocess.Popen(command,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            text=True)


def stop(process, timeout=180):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def output_of(log):
    log.flush()
    log.seek(0)
    return log.read()


def wait_ready(process, port, server_log, deadline_s=7200):
    """Poll /health until it reports 200, the process exits, or
    deadline_s elapses. Returns the parsed health JSON; raises
    AssertionError with the server's captured output otherwise."""
    deadline = time.monotonic() + deadline_s
    while process.poll() is None and time.monotonic() < deadline:
        try:
            status, health = get_json(port, '/health')
            if status == 200:
                return health
        except OSError:
            pass
        time.sleep(0.25)
    raise AssertionError('server did not become ready:\n' +
                         output_of(server_log))
