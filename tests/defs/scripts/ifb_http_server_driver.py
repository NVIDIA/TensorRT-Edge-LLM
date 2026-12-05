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
"""Driver for TestHLAPI.test_ifb_http_server.

Launches the real `tensorrt-edgellm-serve` CLI as a subprocess with
in-flight-batching scheduling flags and verifies: /health reports the
scheduling policy and speculative method, concurrent requests all
complete, a priority -1 request starts at once in the reserved slot
while every other slot is busy and, in mixed mode, pauses the others
while it prefills, a priority below --min-request-priority gets HTTP
400, and an option the engine refuses stops the launch naming the flag.
Prints `IFB_HTTP_SERVER_PASSED` on success. Invoked by
test_server_pipeline.py, never imported.
"""
import argparse
import http.client
import json
import os
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _server_driver_common import free_port, launch, output_of, request, stop, wait_ready  # noqa: E402  isort:skip


def _stream(port, payload, record):
    """Streams one completion into record: when it was sent, its status,
    the time of its first and last chunk, its text and finish reason, or
    the error."""
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=600)
    record['sent'] = time.monotonic()
    try:
        connection.request('POST',
                           '/v1/completions',
                           body=json.dumps({
                               **payload, 'stream': True
                           }).encode(),
                           headers={'content-type': 'application/json'})
        response = connection.getresponse()
        record['status'] = response.status
        if response.status != 200:
            record['error'] = response.read().decode(errors='replace')
            return
        record['text'] = ''
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith('data: '):
                continue
            if line == 'data: [DONE]':
                break
            chunk = json.loads(line.removeprefix('data: '))
            if 'error' in chunk:
                record['error'] = chunk['error']
                break
            for choice in chunk.get('choices', []):
                if choice.get('text'):
                    record.setdefault('first', time.monotonic())
                    record['text'] += choice['text']
                if choice.get('finish_reason'):
                    record['finish_reason'] = choice['finish_reason']
    except Exception as error:
        record['error'] = repr(error)
    finally:
        record['done'] = time.monotonic()
        connection.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--server-command-json', required=True)
    parser.add_argument('--spec-type', required=True)
    parser.add_argument('--mode', required=True)
    parser.add_argument('--refused-args-json', required=True)
    parser.add_argument('--refused-message', required=True)
    args = parser.parse_args()

    command = json.loads(args.server_command_json)
    mixed = args.mode == 'mixed'
    port = free_port()

    with tempfile.TemporaryFile(mode='w+') as server_log:
        process = launch(command + ['--port', str(port)], server_log)
        try:
            health = wait_ready(process, port, server_log)

            assert health['status'] == 'healthy', health
            assert health['capabilities']['in_flight_batching'] is True, health
            assert health['capabilities']['max_num_seqs'] == 4, health
            assert health['capabilities']['speculative_decoding'] is \
                (args.spec_type != 'none'), health
            assert health['capabilities'][
                'speculative_method'] == args.spec_type, health
            expected_engine = dict(
                serving=True,
                unavailable_reason=None,
                scheduling_mode=args.mode,
                scheduling_mode_source='requested',
                scheduling_reason=None,
                execution='compact' if mixed else 'single-cohort',
                scheduling_policy='priority',
                preemption='pause' if mixed else 'none',
                max_num_tokens=1024 if mixed else 0,
                max_chunk_tokens=256 if mixed else 0,
                priority_reserved_slots=1,
                max_pause_steps=4 if mixed else 0,
                warnings=[])
            for key, expected in expected_engine.items():
                assert health['engine'][key] == expected, health['engine']
            if mixed:
                assert health['engine'][
                    'compact_unavailable_reason'] is None, health['engine']
            status, _, body = request(port, '/health/ready', method='GET')
            assert status == 200 and json.loads(
                body)['status'] == 'ready', body

            status, _, body = request(port,
                                      '/v1/completions',
                                      payload={
                                          'prompt': 'Hello',
                                          'priority': -2
                                      })
            assert status == 400, body
            assert json.loads(body)['error']['param'] == 'priority', body

            sampling = {'temperature': 0.0}
            story = 'Write a long story about a lighthouse keeper and the sea.'
            # Each runs to its own length, so one leaves while the others
            # decode.
            normal = [{
                'prompt': story,
                'max_tokens': tokens,
                'ignore_eos': True,
                **sampling
            } for tokens in (512, 640, 768)]
            records = [{} for _ in normal]
            threads = [
                threading.Thread(target=_stream, args=(port, payload, record))
                for payload, record in zip(normal, records)
            ]
            for thread in threads:
                thread.start()
            started = time.monotonic() + 300
            while (not all('first' in record or 'done' in record
                           for record in records)
                   and time.monotonic() < started):
                time.sleep(0.01)
            assert all('first' in record for record in records), records

            # Three residents leave one free slot, which the priority -1
            # request reserves: this 600-token prompt waits for a resident
            # to leave.
            waiting, urgent = {}, {}
            long_prompt = ' '.join(
                ['The tide rose over the rocks below the old lighthouse.'] *
                50)
            later = [
                threading.Thread(target=_stream,
                                 args=(port, {
                                     'prompt': long_prompt,
                                     'max_tokens': 32,
                                     **sampling
                                 }, waiting)),
                threading.Thread(target=_stream,
                                 args=(port, {
                                     'prompt':
                                     'What is the capital of France?',
                                     'max_tokens': 16,
                                     'priority': -1,
                                     **sampling
                                 }, urgent)),
            ]
            later[0].start()
            time.sleep(0.2)
            later[1].start()
            for thread in threads + later:
                thread.join(timeout=900)

            for record in records + [waiting, urgent]:
                assert record.get(
                    'status') == 200 and not record.get('error'), record
                assert record['text'].strip() and record.get(
                    'finish_reason'), record
            assert all(record['finish_reason'] == 'length'
                       for record in records), records
            first_departure = min(record['done'] for record in records)
            print('urgent: sent %.3f s, first token %.3f s, waiting request '
                  'first token %.3f s, after the first running request left '
                  'at %.3f s' %
                  tuple(t - records[0]['sent']
                        for t in (urgent['sent'], urgent['first'],
                                  waiting['first'], first_departure)))
            assert urgent['sent'] < first_departure, (
                'a running request finished before the others were sent; '
                'raise its max_tokens')
            assert urgent['first'] < first_departure, (
                'the priority -1 request waited for a running request to '
                'leave')
            assert waiting['first'] > first_departure, (
                'a priority 0 request took the reserved slot')

            status, _, body = request(port, '/health', method='GET')
            scheduling = json.loads(body)['scheduling']
            if mixed:
                assert scheduling['paused_resident_steps'] >= 1, scheduling
                assert scheduling['mixed_steps'] >= 1, scheduling
                assert scheduling['partial_prompt_chunks'] >= 1, scheduling
            else:
                assert scheduling['paused_resident_steps'] == 0, scheduling
                assert scheduling['mixed_steps'] == 0, scheduling
                assert scheduling['prompt_steps'] >= 1, scheduling
                assert scheduling['decode_steps'] >= 1, scheduling
            assert scheduling['admitted_mid_flight'] >= 1, scheduling
            assert scheduling['completed'] >= 5 and scheduling[
                'failed'] == 0, scheduling
        finally:
            stop(process)
            print(output_of(server_log))

    # An invalid engine scheduling option fails the launch naming the flag.
    refused_args = json.loads(args.refused_args_json)
    with tempfile.TemporaryFile(mode='w+') as refused_log:
        refused = launch(command + ['--port', str(free_port())] + refused_args,
                         refused_log)
        try:
            refused.wait(timeout=1800)
        finally:
            stop(refused)
        output = output_of(refused_log)
        assert refused.returncode != 0, output
        assert 'invalid server configuration:' in output, output
        assert args.refused_message in output, output
    print('IFB_HTTP_SERVER_PASSED')


if __name__ == '__main__':
    main()
