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
"""Driver for TestHLAPI.test_http_server_lifecycle.

Launches the real `tensorrt-edgellm-serve` CLI as a subprocess and
exercises its OpenAI HTTP API: /health capabilities, /v1/models,
/v1/chat/completions (blocking + streaming, text/audio), /v1/audio/speech
and talker controls, and -- when context reuse is enabled -- that the
server actually reused cached context. Prints
`HTTP_SERVER_LIFECYCLE_PASSED` on success. Invoked by
test_server_pipeline.py, never imported.
"""
import argparse
import base64
import json
import math
import os
import re
import struct
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _server_driver_common import free_port, launch, output_of, request as _request, stop, wait_ready  # noqa: E402  isort:skip


def _check_speech(pcm, label, text):
    """*pcm*, 16-bit 24 kHz mono, must be audible, last at least 0.1 s per
    word of *text*, and end at EOS."""
    assert pcm and len(pcm) % 2 == 0, f'{label}: {len(pcm)} bytes of PCM16'
    samples = struct.unpack(f'<{len(pcm) // 2}h', pcm)
    rms = math.sqrt(sum(sample * sample for sample in samples) / len(samples))
    assert rms >= 100, f'{label} is silent: RMS {rms:.0f}'
    # Words, or CJK characters; any speaker takes at least 0.1 s on each.
    units = len(re.findall(r'[0-9A-Za-z]+|[぀-ヿ一-鿿]', text))
    seconds = len(samples) / 24000
    assert seconds >= 0.1 * units, \
        f'{label} lasts {seconds:.2f} s for {units} words: {text!r}'
    # A talker that misses EOS speaks to its 4096-frame cap or its KV cache,
    # about 320 s; one that says more than its text, as the model now and
    # then does, stops far short of half that.
    assert len(samples) < 2048 * 1920, \
        f'{label} lasts {seconds:.2f} s, past half the frame cap: ' \
        'the talker missed EOS'


def _speak(port, payload):
    status, headers, body = _request(port, '/v1/audio/speech', payload=payload)
    assert status == 200, body.decode(errors='replace')
    assert headers['content-type'].startswith('audio/pcm'), headers
    assert headers['x-sample-rate'] == '24000', headers
    return body


def _check_speech_endpoint(port, payload, label):
    _check_speech(_speak(port, payload), label, payload['input'])


def _check_talker_controls(port, voices):
    """Each talker control of /v1/audio/speech changes the speech, which a
    repeated request repeats."""
    # About 6 s to say: past a cap of 50 codec frames of 1920 samples.
    text = ('The quick brown fox jumps over the lazy dog, then runs across '
            'the field and into the forest before the sun goes down.')
    capped = {
        'input': text,
        'max_audio_length': 50,
        **({
            'voice': voices[0]
        } if voices else {}),
    }
    reference = _speak(port, capped)
    assert _speak(
        port,
        capped) == reference, 'a repeated speech request spoke differently'
    assert len(reference) // 2 <= 50 * 1920 < len(
        _speak(port, {
            **capped, 'max_audio_length': 4096
        })) // 2, 'max_audio_length did not cap the speech'
    controls = {
        'talker_temperature': 0.5,
        'talker_top_k': 1,
        'talker_top_p': 0.5,
        'repetition_penalty': 1.5,
    }
    if len(voices) > 1:
        controls['voice'] = voices[1]
    for name, value in controls.items():
        assert _speak(port, {
            **capped, name: value
        }) != reference, f'{name}={value} spoke what the defaults did'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--server-command-json', required=True)
    parser.add_argument('--spec-type', required=True)
    parser.add_argument('--context-reuse', action='store_true')
    parser.add_argument('--in-flight-batching', action='store_true')
    parser.add_argument('--max-batch-size', type=int, required=True)
    parser.add_argument('--speeches-json', required=True)
    parser.add_argument('--requests-json', required=True)
    args = parser.parse_args()

    port = free_port()
    command = json.loads(args.server_command_json) + ['--port', str(port)]
    speeches = json.loads(args.speeches_json)
    requests = json.loads(args.requests_json)

    with tempfile.TemporaryFile(mode='w+') as server_log:
        process = launch(command, server_log)
        try:
            health = wait_ready(process, port, server_log)

            assert health['status'] == 'healthy'
            assert health['capabilities'][
                'context_reuse'] is args.context_reuse
            assert health['capabilities']['speculative_decoding'] is \
                (args.spec_type != 'none')
            assert health['capabilities'][
                'speculative_method'] == args.spec_type
            assert health['capabilities']['in_flight_batching'] is \
                args.in_flight_batching, health
            # Under in-flight batching the overlap dimension is the engine
            # batch; the blocking path serves one sequence at a time.
            expected_seqs = (args.max_batch_size
                             if args.in_flight_batching else 1)
            assert health['capabilities']['max_num_seqs'] == expected_seqs, \
                health

            status, _, body = _request(port, '/v1/models', method='GET')
            models = json.loads(body)
            assert status == 200 and models['data'][0]['id']

            status, _, body = _request(port,
                                       '/v1/chat/completions',
                                       raw=b'{"messages":')
            assert status == 400
            assert json.loads(body)['error']['type'] == 'invalid_request_error'

            speaks = any('audio' in (payload.get('modalities') or ())
                         for payload in requests) or bool(speeches)
            voices = []
            if speaks:
                assert health['capabilities']['speech'] is True, health
                status, _, body = _request(port, '/v1/voices', method='GET')
                assert status == 200, body
                voices = [voice['id'] for voice in json.loads(body)['data']]
                for payload in speeches + [
                        payload.get('audio') or {} for payload in requests
                ]:
                    assert not payload.get(
                        'voice') or payload['voice'] in voices, (
                            payload['voice'], voices)
            for payload in speeches:
                _check_speech_endpoint(port, payload, 'speech')
            if speaks:
                _check_talker_controls(port, voices)
            if not health['capabilities']['chat']:
                status, _, body = _request(port,
                                           '/v1/chat/completions',
                                           payload={
                                               'messages': [{
                                                   'role': 'user',
                                                   'content': 'Hello'
                                               }]
                                           })
                assert status == 400, body

            for payload in requests:
                wants_audio = 'audio' in (payload.get('modalities') or ())
                if payload.get('stream'):
                    payload.setdefault('stream_options',
                                       {'include_usage': True})
                status, headers, body = _request(port,
                                                 '/v1/chat/completions',
                                                 payload=payload)
                assert status == 200, body.decode(errors='replace')
                if not payload.get('stream'):
                    result = json.loads(body)
                    choice = result['choices'][0]
                    assert (choice['message']['content']
                            or choice['message'].get('reasoning_content')
                            or (payload.get('stop')
                                and choice['finish_reason'] == 'stop'))
                    assert result['usage']['completion_tokens'] > 0
                    if wants_audio:
                        reply = choice['message']['content']
                        _check_speech(
                            base64.b64decode(
                                choice['message']['audio']['data']),
                            'chat speech', reply)
                        # The same text again, now given to speak.
                        _check_speech_endpoint(
                            port, {
                                'input': reply,
                                **{
                                    key: value
                                    for key, value in payload['audio'].items() if key != 'format'
                                }
                            }, 'given-text speech')
                    continue

                assert headers['content-type'].startswith('text/event-stream')
                frames = [
                    frame for frame in body.decode().split('\n\n') if frame
                ]
                assert frames[-1] == 'data: [DONE]'
                payloads = [
                    json.loads(frame.removeprefix('data: '))
                    for frame in frames[:-1]
                ]
                choices = [
                    item['choices'][0] for item in payloads
                    if item.get('choices')
                ]
                assert choices[0]['delta']['role'] == 'assistant'
                assert any(choice['delta'].get('content')
                           or choice['delta'].get('reasoning_content')
                           for choice in choices)
                assert any(choice.get('finish_reason') for choice in choices)
                usage = [
                    item['usage'] for item in payloads if item.get('usage')
                ]
                assert len(usage) == 1 and usage[0]['completion_tokens'] > 0
                if wants_audio:
                    texts = [
                        index for index, choice in enumerate(choices)
                        if choice['delta'].get('content')
                    ]
                    audios = [
                        index for index, choice in enumerate(choices)
                        if choice['delta'].get('audio')
                    ]
                    # A streamed reply is spoken while it is still being
                    # written.
                    assert audios and audios[0] < texts[-1], (audios, texts)
                    _check_speech(
                        b''.join(
                            base64.b64decode(choices[index]['delta']['audio']
                                             ['data'])
                            for index in audios), 'streamed chat speech',
                        ''.join(choices[index]['delta']['content']
                                for index in texts))

            # In-flight batching logs no per-request reuse line; its
            # cumulative counters are on /health.
            reused = []
            if args.in_flight_batching and args.context_reuse:
                status, _, body = _request(port, '/health', method='GET')
                assert status == 200
                reused = [json.loads(body)['context_cache']['reused_tokens']]
        finally:
            stop(process)
            server_output = output_of(server_log)
            print(server_output)
    if args.context_reuse:
        reused += [
            int(value) for value in re.findall(r'cumulative: reused=([0-9]+)',
                                               server_output)
        ]
        assert reused and max(reused) > 0, server_output[-4000:]
    print('HTTP_SERVER_LIFECYCLE_PASSED')


if __name__ == '__main__':
    main()
