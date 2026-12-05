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

import json

import pytest

from tensorrt_edgellm.server.parsing.tool_calling import (
    ParsedAssistantOutput, parse_assistant_output, stream_assistant_output,
    validate_tool_request)


def _tools():
    return [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string"
                    }
                },
            },
        },
    }]


def _config(tool_choice="auto", parallel=True):
    return validate_tool_request(
        [{
            "role": "user",
            "content": "Weather?"
        }],
        _tools(),
        tool_choice,
        parallel,
    )


def test_validates_tool_request():
    messages = [{
        "role":
        "assistant",
        "content":
        None,
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": '{"city":"Paris"}',
            },
        }],
    }, {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": {
            "temperature": 22
        },
    }]
    config = validate_tool_request(messages, _tools(), "required", False)
    assert config.tool_choice == "required"
    assert not config.parallel_tool_calls

    with pytest.raises(ValueError, match="Unknown forced tool name"):
        validate_tool_request(messages, _tools(), {
            "type": "function",
            "function": {
                "name": "missing"
            },
        })
    with pytest.raises(ValueError, match="Dangling tool_call_id"):
        validate_tool_request([{
            "role": "tool",
            "tool_call_id": "missing",
            "content": "42",
        }])


def test_parses_reasoning_and_multiple_tool_calls(tmp_path):
    text = (
        "<think>plan</think>Before"
        "<function=get_weather><parameter=city>Paris</parameter></function>"
        '<tool_call>{"name":"get_weather","arguments":{"city":"Tokyo"}}'
        "</tool_call>After")
    parsed = parse_assistant_output(text,
                                    _config(),
                                    str(tmp_path),
                                    reasoning_parser="qwen3")
    assert parsed.reasoning == "plan"
    assert parsed.content == "BeforeAfter"
    assert [json.loads(call.arguments)["city"]
            for call in parsed.tool_calls] == ["Paris", "Tokyo"]


def test_normal_output_is_content_without_reasoning_parser(tmp_path):
    parsed = parse_assistant_output("ordinary answer", _config("none"),
                                    str(tmp_path))
    assert parsed.content == "ordinary answer"
    assert parsed.reasoning == ""


def test_filters_forced_tool(tmp_path):
    text = '<tool_call>{"name":"other","arguments":{}}</tool_call>'
    parsed = parse_assistant_output(
        text,
        _config({
            "type": "function",
            "function": {
                "name": "get_weather"
            },
        }),
        str(tmp_path),
    )
    assert parsed.tool_calls == []
    assert parsed.content == text


@pytest.mark.parametrize("reasoning,implicit", [
    ("<think>plan</think>", None),
    ("plan</think>", True),
    ("", None),
])
def test_streams_content_reasoning_and_tools_across_chunk_boundaries(
        tmp_path, reasoning, implicit):
    """Reasoning splits with or without its opening tag when enabled; by
    default, untagged output with tools stays content."""
    parser = stream_assistant_output(_config(),
                                     str(tmp_path),
                                     reasoning_parser="qwen3",
                                     allow_implicit_reasoning=implicit)
    events = []
    for chunk in (
            reasoning[:3],
            reasoning[3:-1],
            reasoning[-1:] + "Before<tool_",
            'call>{"name":"get_weather","arguments":{"city":',
            '"Paris"}}</tool_call>After',
    ):
        events.extend(parser.feed(chunk))
    events.extend(parser.flush())

    assert "".join(
        event["text"] for event in events
        if event["type"] == "reasoning") == ("plan" if reasoning else "")
    assert "".join(event["text"] for event in events
                   if event["type"] == "content") == "BeforeAfter"
    calls = [
        event["tool_call"] for event in events if event["type"] == "tool_call"
    ]
    assert len(calls) == 1
    assert calls[0].name == "get_weather"
    assert json.loads(calls[0].arguments) == {"city": "Paris"}


def test_stream_parser_flushes_untagged_provider_format(tmp_path):
    parser = stream_assistant_output(_config(), str(tmp_path))
    events = list(parser.feed('get_weather(city="Paris")'))
    events.extend(parser.flush())

    assert len(events) == 1
    assert events[0]["type"] == "tool_call"
    assert json.loads(events[0]["tool_call"].arguments) == {"city": "Paris"}


def test_parses_muse_glimmer_atem_tool_call(tmp_path):
    text = ("<atem:function_calls>\n"
            '<atem:invoke name="get_weather">\n'
            '<atem:parameter name="city">Paris</atem:parameter>\n'
            "</atem:invoke>\n</atem:function_calls>")
    parsed = parse_assistant_output(text, _config(), str(tmp_path))
    assert parsed.content == ""
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].name == "get_weather"
    assert json.loads(parsed.tool_calls[0].arguments) == {"city": "Paris"}


def test_streams_muse_glimmer_atem_tool_call(tmp_path):
    parser = stream_assistant_output(_config(), str(tmp_path))
    events = []
    for chunk in (
            "<atem:function_",
            'calls>\n<atem:invoke name="get_weather">\n',
            '<atem:parameter name="city">Par',
            "is</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
    ):
        events.extend(parser.feed(chunk))
    events.extend(parser.flush())
    calls = [
        event["tool_call"] for event in events if event["type"] == "tool_call"
    ]
    assert len(calls) == 1
    assert calls[0].name == "get_weather"
    assert json.loads(calls[0].arguments) == {"city": "Paris"}


def test_lfm2_pythonic_tool_calls(tmp_path):
    """LFM call lists preserve function order and convert literals to JSON."""
    text = (
        '<|tool_call_start|>[get_weather(city="Paris", '
        'options=[true, null]), get_weather(city="Tokyo")]<|tool_call_end|>')
    parsed = parse_assistant_output(text, _config(), str(tmp_path))
    assert parsed.content == ""
    assert [(call.name, json.loads(call.arguments))
            for call in parsed.tool_calls] == [
                ("get_weather", {
                    "city": "Paris",
                    "options": [True, None]
                }),
                ("get_weather", {
                    "city": "Tokyo"
                }),
            ]


@pytest.mark.parametrize("body", [
    '[get_weather(city="Paris")',
    '[unknown(city="Paris")]',
    '[get_weather(city=run_command())]',
])
def test_lfm2_invalid_calls_remain_text(tmp_path, body):
    """Incomplete, unknown, or executable calls remain ordinary text."""
    text = f"<|tool_call_start|>{body}<|tool_call_end|>"
    parsed = parse_assistant_output(text, _config(), str(tmp_path))
    assert parsed.malformed and not parsed.tool_calls
    assert parsed.content == text


def test_lfm2_history_uses_object_arguments_without_mutating_openai_history(
        tmp_path):
    """Provider replay decodes JSON arguments while preserving the caller's history."""
    from tensorrt_edgellm.server.parsing import tool_calling

    (tmp_path / "config.json").write_text('{"model_type":"lfm2"}')
    function = {"name": "get_weather", "arguments": '{"city":"Paris"}'}
    history = [{
        "role":
        "assistant",
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": function
        }]
    }]
    normalized = tool_calling.normalize_tool_history(history, str(tmp_path))
    assert normalized[0]["tool_calls"][0]["function"]["arguments"] == {
        "city": "Paris"
    }
    assert function["arguments"] == '{"city":"Paris"}'
    (tmp_path / "config.json").write_text('{"model_type":"qwen3"}')
    assert tool_calling.normalize_tool_history(history,
                                               str(tmp_path)) == history


def test_lfm2_reasoning_detection_preserves_nonreasoning_templates(tmp_path):
    """Only LFM templates opening reasoning split implicit reasoning from answers."""
    from tensorrt_edgellm.server.parsing import reasoning

    (tmp_path / "config.json").write_text('{"model_type":"lfm2"}')
    path = tmp_path / "tokenizer_config.json"
    path.write_text(
        json.dumps(
            {"chat_template": '{{ "<|im_start|>assistant\\n<think>" }}'}))
    parser = reasoning.REASONING_PARSERS.resolve("auto", str(tmp_path))
    assert parser.always_enabled
    assert parser.extract("Work.</think>42") == ("Work.", "42")
    (tmp_path /
     "chat_template.jinja").write_text('{{ "<|im_start|>assistant\\n" }}')
    assert reasoning.REASONING_PARSERS.resolve("auto", str(tmp_path)) is None

    (tmp_path / "config.json").write_text('{"model_type":"qwen3"}')
    parser = reasoning.REASONING_PARSERS.resolve("auto", str(tmp_path))
    assert parser is not None and not parser.always_enabled


@pytest.mark.parametrize("stream", [False, True])
def test_lfm3_auto_reasoning_and_xml_tools(tmp_path, stream):
    """LFM3 auto parsing separates reasoning and XML tools across chunk boundaries."""
    (tmp_path / "config.json").write_text('{"model_type":"lfm3"}')
    text = ("<think>plan</think>Before<tool_call>\n"
            "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
            "</function>\n</tool_call>After")
    if stream:
        parser = stream_assistant_output(_config(),
                                         str(tmp_path),
                                         reasoning_parser="auto")
        events = []
        for character in text:
            events.extend(parser.feed(character))
        events.extend(parser.flush())
        parsed = ParsedAssistantOutput(events)
    else:
        parsed = parse_assistant_output(text,
                                        _config(),
                                        str(tmp_path),
                                        reasoning_parser="auto")
    assert (parsed.reasoning, parsed.content) == ("plan", "BeforeAfter")
    assert [(call.name, json.loads(call.arguments))
            for call in parsed.tool_calls] == [("get_weather", {
                "city": "Paris"
            })]
