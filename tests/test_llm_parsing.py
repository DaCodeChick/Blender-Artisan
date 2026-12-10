"""Tests for LLM response parsing, JSON recovery, and config."""

import pytest

from blender_artisan.core.errors import LLMResponseError
from blender_artisan.llm.config import LLMConfig
from blender_artisan.llm.parsing import (Completion, build_tool_result_message,
                                         parse_chat_response)


def resp(message: dict, finish="tool_calls"):
    return {"choices": [{"message": message, "finish_reason": finish}], "usage": {}}


def test_native_tool_calls():
    r = resp({"content": None, "tool_calls": [{
        "id": "c1", "type": "function",
        "function": {"name": "execute",
                     "arguments": '{"operation": "mesh.measure", "parameters": {"object": "Blob"}}'},
    }]})
    c = parse_chat_response(r, LLMConfig())
    assert not c.recovered
    assert len(c.tool_calls) == 1
    assert c.tool_calls[0].name == "execute"
    assert c.tool_calls[0].arguments["operation"] == "mesh.measure"


def test_json_in_content_recovered():
    r = resp({"content": '{"tool": "discover", "arguments": {"query": "deform"}}'},
             finish="stop")
    c = parse_chat_response(r, LLMConfig())
    assert c.recovered
    assert c.tool_calls[0].name == "discover"
    assert c.tool_calls[0].arguments == {"query": "deform"}
    assert c.content is None  # json blob stripped from visible content


def test_json_in_markdown_fence_recovered():
    r = resp({"content": 'Sure!\n```json\n{"name": "inspect", "parameters": {"target": "Blob"}}\n```'},
             finish="stop")
    c = parse_chat_response(r, LLMConfig())
    assert c.recovered
    assert c.tool_calls[0].name == "inspect"
    assert c.tool_calls[0].arguments["target"] == "Blob"


def test_trailing_comma_tolerance():
    r = resp({"content": '{"tool": "execute", "arguments": {"operation": "x", }}'},
             finish="stop")
    c = parse_chat_response(r, LLMConfig())
    assert c.recovered
    assert c.tool_calls[0].arguments == {"operation": "x"}


def test_operation_parameters_shape():
    r = resp({"content": '{"operation": "mesh.create_organic", "parameters": {"seed": 3}}'},
             finish="stop")
    c = parse_chat_response(r, LLMConfig())
    assert c.tool_calls[0].name == "mesh.create_organic"
    assert c.tool_calls[0].arguments == {"seed": 3}


def test_unrecoverable_content_is_plain_text():
    r = resp({"content": "I think we should build a blob first."}, finish="stop")
    c = parse_chat_response(r, LLMConfig())
    assert not c.tool_calls
    assert c.content == "I think we should build a blob first."


def test_malformed_response_raises():
    with pytest.raises(LLMResponseError):
        parse_chat_response({"nope": True}, LLMConfig())


def test_content_parts_list():
    r = resp({"content": [{"type": "text", "text": "hello "}, {"type": "text", "text": "world"}]})
    c = parse_chat_response(r, LLMConfig())
    assert c.content == "hello world"


def test_tool_result_message_with_images():
    msg = build_tool_result_message("c1", {"ok": True}, ["data:image/png;base64,AAA"])
    assert msg["role"] == "tool"
    assert isinstance(msg["content"], list)
    assert msg["content"][1]["type"] == "image_url"


def test_config_chat_url_and_secrets():
    cfg = LLMConfig(base_url="http://localhost:1234", model="m")
    assert cfg.chat_url == "http://localhost:1234/v1/chat/completions"
    cfg2 = LLMConfig(base_url="http://x/v1/chat/completions")
    assert cfg2.chat_url == "http://x/v1/chat/completions"
    public = LLMConfig(api_key="***").to_public_dict()
    assert "api_key" not in public


def test_config_rejects_bad_url():
    with pytest.raises(ValueError):
        LLMConfig(base_url="localhost:1234")