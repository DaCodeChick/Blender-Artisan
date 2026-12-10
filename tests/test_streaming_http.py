"""Streaming against a real HTTP server speaking real SSE.

This validates the full transport path (urllib → socket → SSE framing →
accumulator) against an actual HTTP endpoint. The model behind it is a
scripted fake — this proves wire-format compatibility, NOT that any
particular real-world model works; that claim is never made here.
"""

import http.server
import json
import threading
import time

import pytest

from blender_artisan.llm.client import BackgroundLLM, ChatRequest, LLMClient
from blender_artisan.llm.config import LLMConfig


class SSEEndpoint(http.server.BaseHTTPRequestHandler):
    received = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        SSEEndpoint.received.append((self.path, body, dict(self.headers)))
        if not body.get("stream"):
            self.send_response(400)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def send(payload):
            self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
            self.wfile.flush()

        # reasoning first (DeepSeek-style field), then fragmented content,
        # then a fragmented tool call, then usage + DONE
        send({"choices": [{"delta": {"reasoning_content": "weigh options"}}]})
        time.sleep(0.01)
        send({"choices": [{"delta": {"content": "Building the "}}]})
        time.sleep(0.01)
        send({"choices": [{"delta": {"content": "creature…"}}]})
        send({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "c1",
             "function": {"name": "execute", "arguments": "{\"oper"}}]}}]})
        time.sleep(0.01)
        send({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"arguments":
                                      "ation\": \"mesh.c"}}]}}]})
        send({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"arguments":
                                      "reate_organic\"}"}}]}}],
              "finish_reason": "tool_calls"})
        if body.get("stream_options", {}).get("include_usage"):
            send({"choices": [], "usage": {"total_tokens": 42}})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


@pytest.fixture()
def server():
    SSEEndpoint.received = []
    httpd = http.server.HTTPServer(("127.0.0.1", 0), SSEEndpoint)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()


def make_config(url, **kw):
    return LLMConfig(base_url=url, model="fake-model", request_timeout_s=10.0,
                     max_retries=0, **kw)


def test_chat_stream_end_to_end_over_http(server):
    client = LLMClient(make_config(server))
    events = []
    completion = client.chat_stream(
        ChatRequest(messages=[{"role": "user", "content": "go"}]),
        on_event=events.append)
    assert completion.content == "Building the creature…"
    assert completion.reasoning == "weigh options"
    assert len(completion.tool_calls) == 1
    assert completion.tool_calls[0].name == "execute"
    assert completion.tool_calls[0].arguments == {
        "operation": "mesh.create_organic"}
    kinds = [e["type"] for e in events]
    assert "reasoning" in kinds and "content" in kinds and "tool_call" in kinds
    # the wire request really was a streaming one
    path, body, headers = SSEEndpoint.received[0]
    assert body["stream"] is True
    assert "stream_options" not in body  # off by default (strict endpoints)


def test_stream_include_usage_option(server):
    client = LLMClient(make_config(server, stream_include_usage=True))
    events = []
    completion = client.chat_stream(
        ChatRequest(messages=[]), on_event=events.append)
    assert completion.usage.get("total_tokens") == 42
    _, body, _ = SSEEndpoint.received[0]
    assert body["stream_options"] == {"include_usage": True}


def test_cancel_midstream_over_http(server):
    client = LLMClient(make_config(server))
    cancel = threading.Event()
    events = []

    def watch(ev):
        events.append(ev)
        if ev["type"] == "content":
            cancel.set()

    from blender_artisan.llm.streaming import StreamCancelled
    with pytest.raises(StreamCancelled):
        client.chat_stream(ChatRequest(messages=[]), on_event=watch,
                           cancel_event=cancel)


def test_background_llm_stream_over_http(server):
    bg = BackgroundLLM(LLMClient(make_config(server)))
    bg.submit(ChatRequest(messages=[{"role": "user", "content": "go"}]))
    seen = []
    deadline = time.time() + 10
    while time.time() < deadline:
        seen.extend(bg.poll_events())
        result = bg.poll()
        if result is not None:
            break
        time.sleep(0.02)
    assert result["status"] == "done"
    assert result["completion"].content == "Building the creature…"
    assert bg.saw_reasoning is True
    assert any(e["type"] == "content" for e in seen)
    bg.shutdown()