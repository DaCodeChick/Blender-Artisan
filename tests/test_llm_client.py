"""LLMClient integration tests against a local fake OpenAI-compatible server.

No external services: http.server on localhost. Covers request shape,
tool payload gating by capability flags, retry on 5xx, transport errors,
and /models probe.
"""

import json
import threading
import http.server

import pytest

from blender_artisan.core.errors import LLMTransportError
from blender_artisan.llm.client import ChatRequest, LLMClient
from blender_artisan.llm.config import LLMConfig


class FakeEndpoint(http.server.BaseHTTPRequestHandler):
    responses = []  # list of (status, body) consumed in order
    received = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        FakeEndpoint.received.append((self.path, body, dict(self.headers)))
        status, payload = FakeEndpoint.responses.pop(0) if FakeEndpoint.responses else (
            200, self._completion("fallback"))
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.endswith("/models"):
            body = json.dumps({"data": [{"id": "local-model-1"}, {"id": "vision-model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    @staticmethod
    def _completion(text="hi"):
        return {"choices": [{"message": {"content": text, "tool_calls": None},
                             "finish_reason": "stop"}], "usage": {}}


@pytest.fixture()
def server():
    FakeEndpoint.responses = []
    FakeEndpoint.received = []
    httpd = http.server.HTTPServer(("127.0.0.1", 0), FakeEndpoint)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()


def make_config(url):
    return LLMConfig(base_url=url, model="local-model-1", request_timeout_s=5.0,
                     max_retries=0)


def test_chat_roundtrip(server):
    FakeEndpoint.responses.append((200, FakeEndpoint._completion("hello")))
    client = LLMClient(make_config(server))
    completion = client.chat(ChatRequest(messages=[{"role": "user", "content": "hi"}]))
    assert completion.content == "hello"
    path, body, headers = FakeEndpoint.received[0]
    assert path == "/v1/chat/completions"
    assert body["model"] == "local-model-1"
    assert body["stream"] is False
    assert "Authorization" not in headers  # no key configured


def test_tools_payload_only_when_supported(server):
    from blender_artisan.agent.tools import ALL_TOOLS
    req = ChatRequest(messages=[{"role": "user", "content": "go"}], tools=ALL_TOOLS)

    # tools supported
    FakeEndpoint.responses.append((200, FakeEndpoint._completion()))
    LLMClient(make_config(server)).chat(req)
    _, body, _ = FakeEndpoint.received[-1]
    assert len(body["tools"]) == 7

    # tools NOT supported -> honest degradation via JSON instructions
    FakeEndpoint.responses.append((200, FakeEndpoint._completion()))
    cfg = make_config(server)
    cfg.supports_tools = False
    LLMClient(cfg).chat(req)
    _, body2, _ = FakeEndpoint.received[-1]
    assert "tools" not in body2
    assert any("tool" in str(m.get("content", "")).lower()
               for m in body2["messages"])


def test_api_key_header(server):
    FakeEndpoint.responses.append((200, FakeEndpoint._completion()))
    cfg = make_config(server)
    cfg.api_key = "***"
    LLMClient(cfg).chat(ChatRequest(messages=[{"role": "user", "content": "x"}]))
    _, _, headers = FakeEndpoint.received[-1]
    assert headers["Authorization"] == "Bearer ***"


def test_retry_on_5xx(server):
    FakeEndpoint.responses.append((503, {"error": "busy"}))
    FakeEndpoint.responses.append((200, FakeEndpoint._completion("recovered")))
    cfg = make_config(server)
    cfg.max_retries = 1
    client = LLMClient(cfg)
    import time
    # speed up backoff for tests
    orig_sleep = __import__("time").sleep
    __import__("time").sleep = lambda s: None
    try:
        completion = client.chat(ChatRequest(messages=[{"role": "user", "content": "x"}]))
    finally:
        __import__("time").sleep = orig_sleep
    assert completion.content == "recovered"


def test_transport_error_when_unreachable():
    cfg = LLMConfig(base_url="http://127.0.0.1:1/v1", model="m",
                    request_timeout_s=2.0, max_retries=0)
    client = LLMClient(cfg)
    with pytest.raises(LLMTransportError):
        client.chat(ChatRequest(messages=[{"role": "user", "content": "x"}]))


def test_probe(server):
    client = LLMClient(make_config(server))
    info = client.probe()
    assert info["reachable"] is True
    assert "local-model-1" in info["models"]