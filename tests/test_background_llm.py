"""BackgroundLLM: threaded, non-blocking submit/poll/cancel contract."""

import threading
import time

from blender_artisan.llm.client import BackgroundLLM, ChatRequest
from blender_artisan.llm.parsing import Completion


class FakeClient:
    def __init__(self, delay=0.0, exc=None):
        self.delay = delay
        self.exc = exc
        self.calls = 0

    def chat(self, request):
        self.calls += 1
        time.sleep(self.delay)
        if self.exc:
            raise self.exc
        return Completion(content="ok")


def test_submit_poll_nonblocking():
    client = FakeClient(delay=0.2)
    bg = BackgroundLLM(client)
    bg.submit(ChatRequest(messages=[]))
    assert bg.busy
    # main thread is free while inference runs
    time.sleep(0.02)
    assert bg.poll() is None
    deadline = time.time() + 3
    while time.time() < deadline:
        result = bg.poll()
        if result is not None:
            break
        time.sleep(0.02)
    assert result["status"] == "done"
    assert result["completion"].content == "ok"
    assert not bg.busy
    bg.shutdown()


def test_error_normalized():
    from blender_artisan.core.errors import LLMTransportError
    bg = BackgroundLLM(FakeClient(exc=LLMTransportError("boom")))
    bg.submit(ChatRequest(messages=[]))
    deadline = time.time() + 3
    while time.time() < deadline:
        result = bg.poll()
        if result is not None:
            break
        time.sleep(0.02)
    assert result["status"] == "error"
    assert result["error"]["code"] == "E_LLM_TRANSPORT"
    bg.shutdown()


def test_cancel():
    bg = BackgroundLLM(FakeClient(delay=0.5))
    bg.submit(ChatRequest(messages=[]))
    bg.cancel()
    deadline = time.time() + 3
    while time.time() < deadline:
        result = bg.poll()
        if result is not None:
            break
        time.sleep(0.02)
    assert result["status"] == "cancelled"
    bg.shutdown()


def test_submit_while_busy_rejected():
    bg = BackgroundLLM(FakeClient(delay=0.3))
    bg.submit(ChatRequest(messages=[]))
    try:
        bg.submit(ChatRequest(messages=[]))
        assert False, "should reject concurrent submit"
    except Exception:
        pass
    bg.shutdown()