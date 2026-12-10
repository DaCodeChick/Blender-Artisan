"""Streaming parser + accumulator + BackgroundLLM streaming contract.

Pure python: SSE framing, fragmented tool calls, reasoning fields,
cancellation, and honest reasoning-availability tracking.
"""

import json
import threading
import time

import pytest

from blender_artisan.llm.client import BackgroundLLM, ChatRequest
from blender_artisan.llm.parsing import Completion
from blender_artisan.llm.streaming import (SSELineParser, StreamAccumulator,
                                           StreamCancelled,
                                           stream_chat_chunks)


# -- SSE framing ---------------------------------------------------------------

def test_sse_parser_splits_frames_across_chunk_boundaries():
    parser = SSELineParser()
    # payloads are single-line JSON (as json.dumps produces); fragmentation
    # happens mid-line across chunk boundaries
    stream = 'data: {"a": 1}\n\ndata: {"b": 2}\n\ndata: [DONE]\n\n'
    payloads = []
    for ch in stream:
        payloads.extend(parser.feed(ch))
    assert payloads == ['{"a": 1}', '{"b": 2}']
    assert parser.done


def test_sse_parser_ignores_comments_and_non_data():
    parser = SSELineParser()
    out = parser.feed(": keep-alive\n\nevent: ping\nid: 3\ndata: {\"x\": 1}\n\n")
    assert out == ['{"x": 1}']


def test_sse_chunks_skip_malformed_json_but_keep_streaming():
    class FakeResp:
        def __init__(self, data):
            self._data = data

        def read(self, n):
            chunk, self._data = self._data[:n], self._data[n:]
            return chunk

    body = (b'data: {broken\n\n'
            b'data: {"choices": []}\n\n'
            b'data: [DONE]\n\n')
    payloads = list(stream_chat_chunks(FakeResp(body), None))
    assert payloads == [{"choices": []}]


# -- accumulator ---------------------------------------------------------------

def _chunk(delta, finish=None, usage=None):
    return {"choices": [{"delta": delta, "finish_reason": finish}],
            "usage": usage or {}}


def test_accumulator_content_and_usage():
    acc = StreamAccumulator()
    events = acc.feed(_chunk({"content": "Hel"}, usage={"total_tokens": 9}))
    events += acc.feed(_chunk({"content": "lo"}, finish="stop"))
    kinds = [e["type"] for e in events]
    assert "usage" in kinds
    comp = acc.finalize()
    assert comp.content == "Hello"
    assert comp.finish_reason == "stop"
    assert comp.usage["total_tokens"] == 9


def test_accumulator_reasoning_fields_all_providers():
    acc = StreamAccumulator()
    acc.feed(_chunk({"reasoning_content": "thinking "}))
    acc.feed(_chunk({"reasoning": "more"}))
    acc.feed(_chunk({"reasoning_summary": [{"type": "summary_text",
                                            "text": "!"}]}))
    comp = acc.finalize()
    assert comp.reasoning == "thinking more!"
    assert acc.saw_reasoning


def test_accumulator_no_reasoning_stays_none():
    acc = StreamAccumulator()
    acc.feed(_chunk({"content": "hi"}))
    assert acc.finalize().reasoning is None
    assert not acc.saw_reasoning


def test_accumulator_fragmented_tool_calls():
    """Tool call split across many deltas by index — the hard case."""
    acc = StreamAccumulator()
    acc.feed(_chunk({"tool_calls": [
        {"index": 0, "id": "call_abc",
         "function": {"name": "exe", "arguments": ""}}]}))
    for frag in ['{"opera', "tion\": \"mesh.", 'create_organic\", ',
                 '"parameters\": {\"name\"', ': \"Blob\"}}']:
        acc.feed(_chunk({"tool_calls": [
            {"index": 0, "function": {"arguments": frag}}]}))
    acc.feed(_chunk({"tool_calls": [
        {"index": 1, "id": "call_def",
         "function": {"name": "finish",
                      "arguments": "{\"success\": true}"}}]}))
    acc.feed(_chunk({}, finish="tool_calls"))
    comp = acc.finalize()
    assert len(comp.tool_calls) == 2
    first, second = comp.tool_calls
    assert first.id == "call_abc" and first.name == "exe"
    assert first.arguments == {"operation": "mesh.create_organic",
                               "parameters": {"name": "Blob"}}
    assert second.name == "finish" and second.arguments["success"] is True


def test_accumulator_malformed_tool_args_do_not_crash():
    acc = StreamAccumulator()
    acc.feed(_chunk({"tool_calls": [
        {"index": 0, "id": "x", "function": {"name": "t",
                                             "arguments": "{not json"}}]}))
    comp = acc.finalize()
    assert comp.tool_calls[0].arguments == {}


def test_accumulator_tolerates_non_dict_payloads():
    acc = StreamAccumulator()
    assert acc.feed("not a dict") == []
    assert acc.feed({"choices": "wrong"}) == []


# -- BackgroundLLM streaming + cancellation ------------------------------------

class FakeStreamClient:
    def __init__(self, mode="done", delay=0.02):
        self.mode = mode
        self.delay = delay
        self.calls = 0

        class Cfg:
            supports_streaming = True
        self.config = Cfg()

    def chat_stream(self, request, on_event=None, cancel_event=None):
        self.calls += 1
        acc = StreamAccumulator()
        for i in range(5):
            if cancel_event is not None and cancel_event.is_set():
                raise StreamCancelled()
            time.sleep(self.delay)
            events = acc.feed(_chunk({"content": f"tok{i} "}))
            for e in events:
                if on_event:
                    on_event(e)
        return acc.finalize()


def _wait_for(bg, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        result = bg.poll()
        if result is not None:
            return result
        time.sleep(0.02)
    raise AssertionError("BackgroundLLM never finished")


def test_background_llm_streaming_deltas_reachable_thread_safely():
    bg = BackgroundLLM(FakeStreamClient())
    bg.submit(ChatRequest(messages=[]))
    collected = []
    deadline = time.time() + 3
    while time.time() < deadline:
        collected.extend(bg.poll_events())
        result = bg.poll()
        if result is not None:
            break
        time.sleep(0.01)
    assert result["status"] == "done"
    assert result["completion"].content == "tok0 tok1 tok2 tok3 tok4 "
    texts = [e["text"] for e in collected if e["type"] == "content"]
    assert texts == ["tok0 ", "tok1 ", "tok2 ", "tok3 ", "tok4 "]
    assert bg.saw_reasoning is False
    bg.shutdown()


def test_background_llm_cancel_during_streaming():
    bg = BackgroundLLM(FakeStreamClient(delay=0.05))
    bg.submit(ChatRequest(messages=[]))
    time.sleep(0.08)  # let a couple of deltas arrive
    bg.cancel()
    result = _wait_for(bg)
    assert result["status"] == "cancelled"
    # partial deltas may exist but must never become a completion
    bg.shutdown()