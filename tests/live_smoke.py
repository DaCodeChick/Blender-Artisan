"""Milestone-3 live inference smoke test (MUST be invoked explicitly).

This test is deliberately kept OUT of every normal suite: when the local
inference server is unavailable it reports SKIPPED (exit 0, clearly
labelled) and never fails a regular test run.

Behavior (bounded, no blind retries, no server restarts):

1. Probe ``https://localhost:8000`` then ``http://localhost:8000`` for
   ``/v1/models`` — HTTPS is tried but never assumed.
2. Discover served model ids from the endpoint response; never hardcode
   one. The advertised ``model_type`` is recorded (capability-respecting:
   the smoke is text-only, so a vision model is exercised for text only
   and the advertised type is reported, not silently upgraded).
3. Streaming chat completion through the production LLM client with
   time-to-first-token instrumentation.
4. One small agent interaction through ``AgentSession``: the model may
   call the harmless ``discover`` tool once (stub executor, no bpy), then
   must finish with a single word.

Exit codes: 0 = RUN and passed, or SKIPPED (server unavailable);
1 = reachable but failed.
"""

import json
import os
import sys
import tempfile
import time
import urllib.request

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from blender_artisan.llm.config import LLMConfig  # noqa: E402
from blender_artisan.llm.client import LLMClient, ChatRequest, BackgroundLLM  # noqa: E402
from blender_artisan.agent.session import (  # noqa: E402
    AgentSession, SessionState, TERMINAL_STATES)
from blender_artisan.core.project import ProjectState  # noqa: E402

HOST = "localhost"
PORT = 8000
CONNECT_TIMEOUT = 5.0
REQUEST_TIMEOUT = 60.0

REPORT = {"test": "live_smoke", "status": "NOT_RUN"}


def probe_scheme(scheme: str) -> dict:
    cfg = LLMConfig(base_url=f"{scheme}://{HOST}:{PORT}/v1",
                    connect_timeout_s=CONNECT_TIMEOUT,
                    request_timeout_s=REQUEST_TIMEOUT)
    return LLMClient(cfg).probe()


def fetch_models_raw(scheme: str) -> list:
    url = f"{scheme}://{HOST}:{PORT}/v1/models"
    with urllib.request.urlopen(url, timeout=CONNECT_TIMEOUT) as resp:
        body = json.loads(resp.read().decode("utf-8", errors="replace"))
    return [m for m in body.get("data", []) if isinstance(m, dict)]


def main() -> int:
    chosen = None
    for scheme in ("https", "http"):
        try:
            res = probe_scheme(scheme)
        except Exception as exc:  # noqa: BLE001
            res = {"reachable": False, "error": f"{type(exc).__name__}: {exc}"}
        print(f"probe {scheme}://{HOST}:{PORT} -> "
              f"reachable={res.get('reachable')} "
              f"{res.get('error', '')}")
        if res.get("reachable"):
            chosen = scheme
            break
    if chosen is None:
        REPORT.update(status="SKIPPED",
                      reason="no inference endpoint on "
                             f"{HOST}:{PORT} (https and http probed)")
        print("LIVE SMOKE SKIPPED — server unavailable; normal suites "
              "are unaffected")
        return 0

    raw = fetch_models_raw(chosen)
    ids = [m.get("id") for m in raw if m.get("id")]
    if not ids:
        REPORT.update(status="FAILED", error="endpoint reachable but "
                                             "served no models")
        return 1
    # text-only smoke: prefer an advertised llm; fall back to the first id
    model = next((m for m in raw
                  if str(m.get("model_type", "")).lower() == "llm"), raw[0])
    model_id = model["id"]
    REPORT.update(status="RUN", base_url=f"{chosen}://{HOST}:{PORT}",
                  discovered_models=ids,
                  chosen_model=model_id,
                  advertised_model_type=model.get("model_type"))

    cfg = LLMConfig(base_url=f"{chosen}://{HOST}:{PORT}/v1",
                    model=model_id,
                    connect_timeout_s=CONNECT_TIMEOUT,
                    request_timeout_s=REQUEST_TIMEOUT,
                    max_output_tokens=256,
                    supports_tools=True,
                    supports_vision=False)
    client = LLMClient(cfg)

    # 3. streaming completion with time-to-first-token instrumentation
    first_token_at = None
    t0 = time.monotonic()

    def on_event(event: dict):
        nonlocal first_token_at
        if first_token_at is None and event.get("type") == "content" \
                and event.get("text"):
            first_token_at = time.monotonic() - t0

    req = ChatRequest(messages=[{"role": "user",
                                 "content": "Reply with the single word OK."}])
    completion = client.chat_stream(req, on_event=on_event)
    REPORT["ttft_s"] = (round(first_token_at, 3)
                        if first_token_at is not None else None)
    REPORT["completion_text"] = (completion.content or "")[:200]
    print(f"stream ttft={REPORT['ttft_s']}s text={REPORT['completion_text']!r}")

    # 4. one small agent interaction (stub tool executor, no bpy)
    project = ProjectState.load(tempfile.mkdtemp(prefix="artisan_live_"))
    calls = []

    def stub_tool(name: str, params: dict) -> dict:
        calls.append(name)
        return {"ok": True, "namespaces": {}, "operations": [],
                "stub": True}

    runner = BackgroundLLM(client)
    session = AgentSession(runner, stub_tool, project, {},
                           config=None, vision=False)
    session.submit_task(
        "Call the discover tool exactly once, then reply with the single "
        "word PONG. Do not call any other tool.")
    deadline = time.monotonic() + REQUEST_TIMEOUT
    while session.state not in TERMINAL_STATES:
        if time.monotonic() > deadline:
            session.cancel()
            REPORT.update(status="FAILED", error="agent loop exceeded "
                                                 f"{REQUEST_TIMEOUT}s budget")
            return 1
        if session.state == SessionState.AWAITING_APPROVAL:
            # stub executor has no bpy side effects; approve to exercise
            # the full approval round-trip
            session.approve()
            continue
        session.step()
    runner.shutdown()
    REPORT["agent_state"] = str(session.state)
    REPORT["agent_tool_calls"] = calls
    REPORT["agent_text"] = (session.result_summary or "")[:200]
    ok = session.state == SessionState.DONE
    REPORT["status"] = "RUN" if ok else "FAILED"
    if not ok:
        REPORT["error"] = f"agent ended in {session.state}"
    return 0 if ok else 1


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        REPORT.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
        code = 1
    finally:
        out = os.environ.get("ARTISAN_LIVE_REPORT")
        if out:
            with open(out, "w", encoding="utf-8") as fh:
                json.dump(REPORT, fh, indent=1)
        print(json.dumps(REPORT, indent=1))
    sys.exit(code)