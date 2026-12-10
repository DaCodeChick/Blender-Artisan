"""Chat renderer: user/assistant separation, tool timeline, honest
reasoning notes, verbose payloads, context estimate."""

from blender_artisan.agent import chat_render


def _entries():
    return [
        {"kind": "user", "message": "Sculpt a creature blob"},
        {"kind": "state", "message": "State: idle -> requesting"},
        {"kind": "assistant", "message": "Building it",
         "data": {"text": "Building it now", "usage": {"total_tokens": 30},
                  "reasoning": None}},
        {"kind": "tool", "message": "mesh.create_organic",
         "data": {"tool": "execute", "operation": "mesh.create_organic",
                  "arguments": {"operation": "mesh.create_organic",
                                "parameters": {"name": "Blob"}},
                  "ok": True, "duration_s": 0.42,
                  "summary": '{"vertices": 842}',
                  "payload": {"vertices": 842, "faces": 800}}},
        {"kind": "tool", "message": "mesh.delete",
         "data": {"tool": "execute", "operation": "mesh.delete",
                  "arguments": {"operation": "mesh.delete"},
                  "ok": False, "duration_s": 0.01,
                  "error": {"code": "E_PRECONDITIONS",
                            "message": "Object 'Ghost' not found"}}},
        {"kind": "approval", "message": "Approval required: execute",
         "data": {"operation": "mesh.delete", "parameters": {}}},
    ]


def test_renders_user_and_assistant_separation():
    out = chat_render.render_chat(_entries(), model="m1", state="done")
    assert "▌ You" in out
    assert "│ Sculpt a creature blob" in out
    assert "◆ Assistant" in out
    assert "Building it now" in out
    assert "[usage:" in out


def test_renders_tool_timeline_with_status_and_duration():
    out = chat_render.render_chat(_entries(), state="done")
    assert "⚙ mesh.create_organic  ✓ 0.42s" in out
    assert "mesh.delete  ✗ 0.01s" in out
    assert "E_PRECONDITIONS: Object 'Ghost' not found" in out


def test_verbose_toggle_controls_payload_detail():
    compact = chat_render.render_chat(_entries(), state="done", verbose=False)
    assert "full payload:" not in compact
    verbose = chat_render.render_chat(_entries(), state="done", verbose=True)
    assert "full payload:" in verbose
    assert '"vertices": 842' in verbose.replace(" ", "").replace(
        '"vertices":842', '"vertices": 842') or "842" in verbose


def test_reasoning_unavailable_is_stated_explicitly():
    out = chat_render.render_chat(_entries(), state="done",
                                  reasoning_available=False)
    assert "endpoint does not expose reasoning content" in out
    # and no reasoning-looking text is invented
    assert "[reasoning" not in out


def test_reasoning_shown_only_when_present():
    entries = [{"kind": "assistant", "message": "hi",
                "data": {"text": "hi", "reasoning": "pondering the mesh"}}]
    out = chat_render.render_chat(entries, state="done",
                                  reasoning_available=True)
    assert "[reasoning — exposed by endpoint]" in out
    assert "pondering the mesh" in out


def test_approval_block_is_prominent():
    out = chat_render.render_chat(_entries(), state="awaiting_approval")
    assert "⚠ APPROVAL REQUIRED" in out
    assert "Approve / Reject" in out


def test_header_shows_model_effort_state_elapsed_and_queue():
    out = chat_render.render_chat([], model="llama-x", effort="low",
                                  state="requesting", elapsed_s=12.0,
                                  iterations=3, max_iterations=40,
                                  context_tokens_est=1200,
                                  context_window=8192, queued_count=2)
    assert "model: llama-x" in out
    assert "effort: low" in out
    assert "12s" in out
    assert "iter 3/40" in out
    assert "ctx ≈1200/8192" in out
    assert "queued: 2" in out


def test_live_stream_block_renders_partial_text():
    out = chat_render.render_chat([], state="requesting",
                                  live={"content": "partial answer",
                                        "reasoning": ""})
    assert "partial answer" in out


def test_estimate_context_tokens_is_advisory_and_nonnegative():
    assert chat_render.estimate_context_tokens([]) == 0
    est = chat_render.estimate_context_tokens(
        [{"role": "user", "content": "x" * 400}])
    assert est == 100