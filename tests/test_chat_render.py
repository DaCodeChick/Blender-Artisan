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
    out = chat_render.render_chat(_entries(), mode="DEBUG", model="m1",
                                  state="done")
    assert "▌ You" in out
    assert "│ Sculpt a creature blob" in out
    assert "◆ Assistant" in out
    assert "Building it now" in out
    assert "[usage:" in out


def test_renders_tool_timeline_with_status_and_duration():
    out = chat_render.render_chat(_entries(), mode="DEBUG", state="done")
    assert "⚙ mesh.create_organic  ✓ 0.42s" in out
    assert "mesh.delete  ✗ 0.01s" in out
    assert "E_PRECONDITIONS: Object 'Ghost' not found" in out


def test_verbose_toggle_controls_payload_detail():
    compact = chat_render.render_chat(_entries(), mode="DEBUG",
                                       state="done", verbose=False)
    assert "full payload:" not in compact
    verbose = chat_render.render_chat(_entries(), mode="DEBUG",
                                      state="done", verbose=True)
    assert "full payload:" in verbose
    assert '"vertices": 842' in verbose.replace(" ", "").replace(
        '"vertices":842', '"vertices": 842') or "842" in verbose


# ---------------------------------------------------------------------------
# display modes
# ---------------------------------------------------------------------------

_REASONING_ENTRIES = [
    {"kind": "user", "message": "Make the jaw narrower"},
    {"kind": "assistant", "message": "ok",
     "data": {"text": "Narrowed the jaw by 8%.",
              "reasoning": "JAW_REASONING_MARKER",
              "usage": {"total_tokens": 12}}},
    {"kind": "tool", "message": "sculpt.local_deform",
     "data": {"tool": "execute", "operation": "sculpt.local_deform",
              "arguments": {"operation": "sculpt.local_deform",
                            "parameters": {"secret_param": "ARGS_MARKER"}},
              "ok": True, "duration_s": 0.3,
              "summary": '{"moved": 210}',
              "payload": {"raw_result": "PAYLOAD_MARKER"}}},
    {"kind": "state", "message": "STATE_MARKER requesting"},
    {"kind": "log", "message": "DISCOVERED namespace inventory DIAG_MARKER"},
    {"kind": "error", "message": "ERR_MARKER transport blip"},
    {"kind": "approval", "message": "APPROVAL_MARKER mesh.delete",
     "data": {"operation": "mesh.delete"}},
]


def test_mode_clean_is_conversation_only():
    out = chat_render.render_chat(_REASONING_ENTRIES, mode="CLEAN",
                                  state="done", reasoning_available=True)
    # conversation, errors, approvals visible
    assert "Make the jaw narrower" in out
    assert "Narrowed the jaw by 8%." in out
    assert "ERR_MARKER" in out
    assert "APPROVAL_MARKER" in out
    # hidden: reasoning, tools, args, raw results, state, diagnostics
    assert "JAW_REASONING_MARKER" not in out
    assert "⚙" not in out
    assert "ARGS_MARKER" not in out
    assert "PAYLOAD_MARKER" not in out
    assert "moved" not in out  # raw tool summary is JSON-ish -> hidden
    assert "STATE_MARKER" not in out
    assert "DIAG_MARKER" not in out


def test_mode_clean_hides_live_reasoning_too():
    out = chat_render.render_chat([], mode="CLEAN", state="requesting",
                                  live={"content": "typing…",
                                        "reasoning": "LIVE_REASON_MARKER"})
    assert "typing…" in out
    assert "LIVE_REASON_MARKER" not in out


def test_mode_balanced_is_default_and_shows_reasoning_and_tool_summary():
    default = chat_render.render_chat(_REASONING_ENTRIES, state="done",
                                      reasoning_available=True)
    balanced = chat_render.render_chat(_REASONING_ENTRIES,
                                       mode="BALANCED", state="done",
                                       reasoning_available=True)
    assert default == balanced  # BALANCED is the default
    assert "JAW_REASONING_MARKER" in balanced
    assert "[reasoning — exposed by endpoint]" in balanced
    # compact tool line: name + status + duration
    assert "⚙ sculpt.local_deform  ✓ 0.3s" in balanced
    # but no raw JSON / args / payload / state / diagnostics
    for marker in ("ARGS_MARKER", "PAYLOAD_MARKER", "STATE_MARKER",
                   "DIAG_MARKER", '"moved"', "full payload:"):
        assert marker not in balanced, marker
    # conversation and errors/approvals still visible
    assert "Narrowed the jaw by 8%." in balanced
    assert "ERR_MARKER" in balanced
    assert "APPROVAL_MARKER" in balanced


def test_mode_debug_shows_everything():
    out = chat_render.render_chat(_REASONING_ENTRIES, mode="DEBUG",
                                  state="done", reasoning_available=True,
                                  verbose=True)
    for marker in ("JAW_REASONING_MARKER", "⚙ sculpt.local_deform",
                   "ARGS_MARKER", "PAYLOAD_MARKER", "full payload:",
                   "STATE_MARKER", "DIAG_MARKER", '"moved": 210'):
        assert marker in out, marker


def test_debug_restores_full_information_after_clean():
    """Mode switching filters at render time; entries are never lost."""
    entries = list(_REASONING_ENTRIES)
    clean = chat_render.render_chat(entries, mode="CLEAN", state="done")
    assert "PAYLOAD_MARKER" not in clean
    debug = chat_render.render_chat(entries, mode="DEBUG", state="done",
                                    verbose=True)
    assert "PAYLOAD_MARKER" in debug
    assert "ARGS_MARKER" in debug
    # the underlying entries are untouched by rendering
    assert len(entries) == len(_REASONING_ENTRIES)


def test_clean_and_balanced_never_show_raw_tool_json():
    for mode in ("CLEAN", "BALANCED"):
        out = chat_render.render_chat(_entries(), mode=mode, state="done")
        assert "args:" not in out
        assert '"vertices": 842' not in out
        assert "full payload:" not in out


def test_error_and_approval_visible_in_every_mode():
    for mode in ("CLEAN", "BALANCED", "DEBUG"):
        out = chat_render.render_chat(_REASONING_ENTRIES, mode=mode,
                                      state="done")
        assert "ERR_MARKER" in out, mode
        assert "APPROVAL_MARKER" in out, mode


def test_reasoning_never_invented_and_visually_distinct():
    entries = [{"kind": "assistant", "message": "hi",
                "data": {"text": "plain reply", "reasoning": None}}]
    for mode in ("CLEAN", "BALANCED", "DEBUG"):
        out = chat_render.render_chat(entries, mode=mode, state="done")
        assert "[reasoning" not in out, mode
        assert "plain reply" in out, mode
    entries.append({"kind": "assistant", "message": "hi2",
                    "data": {"text": "final", "reasoning": "think"}})
    out = chat_render.render_chat(entries, mode="BALANCED", state="done")
    # reasoning lines carry the distinct "… " prefix under an explicit marker
    assert "[reasoning — exposed by endpoint]" in out
    assert "  … think" in out


def test_unknown_entry_kinds_are_debug_only():
    entries = [{"kind": "mystery", "message": "SECRET_UNK"}]
    assert "SECRET_UNK" not in chat_render.render_chat(
        entries, mode="BALANCED", state="done")
    assert "SECRET_UNK" in chat_render.render_chat(
        entries, mode="DEBUG", state="done")


def test_mode_normalization():
    assert chat_render.normalize_mode("clean") == "CLEAN"
    assert chat_render.normalize_mode(None) == "BALANCED"
    assert chat_render.normalize_mode("bogus") == "BALANCED"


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