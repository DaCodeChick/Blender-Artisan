"""Shared, main-thread-safe UI log for the Artisan sidebar.

Every write to the scene's log CollectionProperty goes through this module.

Blender CollectionProperty items must be created with ``.add()`` and filled
via their properties — direct list operations (``logs.append(str)`` or
``logs[-200:].append(...)`` on a slice copy) silently do nothing. This
helper is the single place that knows how to append correctly.

Threading model:
- ``push()`` / ``push_probe()`` are safe from ANY thread. They enqueue
  under a lock; nothing touches bpy from the worker thread.
- A persistent main-thread timer (started by ``start()``, which must be
  called from the main thread at addon registration) drains the queue
  into ``scene.artisan.logs``, bounded to ``MAX_ENTRIES`` entries.
- Exceptions inside the flush are printed to the console AND surfaced as
  log entries — they are never silently swallowed.
"""

from __future__ import annotations

import traceback
from collections import deque
from threading import Lock
from typing import Optional, Union

import bpy

MAX_ENTRIES = 200
_FLUSH_INTERVAL = 0.25

_lock = Lock()
# queue items are either str (a log line) or ("probe", state, message)
_queue: deque[Union[str, tuple]] = deque()
_timer_running = False


# ---------------------------------------------------------------------------
# pure formatting (no bpy) — unit-testable
# ---------------------------------------------------------------------------

def format_probe_message(info: dict, base_url: str = "") -> str:
    """Turn a LLMClient.probe() result into a clear user-facing line."""
    if info.get("reachable"):
        models = info.get("models") or []
        where = base_url or "endpoint"
        if models:
            shown = ", ".join(str(m) for m in models[:6])
            more = f" (+{len(models) - 6} more)" if len(models) > 6 else ""
            return f"Endpoint OK ({where}) — {len(models)} model(s): {shown}{more}"
        return f"Endpoint OK ({where}) — reachable, but no models listed"
    return f"Endpoint probe FAILED — {info.get('error') or 'unknown error'}"


# ---------------------------------------------------------------------------
# thread-safe enqueue (any thread)
# ---------------------------------------------------------------------------

def push(message: str, kind: str = "log") -> None:
    with _lock:
        _queue.append(f"[{kind}] {message}")
    _ensure_timer()


def push_probe(state: str, message: str) -> None:
    """Enqueue an endpoint-probe result; state is 'PENDING'|'OK'|'ERROR'."""
    with _lock:
        _queue.append(("probe", state, message))
    _ensure_timer()


def pending_count() -> int:
    with _lock:
        return len(_queue)


# ---------------------------------------------------------------------------
# main-thread flush
# ---------------------------------------------------------------------------

def flush_once() -> int:
    """Drain the queue into scene.artisan.logs. Main thread only.

    Returns the number of log lines written. Never swallows exceptions —
    callers (including the timer) are responsible for reporting.
    """
    with _lock:
        entries = list(_queue)
        _queue.clear()
    if not entries:
        return 0
    props = _scene_props()
    if props is None:
        return 0  # addon/scene props gone (unregistered or no scene); drop
    logs = props.logs
    written = 0
    for entry in entries:
        if isinstance(entry, tuple):  # probe result
            _, state, message = entry
            props.probe_state = state
            props.probe_message = message
            kind = "error" if state == "ERROR" else "state"
            entry = f"[{kind}] {message}"
        item = logs.add()
        item.text = entry
        written += 1
    while len(logs) > MAX_ENTRIES:
        logs.remove(0)
    props.log_index = max(0, len(logs) - 1)
    return written


def _scene_props():
    context = getattr(bpy, "context", None)
    scene = getattr(context, "scene", None) if context else None
    if scene is None:
        return None
    return getattr(scene, "artisan", None)


# ---------------------------------------------------------------------------
# timer lifecycle (main thread)
# ---------------------------------------------------------------------------

def start() -> None:
    """Start the persistent flush timer. Call from register() only."""
    _ensure_timer()


def stop() -> None:
    """Stop the flush timer and drop queued entries. Call from unregister()."""
    global _timer_running
    _timer_running = False
    try:
        if bpy.app.timers.is_registered(_flush):
            bpy.app.timers.unregister(_flush)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    with _lock:
        _queue.clear()


def _ensure_timer() -> None:
    global _timer_running
    if _timer_running:
        return
    try:
        if bpy.app.timers.is_registered(_flush):
            _timer_running = True
            return
        bpy.app.timers.register(_flush, first_interval=_FLUSH_INTERVAL)
        _timer_running = True
    except Exception:
        # e.g. registration attempted off the main thread: entries stay
        # queued and are delivered by the next main-thread flush.
        pass


def _flush() -> Optional[float]:
    global _timer_running
    try:
        flush_once()
    except Exception:
        tb = traceback.format_exc(limit=3)
        print(f"[Blender Artisan] UI log flush failed:\n{tb}", flush=True)
        try:
            with _lock:
                _queue.append(f"[error] UI log flush failed:\n{tb}")
        except Exception:
            pass
    return _FLUSH_INTERVAL  # persistent for the addon's lifetime