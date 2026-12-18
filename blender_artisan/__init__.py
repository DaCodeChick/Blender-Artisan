"""Blender Artisan — agent-independent Blender modeling backend.

Milestone 4: the addon is a BACKEND, not an agent. External agents (Pi first,
via the adapter in integrations/pi/) own conversation, reasoning, inference,
budgets, and context. Artisan owns geometry, references, evaluation,
execution, authorization, cancellation, checkpoints, persistence, and
diagnostics — exposed through a versioned loopback JSON protocol
(docs/PROTOCOL.md) and a minimal Blender control panel.

Blender-only imports are optional at module level so the pure-python core
(core/, engine/, backend/protocol) can be unit-tested with plain pytest
outside Blender. Registration requires bpy and raises if it is unavailable.
"""

bl_info = {
    "name": "Blender Artisan",
    "author": "Blender Artisan Project",
    "version": (0, 4, 0),
    "blender": (4, 2, 0),
    "location": "3D Viewport > Sidebar (N) > Artisan",
    "description": "Agent-independent Blender modeling backend for external AI agents",
    "category": "Object",
}

import sys  # noqa: E402

# Addon-reload support: drop previously loaded submodules first.
for _name in list(sys.modules):
    if _name.startswith(__name__ + "."):
        del sys.modules[_name]

try:
    import bpy  # noqa: F401

    from . import core, engine  # noqa: F401,E402
    from .bridge import (  # noqa: E402,F401
        addon_prefs,
        register_ops,
        ui,
    )

    _HAS_BPY = True
except ImportError:  # pragma: no cover — plain pytest outside Blender
    _HAS_BPY = False

_registered = False


def _require_bpy():
    if not _HAS_BPY:
        raise RuntimeError(
            "blender_artisan must be registered from inside Blender "
            "(bpy is unavailable in this interpreter)")


def register():
    global _registered
    _require_bpy()
    addon_prefs.register()
    ui.register()
    register_ops.register_all()
    # Milestone 4: external-agent backend (opt-in via preferences)
    try:
        if addon_prefs.get_prefs().backend_enabled:
            from .backend import transport as backend
            backend.start(allow_non_loopback=bool(
                addon_prefs.get_prefs().backend_expose_non_loopback))
    except Exception as exc:  # noqa: BLE001 — never block addon registration
        from .bridge import ui_log as _ul
        _ul.push(f"Backend auto-start failed: {exc}", "error")
    _registered = True


def unregister():
    global _registered
    _require_bpy()
    from .backend import transport as backend
    backend.shutdown()
    register_ops.unregister()
    ui.unregister()
    addon_prefs.unregister()
    _registered = False


if __name__ == "__main__":
    register()