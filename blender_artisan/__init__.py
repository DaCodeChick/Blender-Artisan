"""Blender Artisan — a Blender-native AI modeling harness.

The addon *is* the agent harness: it manages inference, reasoning state,
operation discovery/execution, visual evaluation, and persistent project
state inside Blender. No MCP, no external orchestration.

Blender-only imports are optional at module level so the pure-python core
(core/, engine/, llm/, agent/) can be unit-tested with plain pytest outside
Blender. Registration requires bpy and raises if it is unavailable.
"""

bl_info = {
    "name": "Blender Artisan",
    "author": "Blender Artisan Project",
    "version": (0, 1, 0),
    "blender": (4, 2, 0),
    "location": "3D Viewport > Sidebar (N) > Artisan",
    "description": "Blender-native AI agent harness for autonomous 3D asset creation",
    "category": "Object",
}

import sys  # noqa: E402

# Addon-reload support: drop previously loaded submodules first.
for _name in list(sys.modules):
    if _name.startswith(__name__ + "."):
        del sys.modules[_name]

try:
    import bpy  # noqa: F401

    from . import core, engine, llm, agent  # noqa: F401,E402
    from .bridge import (  # noqa: E402,F401
        addon_prefs,
        chat,
        register_ops,
        session_bridge,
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
    if _registered:
        session_bridge.shutdown()
    addon_prefs.register()
    ui.register()
    chat.register()
    register_ops.register_all()
    session_bridge.register()
    _registered = True


def unregister():
    global _registered
    _require_bpy()
    session_bridge.shutdown()
    session_bridge.unregister()
    register_ops.unregister()
    chat.unregister()
    ui.unregister()
    addon_prefs.unregister()
    _registered = False


if __name__ == "__main__":
    register()