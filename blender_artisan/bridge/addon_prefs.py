"""Addon preferences: backend transport + acquisition configuration.

Milestone 4: the addon is an agent-independent backend. Inference, model
selection, and conversation configuration belong to the EXTERNAL agent, so
they are not stored here. What remains is what the backend itself needs:
loopback transport settings, authorization fallback behavior, project
location, and the explicit reference-acquisition opt-ins.
"""

from __future__ import annotations

import bpy
from bpy.props import (BoolProperty, FloatProperty, IntProperty,
                       StringProperty)

bl_idname = __name__.rsplit(".", 1)[-1]


class ArtisanPreferences(bpy.types.AddonPreferences):
    bl_idname = "blender_artisan"

    # harness behavior that stays backend-side
    approve_destructive: BoolProperty(
        name="Approve destructive operations", default=True,
        description="Pause and ask before destructive operations (delete, "
                    "restore). External agents approve through the protocol; "
                    "this panel is the local fallback surface.")
    project_dir: StringProperty(
        name="Project directory", default="",
        description="Where project state/checkpoints/renders are stored. "
                    "Empty = '<blend dir>/.artisan' (or temp dir for unsaved "
                    "files)")

    # external-agent backend (Milestone 4)
    backend_enabled: BoolProperty(
        name="Enable backend transport", default=False,
        description="Start the loopback Artisan Agent Protocol transport on "
                    "register so external agents can connect")
    backend_port: IntProperty(name="Backend port", default=8765, min=1024,
                              max=65535)
    backend_bind: StringProperty(
        name="Backend bind address", default="127.0.0.1",
        description="Loopback addresses only unless "
                    "expose-non-loopback is explicitly enabled")
    backend_expose_non_loopback: BoolProperty(
        name="Allow non-loopback bind", default=False,
        description="Explicitly permit binding beyond loopback. Off by "
                    "default: the backend must never be exposed without "
                    "configuration.")
    backend_request_timeout: FloatProperty(
        name="Backend request timeout (s)", default=60.0, min=5.0, max=600.0,
        description="Upper bound clients should wait for a queued operation")
    acquisition_allow_private_networks: BoolProperty(
        name="Allow private/loopback reference URLs", default=False,
        description="Permit reference acquisition from private/loopback "
                    "addresses (e.g. local fixture servers). Off by default "
                    "to prevent internal-service probing.")

    def draw(self, context):
        draw_config_ui(self.layout, self)


def draw_config_ui(layout, prefs: "ArtisanPreferences") -> None:
    """Shared config UI — used by the addon preferences page and the sidebar,
    so there is exactly one copy of the configuration state."""
    col = layout.column(align=True)

    box = col.box()
    box.label(text="Backend Transport")
    box.prop(prefs, "backend_enabled")
    if prefs.backend_enabled:
        box.prop(prefs, "backend_port")
        box.prop(prefs, "backend_bind")
        box.prop(prefs, "backend_expose_non_loopback")
        box.prop(prefs, "backend_request_timeout")
    note = box.row()
    note.label(text="Loopback-only unless explicitly configured.",
               icon="INFO")

    box = col.box()
    box.label(text="Harness")
    box.prop(prefs, "approve_destructive")
    box.prop(prefs, "project_dir")

    box = col.box()
    box.label(text="Reference Acquisition")
    box.prop(prefs, "acquisition_allow_private_networks")
    acq_note = box.row()
    acq_note.label(text="Off by default (SSRF protection).", icon="INFO")


def get_prefs() -> ArtisanPreferences:
    addon = bpy.context.preferences.addons.get("blender_artisan")
    if addon is None:
        raise RuntimeError("blender_artisan addon is not enabled")
    return addon.preferences


def register():
    bpy.utils.register_class(ArtisanPreferences)


def unregister():
    bpy.utils.unregister_class(ArtisanPreferences)