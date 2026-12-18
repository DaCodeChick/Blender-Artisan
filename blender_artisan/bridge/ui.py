"""Blender sidebar UI: backend status, approvals (local fallback),
checkpoints, diagnostics log. Milestone 4 removed the native chat/inference
surface; the minimal backend control panel replaces it (§14)."""

from __future__ import annotations

import bpy
from bpy.props import CollectionProperty, StringProperty

from . import addon_prefs, ui_log


# ---------------------------------------------------------------------------
# scene properties (runtime diagnostics surfaced to the UI)
# ---------------------------------------------------------------------------

class ArtisanLogItem(bpy.types.PropertyGroup):
    text: StringProperty(default="")


class ArtisanSceneProps(bpy.types.PropertyGroup):
    logs: CollectionProperty(type=ArtisanLogItem)
    log_index: int = 0


# ---------------------------------------------------------------------------
# panels
# ---------------------------------------------------------------------------

class VIEW3D_PT_artisan(bpy.types.Panel):
    bl_label = "Artisan"
    bl_idname = "VIEW3D_PT_artisan"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Artisan"

    def draw(self, context):
        layout = self.layout
        props = context.scene.artisan

        row = layout.row(align=True)
        row.operator("artisan.save_checkpoint", icon="FAKE_USER_ON",
                     text="Checkpoint")
        row.operator("artisan.open_prefs", icon="URL", text="Config")

        layout.separator()
        layout.label(text="Recent diagnostics:")
        box = layout.box()
        shown = props.logs[max(0, len(props.logs) - 12):]
        for item in shown:
            colb = box.column()
            colb.scale_y = 0.85
            split = colb.row().split(factor=1.0)
            split.label(text=_wrap(item.text))


def _wrap(text: str, width: int = 44) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


class VIEW3D_PT_artisan_config(bpy.types.Panel):
    """Collapsible configuration section (same AddonPreferences properties as
    the addon preferences page — no duplicated state)."""

    bl_label = "Backend Configuration"
    bl_idname = "VIEW3D_PT_artisan_config"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Artisan"
    bl_parent_id = "VIEW3D_PT_artisan"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        addon = context.preferences.addons.get("blender_artisan")
        if addon is None:
            box = self.layout.box()
            box.label(text="Preferences unavailable — the addon was not",
                      icon="ERROR")
            box.label(text="enabled through Add-ons preferences.")
            return
        addon_prefs.draw_config_ui(self.layout, addon.preferences)


# ---------------------------------------------------------------------------
# operators
# ---------------------------------------------------------------------------

class ARTISAN_OT_open_prefs(bpy.types.Operator):
    bl_idname = "artisan.open_prefs"
    bl_label = "Open Addon Preferences"

    def execute(self, context):
        import addon_utils

        addon_utils.modules(refresh=False)
        if "blender_artisan" in addon_utils.addons_fake_modules:
            bpy.ops.preferences.addon_show(module="blender_artisan")
        else:
            context.preferences.active_section = "ADDONS"
            bpy.ops.screen.userpref_show("INVOKE_DEFAULT", section="ADDONS")
            self.report({"INFO"},
                        "Addon is registered but not installed as a module; "
                        "opened the Add-ons page")
        return {"FINISHED"}


class ARTISAN_OT_save_checkpoint(bpy.types.Operator):
    bl_idname = "artisan.save_checkpoint"
    bl_label = "Save Checkpoint"

    def execute(self, context):
        from .services import CheckpointService
        from ..core.project import ProjectState
        from .services import default_project_dir
        prefs = addon_prefs.get_prefs()
        project_dir = prefs.project_dir or default_project_dir()
        try:
            project = ProjectState.load(project_dir)
            cp = CheckpointService(project, project_dir).save("manual")
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Checkpoint saved: {cp['id']}")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# external-agent backend controls (Milestone 4 §14: minimal, no chat)
# ---------------------------------------------------------------------------

class ARTISAN_OT_backend_start(bpy.types.Operator):
    bl_idname = "artisan.backend_start"
    bl_label = "Start Backend"
    bl_options = {"REGISTER"}

    def execute(self, context):  # noqa: D102
        from ..backend import transport as backend
        prefs = addon_prefs.get_prefs()
        try:
            info = backend.start(allow_non_loopback=bool(
                prefs.backend_expose_non_loopback),
                port=int(prefs.backend_port), bind=prefs.backend_bind)
        except Exception as exc:  # noqa: BLE001
            ui_log.push(f"Backend start failed: {exc}", "error")
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        ui_log.push(f"Backend listening on {info.get('bind')}:{info.get('port')} "
                    f"(protocol v{info.get('protocol')}); token at "
                    f"{info.get('token_path')}", "state")
        return {"FINISHED"}


class ARTISAN_OT_backend_stop(bpy.types.Operator):
    bl_idname = "artisan.backend_stop"
    bl_label = "Stop Backend"
    bl_options = {"REGISTER"}

    def execute(self, context):  # noqa: D102
        from ..backend import transport as backend
        backend.stop()
        ui_log.push("Backend stopped", "state")
        return {"FINISHED"}


class ARTISAN_OT_backend_cancel(bpy.types.Operator):
    bl_idname = "artisan.backend_cancel"
    bl_label = "Cancel Active Request"
    bl_options = {"REGISTER"}

    def execute(self, context):  # noqa: D102
        from ..backend import transport as backend
        t = backend.get_transport()
        if t is None:
            self.report({"ERROR"}, "Backend is not running")
            return {"CANCELLED"}
        job = None
        for j in reversed(list(t._jobs.values())):
            if j.state in ("queued", "running", "awaiting_approval"):
                job = j
                break
        if job is None:
            self.report({"INFO"}, "No active request")
            return {"FINISHED"}
        t._handle_cancel(f"ui_cancel_{job.request_id}",
                         {"request_id": job.request_id})
        ui_log.push(f"Cancellation requested for {job.request_id} "
                    f"(state={job.state})", "state")
        return {"FINISHED"}


class ARTISAN_OT_backend_decide(bpy.types.Operator):
    bl_idname = "artisan.backend_decide"
    bl_label = "Decide Approval"
    bl_options = {"REGISTER"}

    decision: bpy.props.StringProperty(default="approve")

    def execute(self, context):  # noqa: D102
        from ..backend import transport as backend
        t = backend.get_transport()
        if t is None or not t._approvals:
            self.report({"INFO"}, "No pending approvals")
            return {"FINISHED"}
        approval_id = next(iter(t._approvals))
        t._handle_decide(f"ui_decide_{approval_id}",
                         {"approval_id": approval_id,
                          "decision": self.decision,
                          "reason": "decided in Blender backend panel"})
        ui_log.push(f"Approval {approval_id}: {self.decision} "
                    "(local fallback)", "state")
        return {"FINISHED"}


class VIEW3D_PT_artisan_backend(bpy.types.Panel):
    bl_label = "Agent Backend"
    bl_idname = "VIEW3D_PT_artisan_backend"
    bl_parent_id = "VIEW3D_PT_artisan"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Artisan"

    def draw(self, context):  # noqa: D102
        from ..backend import transport as backend
        layout = self.layout
        t = backend.get_transport()
        if t is None or not t.running:
            layout.label(text="Backend: stopped", icon="PAUSE")
            layout.operator("artisan.backend_start", icon="PLAY")
            return
        layout.label(text=f"Backend: listening on 127.0.0.1:{t.port}",
                     icon="CHECKMARK")
        from ..backend.protocol import PROTOCOL_NAME, PROTOCOL_VERSION
        layout.label(text=f"Protocol: {PROTOCOL_NAME} v{PROTOCOL_VERSION}")
        clients = sorted({j.client for j in t._jobs.values()})
        layout.label(text=f"Clients seen: {', '.join(clients) or 'none'}")
        active = [j for j in t._jobs.values()
                  if j.state in ("queued", "running")]
        layout.label(text=f"Active operations: {len(active)}")
        if active:
            layout.operator("artisan.backend_cancel", icon="CANCEL")
        if t._approvals:
            layout.label(text=f"Pending approvals: {len(t._approvals)}",
                         icon="ERROR")
            row = layout.row(align=True)
            row.operator("artisan.backend_decide", text="Approve",
                         icon="CHECKMARK").decision = "approve"
            row.operator("artisan.backend_decide", text="Reject",
                         icon="X").decision = "reject"
        layout.operator("artisan.backend_stop", icon="PAUSE")
        layout.separator()
        layout.label(text="Recent diagnostics:")
        shown = 0
        for item in reversed(list(context.scene.artisan.logs)):
            if item.text.startswith("[error]") or item.text.startswith("[state]"):
                layout.label(text=item.text[:64])
                shown += 1
            if shown >= 3:
                break


# ---------------------------------------------------------------------------
# registration
# ---------------------------------------------------------------------------

_CLASSES = (
    ArtisanLogItem,
    ArtisanSceneProps,
    VIEW3D_PT_artisan,
    VIEW3D_PT_artisan_config,
    ARTISAN_OT_open_prefs,
    ARTISAN_OT_save_checkpoint,
    ARTISAN_OT_backend_start,
    ARTISAN_OT_backend_stop,
    ARTISAN_OT_backend_cancel,
    ARTISAN_OT_backend_decide,
    VIEW3D_PT_artisan_backend,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.artisan = bpy.props.PointerProperty(type=ArtisanSceneProps)
    ui_log.start()


def unregister():
    ui_log.stop()
    if hasattr(bpy.types.Scene, "artisan"):
        del bpy.types.Scene.artisan
    for cls in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass