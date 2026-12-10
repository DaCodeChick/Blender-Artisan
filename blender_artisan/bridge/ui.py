"""Blender sidebar UI: task input, controls, log, approval, checkpoints."""

from __future__ import annotations

import bpy
from bpy.props import (BoolProperty, CollectionProperty, IntProperty, StringProperty)

from ..agent.session import SessionState
from . import addon_prefs, session_bridge


# ---------------------------------------------------------------------------
# scene properties (runtime session state surfaced to the UI)
# ---------------------------------------------------------------------------

class ArtisanLogItem(bpy.types.PropertyGroup):
    text: StringProperty(default="")


class ArtisanSceneProps(bpy.types.PropertyGroup):
    task: StringProperty(
        name="Task", default="",
        description="Modeling task for the agent")
    objective: StringProperty(name="Objective", default="")
    status: StringProperty(default="idle")
    iteration: IntProperty(default=0)
    awaiting_approval: BoolProperty(default=False)
    pending_description: StringProperty(default="")
    logs: CollectionProperty(type=ArtisanLogItem)
    log_index: IntProperty(default=0)


# ---------------------------------------------------------------------------
# panel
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
        session = session_bridge.get_session()
        state = session.state.value if session else "idle"

        col = layout.column(align=True)
        col.prop(props, "task", text="Task")
        row = col.row(align=True)

        if state in ("idle", "done", "failed", "cancelled"):
            row.operator("artisan.start_task", icon="PLAY")
        else:
            row.operator("artisan.cancel_task", icon="CANCEL")
            if state == "paused":
                row.operator("artisan.resume_task", icon="PLAY")
            else:
                row.operator("artisan.pause_task", icon="PAUSE")

        if state == "awaiting_approval":
            box = layout.box()
            box.alert = True
            box.label(text="Approval required:", icon="ERROR")
            box.label(text=props.pending_description or "Destructive operation")
            row = box.row(align=True)
            row.operator("artisan.approve", icon="CHECKMARK", text="Approve")
            row.operator("artisan.reject", icon="X", text="Reject")

        layout.separator()
        row = layout.row(align=True)
        row.operator("artisan.probe_endpoint", icon="URL", text="Probe Endpoint")
        row.operator("artisan.open_prefs", icon="URL", text="Config")

        # checkpoint quick actions
        row = layout.row(align=True)
        row.operator("artisan.save_checkpoint", icon="FAKE_USER_ON", text="Checkpoint")

        # status + log
        layout.separator()
        layout.label(text=f"State: {state}   Iterations: {props.iteration}")
        box = layout.box()
        shown = props.logs[max(0, len(props.logs) - 12):]
        for item in shown:
            colb = box.column()
            colb.scale_y = 0.85
            split = colb.row().split(factor=1.0)
            split.label(text=_wrap(item.text))


def _wrap(text: str, width: int = 44) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


class VIEW3D_PT_artisan_model_config(bpy.types.Panel):
    """Collapsible Model Configuration section inside the Artisan tab.

    Draws the *same* AddonPreferences properties as the addon preferences
    page (shared via addon_prefs.draw_config_ui) — no duplicated state.
    """

    bl_label = "Model Configuration"
    bl_idname = "VIEW3D_PT_artisan_model_config"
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

class ARTISAN_OT_start_task(bpy.types.Operator):
    bl_idname = "artisan.start_task"
    bl_label = "Start Task"

    @classmethod
    def poll(cls, context):
        return True

    def execute(self, context):
        props = context.scene.artisan
        task = props.task.strip()
        if not task:
            self.report({"ERROR"}, "Enter a task first")
            return {"CANCELLED"}
        try:
            session = session_bridge.start_session(
                task, objective=props.objective.strip() or None)
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        props.status = session.state.value
        return {"FINISHED"}


class ARTISAN_OT_pause_task(bpy.types.Operator):
    bl_idname = "artisan.pause_task"
    bl_label = "Pause"

    def execute(self, context):
        session_bridge.pause()
        return {"FINISHED"}


class ARTISAN_OT_resume_task(bpy.types.Operator):
    bl_idname = "artisan.resume_task"
    bl_label = "Resume"

    def execute(self, context):
        session_bridge.resume()
        return {"FINISHED"}


class ARTISAN_OT_cancel_task(bpy.types.Operator):
    bl_idname = "artisan.cancel_task"
    bl_label = "Cancel"

    def execute(self, context):
        session_bridge.cancel()
        return {"FINISHED"}


class ARTISAN_OT_approve(bpy.types.Operator):
    bl_idname = "artisan.approve"
    bl_label = "Approve"

    def execute(self, context):
        session_bridge.approve()
        return {"FINISHED"}


class ARTISAN_OT_reject(bpy.types.Operator):
    bl_idname = "artisan.reject"
    bl_label = "Reject"

    def execute(self, context):
        session_bridge.reject()
        return {"FINISHED"}


class ARTISAN_OT_probe_endpoint(bpy.types.Operator):
    bl_idname = "artisan.probe_endpoint"
    bl_label = "Probe Endpoint"

    def execute(self, context):
        from ..llm.client import LLMClient
        prefs = addon_prefs.get_prefs()

        def work():
            try:
                info = LLMClient(prefs.to_llm_config()).probe()
            except Exception as exc:  # noqa: BLE001
                info = {"reachable": False, "error": str(exc)}
            _log_to_main_thread(f"Endpoint probe: {info}")

        import threading
        threading.Thread(target=work, daemon=True, name="artisan-probe").start()
        return {"FINISHED"}


class ARTISAN_OT_open_prefs(bpy.types.Operator):
    bl_idname = "artisan.open_prefs"
    bl_label = "Open Addon Preferences"

    def execute(self, context):
        import addon_utils

        # Ensure the addon is discoverable as an installed module so the
        # native preferences operator can navigate to its page.
        addon_utils.modules(refresh=False)
        if "blender_artisan" in addon_utils.addons_fake_modules:
            # Sets active_section='ADDONS', expands this addon's page,
            # filters the list, and opens the Preferences editor.
            bpy.ops.preferences.addon_show(module="blender_artisan")
        else:
            # Manual/script registration fallback: open the Add-ons page.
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


_PROBE_LOCK = __import__("threading").Lock()


def _log_to_main_thread(message: str) -> None:
    def apply():
        props = getattr(bpy.context.scene, "artisan", None)
        if props is not None:
            props.logs[-200:].append(message)
        return None
    try:
        bpy.app.timers.register(apply, first_interval=0.1)
    except Exception:  # noqa: BLE001
        pass


def _sync_ui() -> None:
    """Refresh scene props from the live session (called on state events)."""
    props = getattr(bpy.context.scene, "artisan", None)
    session = session_bridge.get_session()
    if props is None or session is None:
        return
    props.status = session.state.value
    props.iteration = session.iterations
    props.awaiting_approval = session.state == SessionState.AWAITING_APPROVAL
    if session.pending:
        props.pending_description = (
            f"{session.pending.name} {session.pending.arguments}")


# ---------------------------------------------------------------------------
# registration
# ---------------------------------------------------------------------------

_CLASSES = (
    ArtisanLogItem,
    ArtisanSceneProps,
    VIEW3D_PT_artisan,
    VIEW3D_PT_artisan_model_config,
    ARTISAN_OT_start_task,
    ARTISAN_OT_pause_task,
    ARTISAN_OT_resume_task,
    ARTISAN_OT_cancel_task,
    ARTISAN_OT_approve,
    ARTISAN_OT_reject,
    ARTISAN_OT_probe_endpoint,
    ARTISAN_OT_open_prefs,
    ARTISAN_OT_save_checkpoint,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.artisan = bpy.props.PointerProperty(type=ArtisanSceneProps)
    session_bridge.set_state_listener(_sync_ui)


def unregister():
    session_bridge.set_state_listener(None)
    if hasattr(bpy.types.Scene, "artisan"):
        del bpy.types.Scene.artisan
    for cls in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass