"""Addon preferences: endpoint + capability configuration.

Capabilities are explicit user declarations; the harness never guesses
them. API key is a PASSWORD property and is excluded from all logs and
project files (see LLMConfig.to_public_dict).
"""

from __future__ import annotations

import bpy
from bpy.props import (BoolProperty, FloatProperty, IntProperty, StringProperty)

from ..llm.config import LLMConfig

bl_idname = __name__.rsplit(".", 1)[-1]


class ArtisanPreferences(bpy.types.AddonPreferences):
    bl_idname = "blender_artisan"

    # endpoint
    base_url: StringProperty(
        name="Base URL", default="http://localhost:1234/v1",
        description="OpenAI-compatible endpoint root (LM Studio, oMLX, etc.)")
    model: StringProperty(name="Model", default="",
                          description="Model identifier as served by the endpoint")
    api_key: StringProperty(
        name="API Key", default="", subtype="PASSWORD",
        description="Optional; never logged or written to project files")

    # capabilities (explicit declarations)
    supports_tools: BoolProperty(name="Supports tool calling", default=True)
    supports_json_mode: BoolProperty(name="Supports JSON mode", default=False)
    supports_vision: BoolProperty(
        name="Supports vision (images)", default=False,
        description="Enable only if the served model actually accepts images")
    supports_reasoning_effort: BoolProperty(name="Supports reasoning effort", default=False)
    reasoning_effort: StringProperty(name="Reasoning effort", default="")
    supports_streaming: BoolProperty(
        name="Supports streaming (SSE)", default=True,
        description="Use incremental SSE streaming for live output; "
                    "disable if the endpoint mishandles stream=true")
    stream_include_usage: BoolProperty(
        name="Request usage in stream (include_usage)", default=False,
        description="Send stream_options.include_usage — some strict "
                    "endpoints reject unknown options")

    # generation
    context_window: IntProperty(name="Context window", default=8192, min=512, max=1048576)
    max_output_tokens: IntProperty(name="Max output tokens", default=1024, min=64, max=131072)
    temperature: FloatProperty(name="Temperature", default=0.2, min=0.0, max=2.0)
    request_timeout: FloatProperty(name="Request timeout (s)", default=180.0, min=5.0, max=3600.0)

    # harness behavior
    approve_destructive: BoolProperty(
        name="Approve destructive operations", default=True,
        description="Pause and ask before destructive operations (delete, restore)")
    project_dir: StringProperty(
        name="Project directory", default="",
        description="Where project state/checkpoints/renders are stored. "
                    "Empty = '<blend dir>/.artisan' (or temp dir for unsaved files)")

    def to_llm_config(self) -> LLMConfig:
        return LLMConfig(
            base_url=self.base_url,
            api_key=self.api_key,
            model=self.model,
            context_window=self.context_window,
            max_output_tokens=self.max_output_tokens,
            temperature=self.temperature,
            supports_tools=self.supports_tools,
            supports_json_mode=self.supports_json_mode,
            supports_vision=self.supports_vision,
            supports_reasoning_effort=self.supports_reasoning_effort,
            reasoning_effort=self.reasoning_effort,
            supports_streaming=self.supports_streaming,
            stream_include_usage=self.stream_include_usage,
            request_timeout_s=self.request_timeout,
        )

    def draw(self, context):
        draw_config_ui(self.layout, self)


def draw_config_ui(layout, prefs: "ArtisanPreferences") -> None:
    """Shared config UI — used by both the addon preferences page and the
    sidebar Model Configuration section, so there is exactly one copy of
    the configuration state (the AddonPreferences properties)."""
    col = layout.column(align=True)

    box = col.box()
    box.label(text="Inference Endpoint")
    box.prop(prefs, "base_url")
    box.prop(prefs, "model")
    box.prop(prefs, "api_key")
    note = box.row()
    note.label(text="API key is never logged or saved.",
               icon="INFO")

    box = col.box()
    box.label(text="Model Capabilities")
    box.prop(prefs, "supports_tools")
    box.prop(prefs, "supports_json_mode")
    box.prop(prefs, "supports_vision")
    box.prop(prefs, "supports_reasoning_effort")
    box.prop(prefs, "supports_streaming")
    if prefs.supports_streaming:
        box.prop(prefs, "stream_include_usage")
    if prefs.supports_reasoning_effort:
        box.prop(prefs, "reasoning_effort")
    cap_note = box.row()
    cap_note.label(text="Declare only supported capabilities.", icon="INFO")

    box = col.box()
    box.label(text="Generation")
    box.prop(prefs, "context_window")
    box.prop(prefs, "max_output_tokens")
    box.prop(prefs, "temperature")
    box.prop(prefs, "request_timeout")

    box = col.box()
    box.label(text="Harness")
    box.prop(prefs, "approve_destructive")
    box.prop(prefs, "project_dir")


def get_prefs() -> ArtisanPreferences:
    addon = bpy.context.preferences.addons.get("blender_artisan")
    if addon is None:
        raise RuntimeError("blender_artisan addon is not enabled")
    return addon.preferences


def register():
    bpy.utils.register_class(ArtisanPreferences)


def unregister():
    bpy.utils.unregister_class(ArtisanPreferences)