"""Blender bridge: the only package allowed to import bpy.

- addon_prefs:    endpoint/model configuration UI (AddonPreferences)
- services:       scene inspection, diagnostic rendering, checkpoints
- register_ops:   registers engine operations into the internal API
- session_bridge: main-thread timer driving the agent session
- ui:             sidebar panel
"""