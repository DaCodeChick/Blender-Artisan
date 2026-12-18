"""Blender bridge: the only package allowed to import bpy.

- addon_prefs:    backend transport configuration UI (AddonPreferences)
- services:       scene inspection, diagnostic rendering, checkpoints
- register_ops:   registers engine operations into the internal API
- acquisition:    guarded reference acquisition (local/URL/artifact/crop)
- documents:      optional PDF/document handlers (lazy dependency)
- ui:             minimal backend control panel (status, approvals, logs)
"""