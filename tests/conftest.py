"""Pytest configuration.

tests/blender/* runs inside Blender's interpreter via run_blender_tests.sh,
not under plain pytest (no bpy module here).
"""

collect_ignore = ["blender"]