#!/usr/bin/env python
"""M6 Stage-A probe: run sheet.analyze on a character sheet headlessly.

Usage (via run_m6_sheet_probe.sh):
    blender --background --factory-startup --python tests/m6_sheet_probe.py \
        -- <sheet_png_path> [output_dir]

Writes <output_dir>/sheet_analysis.json + crops and prints a compact
summary: region count, per-region primary role, uncertainty, segment /
color-region / landmark counts. This probe produces Gate-1 evidence; it
is deliberately separate from the benchmark reconstruction runners.
"""

import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(
    os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

import bpy  # noqa: E402

from blender_artisan.bridge import register_ops  # noqa: E402
from blender_artisan.bridge.services import (  # noqa: E402
    BlenderContext, CheckpointService, RenderService, SceneService,
)
from blender_artisan.core.project import ProjectState  # noqa: E402


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if not argv:
        print("usage: m6_sheet_probe.py -- <sheet.png> [output_dir]")
        sys.exit(2)
    sheet = argv[0]
    out_dir = argv[1] if len(argv) > 1 else "/tmp/artisan_m6_probe"
    os.makedirs(out_dir, exist_ok=True)

    project = ProjectState.load(out_dir)
    ctx = BlenderContext(
        scene=SceneService(),
        render=RenderService(out_dir),
        checkpoints=CheckpointService(project, out_dir),
        project=project,
        registry=register_ops.get_registry(),
        project_dir=out_dir,
        config={})
    register_ops.register_all()

    r = ctx.registry.execute(ctx, "sheet.analyze",
                             {"image_path": sheet, "max_dim": 640})
    if not r.ok:
        print(f"ANALYZE FAILED: {r.error}")
        sys.exit(1)
    data = r.data
    # analysis_path points into out_dir; keep a stable copy name
    src = data["analysis_path"]
    dst = os.path.join(out_dir, "sheet_analysis.json")
    if os.path.abspath(src) != os.path.abspath(dst):
        with open(src, "r", encoding="utf-8") as fh:
            payload = fh.read()
        with open(dst, "w", encoding="utf-8") as fh:
            fh.write(payload)
    print(f"sheet: {sheet}")
    print(f"sha256: {data['sheet_sha256']}")
    print(f"size: {data['size']}  analysis: {data['analysis_size']}  "
          f"scale: {data['scale']}")
    print(f"background: {data['background']}")
    print(f"regions: {data['region_count']}  "
          f"elapsed: {data['elapsed_seconds']}s")
    for reg in data["regions"]:
        c = reg["classification"]
        cands = ", ".join(f"{d['role']}:{d['score']}"
                          for d in c["candidates"])
        print(f"  [{c['label']}] {c['primary']:<20} "
              f"uncertain={str(c['uncertain']):<5} "
              f"bbox={reg['bbox']} area={reg['area']} "
              f"segs={reg['wireframe_segment_count']} "
              f"colors={reg['color_region_count']} "
              f"lms={reg['landmark_count']} | {cands}")
    print(f"analysis: {dst}")
    print(f"crops: {len(data['crops'])} files in "
          f"{os.path.join(out_dir, 'sheet_crops')}")


if __name__ == "__main__":
    main()