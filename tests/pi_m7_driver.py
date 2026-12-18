"""M7 Gate 5 live driver: real Pi + real Artisan extension + the user's
configured VLM, with the character sheet ATTACHED as a real image.

Exercises the M7 contour-driven workflow end to end: the VLM observes the
sheet, then drives ``mesh.loft_contour`` (cross-sections derived from
measured contours, not a flat projection) through the live backend via
``artisan_execute``, verifies topology, checkpoints, and finishes honestly.

No scripted replay: every operation is a real tool call, recorded in the
backend audit trail (project history) and verified independently by
pi_m7_verify.py against observable state. Model prose is never evidence.

Usage: python3 tests/pi_m7_driver.py <publish-json> <report-json>
       [timeout-seconds]
Env:   ARTISAN_M7_SHEET  path to the benchmark sheet PNG
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pi_m6_driver import PiDriver  # reuse RPC / image / event machinery


PROMPT_TEMPLATE = """You are reconstructing an editable 3D character from a multi-view AI-generated reference sheet that carries a synthetic wireframe overlay. The sheet is ATTACHED to this message as a real image: you have genuine vision capability for it. Use the artisan_* tools against the live Blender backend.

SHEET: {sheet_path} (do not read it from disk; you already see it attached)

WORKFLOW REQUIREMENTS (plan your own tool sequence; one tool call per step, check each result before continuing):
1. Call artisan_execute with operation "sheet.analyze" and image_path="{sheet_path}" to get the deterministic view-region analysis (region bboxes, color regions, wireframe candidates).
2. LOOK at the attached sheet yourself. Then submit YOUR OWN interpretation with artisan_sheet_report_observation (source="vision_model"): kind="view_role" for the full-body regions you can see (naming front / three_quarter / side / rear), each with evidence.bbox copied from the analyze output, plus at least two kind="component_candidate" observations (e.g. hat, head, torso, skirt, boots). Only give a confidence value if you can state its basis.
3. Call artisan_describe for operation "mesh.loft_contour" to learn its exact parameter names, then build at least TWO separate components with artisan_execute operation "mesh.loft_contour". Derive the calibration yourself: character height = 1.6 world units; front view maps u=+X and d=-Z; world X=0 at the primary region's horizontal centre and world Z=0 at its bottom; world_units_per_pixel = 1.6 / primary_region_height_px. Use front_region / side_region / component_bbox values taken from the analyze output, and a distinct "name" per component. Keep components as SEPARATE objects.
4. Verify each built object with artisan_execute operation "mesh.topology" and report the numbers.
5. The illustrated wireframe overlay is a HYPOTHESIS, never authoritative: do not translate it directly into mesh edges and do not claim it proves any 3D structure.
6. Save a checkpoint labeled 'm7_live'.
7. Call artisan_finish with success=true/false and an honest summary: which view roles you observed visually, which components you built with loft_contour, the topology numbers, and explicitly what you could NOT verify (no ground truth exists for this sheet).

CRITICAL RULES:
- Never fabricate observations or metrics. Visual claims come from the attached image; numeric claims from tool results.
- If a tool fails, report the failure honestly and continue with what you can.
- Use only artisan_* tools."""


class M7Driver(PiDriver):
    def _answer_ui(self, req):
        method = req.get("method")
        rid = req.get("id", "")
        if method != "confirm":
            self._send({"type": "extension_ui_response", "id": rid,
                        "cancelled": True})
            return
        self.ui_decisions.append({
            "id": rid, "decision": "approve",
            "reason": ("pre-authorized by the M7 live-run brief "
                       "(checkpoint use is part of the workflow)")})
        self._send({"type": "extension_ui_response", "id": rid,
                    "confirmed": True})


def main():
    publish_path, report_path = sys.argv[1], sys.argv[2]
    timeout_s = float(sys.argv[3]) if len(sys.argv) > 3 else 900.0
    sheet = os.environ.get("ARTISAN_M7_SHEET")
    if not sheet or not os.path.isfile(sheet):
        print("ARTISAN_M7_SHEET must point at the benchmark sheet PNG")
        sys.exit(2)
    prompt = PROMPT_TEMPLATE.format(sheet_path=sheet)
    driver = M7Driver(publish_path, timeout_s)
    result = driver.run(prompt, image_path=sheet)
    result["sheet"] = sheet
    result["prompt_chars"] = len(prompt)
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, ensure_ascii=False)
    print(f"M7_LIVE_DONE settled={result['settled']} "
          f"exit={result['exit_code']} events={result['event_count']} "
          f"text_blocks={len(result['agent_text'])}")


if __name__ == "__main__":
    main()