"""M6 Gate 5 live driver: real Pi + real Artisan extension + the user's
configured VLM, with the character sheet ATTACHED as a real image.

Unlike the M5 driver (text-only agent, measurement-driven), this gate
exercises the vision channel: the sheet PNG is attached to the RPC prompt
as a base64 image, the model sees it, and must submit its own
interpretation through sheet.report_observation (source=vision_model).
The brief states the workflow and the scale assumption; it does NOT state
the view roles, so any role claim is vision-derived and verifiable.

Model prose is never evidence: the runner verifies observable state
separately (pi_m6_verify.py).

Usage: python3 tests/pi_m6_driver.py <publish-json> <report-json>
       [timeout-seconds]
Env:   ARTISAN_M6_SHEET  path to the benchmark sheet PNG
"""

import base64
import json
import os
import subprocess
import sys
import threading
import time

REPO_ROOT = os.environ.get(
    "ARTISAN_REPO_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
EXTENSION = os.path.join(REPO_ROOT, "integrations", "pi", "artisan",
                         "index.ts")

PROMPT_TEMPLATE = """You are reconstructing an editable 3D character from a multi-view AI-generated reference sheet that carries a synthetic wireframe overlay. The sheet is ATTACHED to this message as an image: you have real vision capability for it. Use the artisan_* tools against the live Blender backend.

SHEET: {sheet_path} (do not read it from disk; you already see it attached)

WORKFLOW REQUIREMENTS (plan your own tool sequence; one tool call per step, check each result before continuing):
1. Call artisan_sheet_analyze with image_path="{sheet_path}" to get the deterministic view-region analysis (bboxes, color regions, wireframe candidates).
2. LOOK at the attached sheet yourself. Then submit YOUR OWN interpretation with artisan_sheet_report_observation for the four full-body regions you can see: kind="view_role", source="vision_model", region_label taken from the analyze output, content={{\\"role\\"}} naming the view you observe (front / three_quarter / side / rear), plus evidence={{\\"bbox\\"}} copied from the analyze bbox. Add at least two kind="component_candidate" observations (e.g. hat, hair, head, torso, skirt, boots) for parts you can identify. Only give a confidence value if you can state its basis.
3. Build at least TWO separate components (for example head and torso) as real meshes with artisan_mesh_loft. Declared scale assumption: character height = 1.6 world units; front view maps u=+X (right in the image) and d=-Z (down); world X=0 at the primary region's horizontal centre, world Z=0 at its bottom. Derive ring sizes from the analyze bboxes via world_per_pixel = 1.6 / region_height_px. Cap both ends. Keep components as SEPARATE objects.
4. Verify each built object with artisan_mesh_topology and report the numbers.
5. The illustrated wireframe overlay is a HYPOTHESIS, never authoritative: do not translate it directly into mesh edges and do not claim the overlay proves any 3D structure.
6. Save a checkpoint labeled 'm6_live'.
7. Call artisan_finish with success=true/false and an honest summary: which view roles you observed visually, which components you built, the topology numbers, and explicitly what you could NOT verify (no ground truth exists for this sheet).

CRITICAL RULES:
- Never fabricate observations or metrics. Visual claims must come from the attached image; numeric claims from tool results.
- If a tool fails, report the failure honestly.
- Use only artisan_* tools."""


class PiDriver:
    def __init__(self, publish_path: str, timeout_s: float):
        self.publish = json.load(open(publish_path, encoding="utf-8"))
        self.base = f"http://127.0.0.1:{self.publish['port']}"
        self.timeout_s = timeout_s
        self.proc = None
        self.ui_decisions = []
        self.events = []
        self.agent_text = []
        self.settled = threading.Event()
        self.stop = threading.Event()
        self._seq = 0

    def _send(self, record: dict):
        self.proc.stdin.write((json.dumps(record) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}_{self._seq}"

    @staticmethod
    def _extract_text(obj, out):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == "text" and isinstance(v, str):
                    out.append(v)
                else:
                    PiDriver._extract_text(v, out)
        elif isinstance(obj, list):
            for v in obj:
                PiDriver._extract_text(v, out)

    def _reader(self):
        buf = b""
        while not self.stop.is_set():
            try:
                chunk = self.proc.stdout.read(1)
            except (ValueError, OSError):
                break
            if not chunk:
                break
            if chunk == b"\n":
                line = buf.decode("utf-8", "replace").strip()
                buf = b""
                if line:
                    try:
                        self._handle(json.loads(line))
                    except json.JSONDecodeError:
                        pass
            else:
                buf += chunk

    def _handle(self, rec: dict):
        rtype = rec.get("type", "")
        if rtype == "extension_ui_request":
            threading.Thread(target=self._answer_ui, args=(rec,),
                             daemon=True).start()
        elif rtype == "agent_settled":
            self.settled.set()
        if rtype in ("agent_end", "turn_end", "tool_execution_end",
                     "message_end", "agent_start"):
            self.events.append({k: rec.get(k) for k in
                                ("type", "toolName", "isError", "level")
                                if k in rec})
        texts = []
        self._extract_text(rec, texts)
        for t in texts:
            if t.strip():
                self.agent_text.append(t)

    def _answer_ui(self, req: dict):
        method = req.get("method")
        rid = req.get("id", "")
        if method != "confirm":
            self._send({"type": "extension_ui_response", "id": rid,
                        "cancelled": True})
            return
        self.ui_decisions.append({
            "id": rid, "decision": "approve",
            "reason": ("pre-authorized by the M6 live-run brief "
                       "(checkpoint use is part of the workflow)")})
        self._send({"type": "extension_ui_response", "id": rid,
                    "confirmed": True})

    def run(self, prompt: str, image_path: str | None = None) -> dict:
        env = dict(os.environ)
        env["ARTISAN_BACKEND_URL"] = self.base
        env["ARTISAN_TOKEN_PATH"] = self.publish["token_path"]
        self.proc = subprocess.Popen(
            ["pi", "--mode", "rpc", "--no-session",
             "--no-extensions", "--no-mcp", "--no-skills",
             "--no-prompt-templates", "--no-context-files",
             "--no-builtin-tools", "-t", "artisan_*",
             "-e", EXTENSION],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, env=env, text=False)
        reader = threading.Thread(target=self._reader, daemon=True)
        reader.start()
        time.sleep(2.0)
        record = {"id": self._next_id("prompt"), "type": "prompt",
                  "message": prompt}
        if image_path:
            with open(image_path, "rb") as fh:
                data = base64.b64encode(fh.read()).decode("ascii")
            record["images"] = [{"type": "image", "data": data,
                                 "mimeType": "image/png"}]
        self._send(record)
        self.settled.wait(timeout=self.timeout_s)
        time.sleep(1.0)
        self.stop.set()
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        stderr = b""
        try:
            stderr = self.proc.stderr.read() or b""
        except (ValueError, OSError):
            pass
        return {"exit_code": self.proc.returncode,
                "settled": self.settled.is_set(),
                "ui_decisions": self.ui_decisions,
                "event_count": len(self.events),
                "agent_text": self.agent_text,
                "stderr_tail": stderr.decode("utf-8", "replace")[-800:]}


def main():
    publish_path, report_path = sys.argv[1], sys.argv[2]
    timeout_s = float(sys.argv[3]) if len(sys.argv) > 3 else 900.0
    sheet = os.environ.get("ARTISAN_M6_SHEET")
    if not sheet or not os.path.isfile(sheet):
        print("ARTISAN_M6_SHEET must point at the benchmark sheet PNG")
        sys.exit(2)
    prompt = PROMPT_TEMPLATE.format(sheet_path=sheet)
    driver = PiDriver(publish_path, timeout_s)
    result = driver.run(prompt, image_path=sheet)
    result["sheet"] = sheet
    result["prompt_chars"] = len(prompt)
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, ensure_ascii=False)
    print(f"M6_LIVE_DONE settled={result['settled']} "
          f"exit={result['exit_code']} events={result['event_count']} "
          f"text_blocks={len(result['agent_text'])}")


if __name__ == "__main__":
    main()