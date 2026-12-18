"""M5 Stage E live driver: real Pi + real Artisan extension + real local model.

Drives a measurement-driven reconstruction of the M5 benchmark assembly
against the Artisan backend inside a REAL interactive Blender GUI. Unlike
the M4.3 acceptance driver, the prompt does NOT script the tool sequence:
the task brief states the workflow requirements, the fixture location and
contents, the acceptance thresholds, and the honesty rules — the model
plans and executes. A scripted replay does not satisfy Gate 3.

The fixture JSON (references + exact calibrations + classified
measurements + derived construction profiles + landmarks + constraints +
pre-registered thresholds) is embedded in the brief; the ground truth is
never mentioned or provided.

Pi's ctx.ui.confirm dialogs (checkpoint restores require approval per
M4.2) are answered here over the RPC extension-UI sub-protocol and
recorded with reasons. Model prose is never evidence: the runner verifies
observable state separately.

Usage: python3 tests/pi_m5_driver.py <publish-json> <report-json>
                                      [timeout-seconds]
"""

import json
import os
import re
import subprocess
import sys
import threading
import time

REPO_ROOT = os.environ.get(
    "ARTISAN_REPO_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
EXTENSION = os.path.join(REPO_ROOT, "integrations", "pi", "artisan",
                         "index.ts")

PROMPT_TEMPLATE = """You are reconstructing an editable 3D assembly from calibrated multi-view references, using the artisan_* tools against a live Blender backend. This is MEASUREMENT-DRIVEN reconstruction: every decision must come from numerical evidence returned by tools. You have NO vision capability — you cannot see, inspect, or describe any image. Never claim to observe anything visual; report only ids, paths, dimensions, hashes, and metrics returned by tools.

TASK FIXTURE (complete; the ground truth is hidden and must never be sought):
{fixture_json}

WORKFLOW REQUIREMENTS (plan your own tool sequence; one tool call per step, check each result before continuing):
1. Register the three references (front/left/right) from the fixture using reference.set with their EXACT calibration objects (copy them verbatim — they define the pixel space).
2. Build the three components Housing, Protrusion, BasePlate with mesh.loft using the fixture's construction_profiles (derived from the measurements; cap_start and cap_end true).
3. VERIFY against the references — this is mandatory, not optional:
   - silhouette.compare for EACH view (front/left/right) with parameters {{"reference_id": ..., "objects": ["Housing", "Protrusion", "BasePlate"], "role": ..., "normalized": false}} — the union projection is the assembly's silhouette.
   - landmark.check for EACH component (Housing, Protrusion, BasePlate).
   - mesh.topology for EACH component.
4. ACCEPTANCE: every view's IoU must meet its pre-registered threshold (never average views; the worst view governs), all mandatory landmark constraints must pass, and every component must be a closed single-component manifold with zero degenerate faces.
5. If any check fails: measure the discrepancy from the tool output, choose the SMALLEST correction that addresses the largest discrepancy, save a checkpoint BEFORE applying it, apply it, then re-verify. Never apply an unmeasured correction. Maximum 8 correction iterations; if the budget runs out, report the residual honestly.
6. Save a checkpoint labeled 'm5_final' when done.
7. Call artisan_finish with success=true/false and an honest, measurement-based summary: report the final per-view IoU numbers, landmark results, topology results, how many corrections you applied, and anything that did NOT meet threshold. Do not overstate.

CRITICAL RULES:
- Never read, guess, or reference any ground_truth file; it does not exist in your environment.
- Never fabricate geometry, observations, or metrics. If a tool fails, report the failure honestly.
- Use only artisan_* tools. Do not attempt file reads outside the tools."""


class PiDriver:
    def __init__(self, publish_path: str, timeout_s: float):
        self.publish = json.load(open(publish_path, encoding="utf-8"))
        self.base = f"http://127.0.0.1:{self.publish['port']}"
        self.timeout_s = timeout_s
        self.proc = None
        self.ui_decisions = []
        self.events = []
        self.agent_text = []          # captured assistant text (verification)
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
        """Recursively pull 'text' string fields out of an RPC record."""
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
        elif rtype in ("agent_end", "turn_end", "tool_execution_end",
                       "message_end", "agent_start"):
            self.events.append({k: rec.get(k) for k in
                                ("type", "toolName", "isError", "level")
                                if k in rec})
        if "message" in rtype or rtype == "message_end":
            texts = []
            self._extract_text(rec, texts)
            for t in texts:
                if t.strip():
                    self.agent_text.append(t)

    def _answer_ui(self, req: dict):
        """Approval surface: the M5 task brief pre-authorizes checkpoint
        use (including restores); every decision is recorded."""
        method = req.get("method")
        rid = req.get("id", "")
        title = req.get("title", "")
        message = req.get("message", "")
        if method != "confirm":
            self._send({"type": "extension_ui_response", "id": rid,
                        "cancelled": True})
            return
        self.ui_decisions.append({
            "id": rid, "title": title, "decision": "approve",
            "reason": ("pre-authorized by the M5 live-run task brief "
                       "(checkpoint use including restores is part of the "
                       "workflow)")})
        self._send({"type": "extension_ui_response", "id": rid,
                    "confirmed": True})

    def run(self, prompt: str) -> dict:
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
        self._send({"id": self._next_id("prompt"), "type": "prompt",
                    "message": prompt})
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
    timeout_s = float(sys.argv[3]) if len(sys.argv) > 3 else 600.0
    fixture_dir = os.environ["ARTISAN_M5_FIXTURE"]
    fixture = json.load(open(os.path.join(fixture_dir, "fixture.json"),
                             encoding="utf-8"))
    # keep the prompt bounded: the full fixture (measurements, profiles,
    # landmarks, constraints, thresholds) is the task's evidence base
    prompt = PROMPT_TEMPLATE.format(
        fixture_json=json.dumps(fixture, indent=1))
    driver = PiDriver(publish_path, timeout_s)
    result = driver.run(prompt)
    result["prompt_chars"] = len(prompt)
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps({"exit_code": result["exit_code"],
                      "settled": result["settled"],
                      "ui_decisions": len(result["ui_decisions"]),
                      "event_count": result["event_count"],
                      "agent_text_chars": sum(
                          len(t) for t in result["agent_text"])},
                     indent=1))
    sys.exit(0 if result["settled"] else 1)


if __name__ == "__main__":
    main()