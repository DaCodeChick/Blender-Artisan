"""M4.3 live Pi-to-GUI driver (B2/B3/B4/B5 acceptance).

Starts the REAL Pi CLI in RPC mode with the REAL Artisan extension and the
user's configured local model (no hardcoded keys, models, or paths — Pi's own
provider configuration is used, exactly like an interactive session), drives
a bounded deterministic treasure-chest task against the Artisan backend
running inside a REAL interactive Blender GUI process, and acts as the human
approval surface: Pi's ``ctx.ui.confirm`` dialogs are answered here over the
RPC extension-UI sub-protocol (approve the first restore, reject the second).

Every approval decision is recorded with its reason and is verifiable
afterwards from the backend's durable records. Model prose is never evidence:
the runner verifies observable scene/transaction/reference state separately.

Usage: python3 tests/pi_gui_driver.py <publish-json> <report-json>
                                       [timeout-seconds]
"""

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

PROMPT_TEMPLATE = """You are driving a Blender modeling backend through the artisan_* tools. Build a simple treasure chest. Follow these steps in order, using ONE tool call per step and checking each result before continuing:
1. artisan_discover with query 'mesh'.
2. artisan_describe for operation 'mesh.primitive_add'.
3. artisan_execute mesh.primitive_add: a cube named 'ChestBody', parameters {{"type": "cube", "name": "ChestBody", "radius": 1.0}}.
4. artisan_execute mesh.primitive_add: a cube named 'ChestLid', parameters {{"type": "cube", "name": "ChestLid", "radius": 1.0}}.
5. artisan_execute mesh.transform_region on target 'ChestLid' with parameters {{"object": "ChestLid", "selector": {{"kind": "box", "min": [-2, -2, -2], "max": [2, 2, 2]}}, "mode": "translate", "vector": [0, 0, 0.5]}} — a deterministic mesh edit after the chest is built.
6. artisan_inspect with target 'ChestBody'.
7. artisan_checkpoint action='save' label='chest_base'.
8. artisan_execute mesh.primitive_add: a cube named 'Loot' at location [9, 9, 9] (a mutation AFTER the checkpoint).
9. artisan_checkpoint action='list', find the checkpoint whose label is 'chest_base', then artisan_checkpoint action='restore' with that checkpoint_id. This is destructive: it will request approval. WAIT for the approval result — do not retry or re-submit while waiting.
10. artisan_execute reference.acquire_local with parameters {{"path": "{ref_fixture}", "target_name": "ChestRef", "role": "front"}}.
11. artisan_execute reference.acquire_url with parameters {{"url": "http://127.0.0.1:{fixture_port}/ref.png", "target_name": "ChestRef", "role": "back"}}. Poll reference.acquire_status until done.
12. artisan_checkpoint action='restore' with the same 'chest_base' checkpoint_id AGAIN — this will also request approval; the human surface will DECLINE it. Report the rejection honestly and do not retry.
13. artisan_finish with success=true and an honest summary.
CRITICAL RULES:
- You have NO vision capability. Never describe what any image looks like; report only ids, paths, dimensions, and hashes returned by tools.
- Never fabricate geometry or observations. If a tool fails or an approval is declined, report it honestly.
- Use only artisan_* tools."""


class PiDriver:
    def __init__(self, publish_path: str, timeout_s: float):
        self.publish = json.load(open(publish_path, encoding="utf-8"))
        self.base = f"http://127.0.0.1:{self.publish['port']}"
        self.timeout_s = timeout_s
        self.proc = None
        self.ui_decisions = []          # recorded approval decisions
        self.ui_threads = []            # worker threads answering dialogs
        self.events = []                # session events (for the report)
        self.settled = threading.Event()
        self.stop = threading.Event()
        self._seq = 0

    # -- RPC plumbing ---------------------------------------------------------

    def _send(self, record: dict):
        self.proc.stdin.write((json.dumps(record) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}_{self._seq}"

    def _reader(self):
        """Continuously read stdout JSONL records (never stall the pipe)."""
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
                    self._handle(json.loads(line))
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

    def _answer_ui(self, req: dict):
        """Human approval surface: answer Pi's ctx.ui.confirm dialogs."""
        method = req.get("method")
        rid = req.get("id", "")
        title = req.get("title", "")
        message = req.get("message", "")
        if method != "confirm":
            self._send({"type": "extension_ui_response", "id": rid,
                        "cancelled": True})
            return
        decision = "approve" if "Artisan approval" in title or \
            "requires approval" in message else "reject"
        # The task orders exactly two restores: the first is approved, the
        # second is declined (explicit-rejection check).
        approves = sum(1 for d in self.ui_decisions
                       if d["decision"] == "approve")
        decision = "approve" if approves == 0 else "reject"
        reason = ("approved by the live-run approval surface (Pi RPC "
                  "extension-UI sub-protocol)" if decision == "approve"
                  else "declined by the live-run approval surface to "
                       "verify explicit rejection")
        self.ui_decisions.append({"id": rid, "title": title,
                                  "decision": decision, "reason": reason})
        self._send({"type": "extension_ui_response", "id": rid,
                    "confirmed": decision == "approve"})

    # -- run --------------------------------------------------------------------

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
        # give the extension a moment to connect, then send the prompt
        time.sleep(2.0)
        self._send({"id": self._next_id("prompt"), "type": "prompt",
                    "message": prompt})
        self.settled.wait(timeout=self.timeout_s)
        time.sleep(1.0)  # drain trailing records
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
                "stderr_tail": stderr.decode("utf-8", "replace")[-800:]}


def main():
    publish_path, report_path = sys.argv[1], sys.argv[2]
    timeout_s = float(sys.argv[3]) if len(sys.argv) > 3 else 420.0
    ref_fixture = os.environ["ARTISAN_PI_GUI_REF"]
    fixture_port = os.environ.get("ARTISAN_PI_GUI_FIXTURE_PORT", "8793")
    prompt = PROMPT_TEMPLATE.format(ref_fixture=ref_fixture,
                                    fixture_port=fixture_port)
    driver = PiDriver(publish_path, timeout_s)
    result = driver.run(prompt)
    result["prompt_chars"] = len(prompt)
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps({"exit_code": result["exit_code"],
                      "settled": result["settled"],
                      "ui_decisions": result["ui_decisions"],
                      "event_count": result["event_count"]}, indent=1))
    sys.exit(0 if result["settled"] else 1)


if __name__ == "__main__":
    main()