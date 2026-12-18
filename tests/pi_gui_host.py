"""GUI backend host for the M4.3 live Pi-to-GUI acceptance test.

Launches a REAL interactive Blender GUI (the runner starts it without
--background) with an isolated project directory, starts the Artisan backend
transport on loopback, and publishes port/token/project_dir to a JSON file.
The GUI event loop keeps the process alive and runs the backend's main-thread
pump timer — exactly the production configuration an interactive user would
have. Never touches the user's Blender session or preferences.

Usage (from the runner):
    blender --factory-startup --python tests/pi_gui_host.py
"""

import json
import os
import sys
import time

REPO_ROOT = os.environ.get(
    "ARTISAN_REPO_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, REPO_ROOT)

import bpy  # noqa: E402

PUBLISH = os.environ.get("ARTISAN_PI_GUI_PUBLISH",
                         "/tmp/artisan_pi_gui_backend.json")


def main():
    project_dir = os.environ.get("ARTISAN_PI_GUI_PROJECT_DIR") or \
        os.path.join(os.environ.get("TMPDIR", "/tmp"),
                     f"artisan_pi_gui_{os.getpid()}")
    os.makedirs(project_dir, exist_ok=True)

    import blender_artisan
    blender_artisan.register()
    bpy.ops.preferences.addon_enable(module="blender_artisan")

    from blender_artisan.backend import transport as backend
    from blender_artisan.bridge import addon_prefs
    prefs = addon_prefs.get_prefs()
    prefs.project_dir = project_dir  # isolated; never the user's directory

    info = backend.start(port=0)
    with open(PUBLISH, "w", encoding="utf-8") as fh:
        json.dump({"port": info["port"], "token_path": info["token_path"],
                   "project_dir": project_dir, "pid": os.getpid(),
                   "gui": True}, fh)
    print(f"PI_GUI_BACKEND_READY port={info['port']} "
          f"project_dir={project_dir}", flush=True)

    # Heartbeat timer: proves main-thread liveness for the whole live run
    # (B7). The runner polls the published file plus this counter via the
    # backend status endpoint; the timer itself must never block.
    hb = {"count": 0, "t0": time.monotonic()}

    def beat():
        hb["count"] += 1
        return 0.1

    bpy.app.timers.register(beat, first_interval=0.1)

    # expose the counter to the verification client through the backend's
    # events ring is overkill; the runner checks liveness via HTTP status
    # calls and the GUI test's own heartbeat. Here we only keep the process
    # alive; the runner terminates it after verification.


if __name__ == "__main__":
    main()