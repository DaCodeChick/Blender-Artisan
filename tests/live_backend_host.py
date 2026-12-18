"""Headless backend host for live external-agent verification (M4 §17).

Starts the loopback transport with a real Blender context, publishes the port
and token path to a JSON file, and keeps the process alive with a bounded
pump timer. Used by tests/run_pi_live.sh; never touches the user's session.
"""

import json
import os
import sys
import tempfile
import time

REPO_ROOT = os.environ.get(
    "ARTISAN_REPO_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, REPO_ROOT)

import bpy  # noqa: E402

from blender_artisan.backend import transport as backend  # noqa: E402
from blender_artisan.backend.service import ModelingService  # noqa: E402
from blender_artisan.bridge import register_ops  # noqa: E402
from blender_artisan.bridge.services import (  # noqa: E402
    BlenderContext, CheckpointService, RenderService, SceneService,
)
from blender_artisan.core.project import ProjectState  # noqa: E402

PUBLISH = os.environ.get("ARTISAN_BACKEND_PUBLISH",
                         "/tmp/artisan_live_backend.json")


def main():
    project_dir = tempfile.mkdtemp(prefix="artisan_live_host_")
    project = ProjectState.load(project_dir)
    ctx = BlenderContext(
        scene=SceneService(), render=RenderService(project_dir),
        checkpoints=CheckpointService(project, project_dir),
        project=project, registry=register_ops.get_registry(),
        project_dir=project_dir, config={"vision": False})
    service = ModelingService(ctx)
    tr = backend.BackendTransport(service, project_dir, request_timeout=30.0)
    info = tr.start(bind="127.0.0.1", port=0)
    with open(PUBLISH, "w", encoding="utf-8") as fh:
        json.dump({"port": info["port"], "token_path": info["token_path"],
                   "project_dir": project_dir,
                   "pid": os.getpid()}, fh)
    print(f"BACKEND_HOST_READY port={info['port']}", flush=True)

    # Background Blender exits when the script ends; timers do not keep it
    # alive. Pump jobs on the main thread in an explicit loop instead — the
    # HTTP server runs on its own threads and enqueues; this thread executes.
    try:
        while True:
            try:
                tr._pump()
                # background hosts have no bpy event loop: acquisition
                # registration runs on the main thread via this poll
                from blender_artisan.bridge import acquisition as _acq
                _acq._poll_jobs()
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.1)
    except KeyboardInterrupt:  # pragma: no cover
        pass


if __name__ == "__main__":
    main()