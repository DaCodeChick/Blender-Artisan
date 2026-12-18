"""ModelingService — the seven tools without any agent loop (M4 §3).

Pure Python: takes an injected BlenderContext (the same one the native
session used) and dispatches tool calls. Usable by deterministic tests with
stub contexts, by the loopback transport on Blender's main thread, and by
headless integrations — never constructs an AgentSession, never starts an
LLM request, never touches a chat editor.

Responsibility split (M4 §2): everything here is backend-owned (validation,
authorization classification, structured outcomes, progress). Conversation,
reasoning, budgets, and retries belong to external agents.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from . import tooldefs


class ModelingService:
    """Dispatches the seven model-facing tools over the operation registry."""

    def __init__(self, ctx, destructive_check: Optional[Callable[[str, dict], bool]] = None):
        self.ctx = ctx
        self.registry = ctx.registry
        self._destructive_check = destructive_check or self._default_destructive

    # -- tool surface -------------------------------------------------------

    def tools_list(self) -> List[dict]:
        return [t["function"] for t in tooldefs.ALL_TOOLS]

    def describe_operation(self, name: str) -> dict:
        """Authoritative operation schema + registry revision (no duplication:
        derived from the registry itself)."""
        schema = self.registry.describe(name)
        schema["registry_revision"] = self.registry.revision
        return schema

    def is_destructive(self, tool: str, arguments: dict) -> bool:
        try:
            return bool(self._destructive_check(tool, arguments))
        except Exception:  # noqa: BLE001 — fail closed toward asking
            return tool in ("execute", "checkpoint")

    # -- dispatch ------------------------------------------------------------

    def invoke(self, tool: str, arguments: dict,
               meta: Optional[dict] = None) -> dict:
        """Structured tool result with project history recording.

        Same result shapes the native session produced in M1-M3.1, so external
        agents and existing documentation stay valid. Mutating tools are
        recorded in the project history (best-effort) so the backend leaves an
        observable audit trail independent of any external agent's transcript.

        ``meta`` carries transport-level context (request_id, client) for
        durable records such as restore transactions; it never changes tool
        semantics.
        """
        result = self._invoke_dispatch(tool, arguments, meta or {})
        self._record_invoke(tool, arguments, result)
        return result

    def _record_invoke(self, tool: str, arguments: dict,
                       result: dict) -> None:
        try:
            if tool == "finish":
                return  # recorded by _finish itself
            from ..core.project import OpRecord
            if tool == "execute":
                self.ctx.project.record_op(OpRecord(
                    operation=arguments.get("operation", ""),
                    params=arguments.get("parameters") or {},
                    ok=bool(result.get("ok"))))
            elif tool == "checkpoint":
                self.ctx.project.record_op(OpRecord(
                    operation=f"checkpoint.{arguments.get('action', '')}",
                    params=arguments, ok=bool(result.get("ok"))))
            self.ctx.project.save()
        except Exception:  # noqa: BLE001 — recording never fails a call
            pass

    def _invoke_dispatch(self, tool: str, arguments: dict,
                         meta: Optional[dict] = None) -> dict:
        meta = meta or {}
        if tool == "discover":
            return {"ok": True, "operation": "discover", "data": {
                "namespaces": self.registry.namespaces(),
                "operations": self.registry.discover(
                    namespace=arguments.get("namespace"),
                    query=arguments.get("query")),
            }}
        if tool == "describe":
            try:
                return {"ok": True, "operation": "describe",
                        "data": self.describe_operation(arguments["operation"])}
            except Exception as exc:  # noqa: BLE001
                from ..core.errors import as_error_dict
                return {"ok": False, "operation": "describe",
                        "error": as_error_dict(exc)}
        if tool == "execute":
            op_name = arguments.get("operation", "")
            try:
                payload = self.registry.execute(
                    self.ctx, op_name,
                    arguments.get("parameters") or {}).to_dict()
            except Exception as exc:  # noqa: BLE001 — unknown op etc.
                from ..core.errors import as_error_dict
                return {"ok": False, "operation": op_name,
                        "error": as_error_dict(exc)}
            if not payload.get("ok"):
                err = payload.get("error") or {}
                if err.get("code") == "E_VALIDATION":
                    hint = self.registry.schema_summary(op_name)
                    if hint:
                        payload["schema_hint"] = hint
            return payload
        if tool == "inspect":
            target = arguments.get("target")
            try:
                if target:
                    data = self.ctx.scene.object_info(target)
                else:
                    data = self.ctx.scene.inventory()
                return {"ok": True, "operation": "inspect", "data": data}
            except Exception as exc:  # noqa: BLE001
                from ..core.errors import as_error_dict
                return {"ok": False, "operation": "inspect",
                        "error": as_error_dict(exc)}
        if tool == "evaluate":
            return self._evaluate(arguments)
        if tool == "checkpoint":
            return self._checkpoint(arguments, meta)
        if tool == "finish":
            return self._finish(arguments)
        from ..core.errors import as_error_dict
        return {"ok": False, "operation": tool,
                "error": as_error_dict(KeyError(f"unknown tool {tool!r}"))}

    # -- individual tools ------------------------------------------------------

    def _evaluate(self, arguments: dict) -> dict:
        from ..engine import metrics as gm
        target = arguments.get("target", "")
        kind = arguments.get("kind", "metrics")
        try:
            if kind == "metrics":
                info = self.ctx.scene.object_info(target)
                obj = self.ctx.scene.get_mesh(target)
                positions = [c for v in obj.data.vertices for c in v.co]
                data = {
                    "target": target,
                    "measurements": info,
                    "symmetry_x": gm.mirror_symmetry(positions, axis="x"),
                    "note": "geometric diagnostics only — no visual evaluation "
                            "performed",
                }
                try:
                    self.ctx.project.record_evaluation(
                        target, "metrics", data)
                    self.ctx.project.save()
                except Exception:  # noqa: BLE001 — recording never fails a call
                    pass
                return {"ok": True, "operation": "evaluate", "data": data}
            views = arguments.get("views") or ["front", "side", "three_quarter"]
            rendered = self.ctx.render.render_views(target, list(views),
                                                    resolution=512)
            data = {
                "target": target,
                "kind": "renders",
                "renders": rendered["renders"],
                "vision_evaluation": False,
                "note": "Renders written to disk; image paths returned. Whether "
                        "any model may view them is the external agent's "
                        "vision-capability decision — do not claim visual "
                        "evaluation from paths alone.",
            }
            return {"ok": True, "operation": "evaluate", "data": data}
        except Exception as exc:  # noqa: BLE001
            from ..core.errors import as_error_dict
            return {"ok": False, "operation": "evaluate",
                    "error": as_error_dict(exc)}

    def _checkpoint(self, arguments: dict,
                    meta: Optional[dict] = None) -> dict:
        meta = meta or {}
        action = arguments.get("action")
        try:
            if action == "save":
                data = self.ctx.checkpoints.save(arguments.get("label", "checkpoint"))
            elif action == "list":
                data = self.ctx.checkpoints.list()
            elif action == "restore":
                data = self.ctx.checkpoints.restore(
                    arguments["checkpoint_id"],
                    request_id=meta.get("request_id"),
                    client=meta.get("client"))
            elif action == "restore_status":
                data = self.ctx.checkpoints.restore_status(
                    arguments.get("transaction_id"))
            else:
                raise ValueError(f"unknown checkpoint action {action!r}")
            return {"ok": True, "operation": "checkpoint", "data": data}
        except Exception as exc:  # noqa: BLE001
            from ..core.errors import as_error_dict
            return {"ok": False, "operation": "checkpoint",
                    "error": as_error_dict(exc)}

    def _finish(self, arguments: dict) -> dict:
        """Backend operation record only (M4 §3): no conversational state
        machine; the external agent owns conversational completion."""
        success = bool(arguments.get("success", False))
        summary = str(arguments.get("summary", ""))
        try:
            from ..core.project import OpRecord
            self.ctx.project.record_op(OpRecord(
                operation="finish", params=arguments, ok=success))
            self.ctx.project.save()
        except Exception:  # noqa: BLE001 — record best-effort, never fail the call
            pass
        return {"ok": True, "operation": "finish", "data": {
            "completed": success,
            "scope": "backend_operation",
            "summary": summary,
            "note": "Backend operation record written to the project. "
                    "Conversational task completion is owned by the external "
                    "agent; this call does not end any agent run.",
        }}

    # -- helpers ---------------------------------------------------------------

    def _default_destructive(self, tool: str, arguments: dict) -> bool:
        if tool == "checkpoint":
            return arguments.get("action") == "restore"
        if tool == "execute":
            try:
                return bool(self.registry.get(
                    arguments.get("operation", "")).destructive)
            except Exception:  # noqa: BLE001 — unknown op: not destructive
                return False
        return False