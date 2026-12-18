"""Authoritative schemas of the seven model-facing tools (M4 §3).

Single source of truth: extracted from the former agent/tools.py so the
backend owns them independently of any agent implementation. Operation
schemas are NOT defined here — they are derived from the operation registry
(see backend/service.py), never duplicated by hand.

Exactly seven tools. Modeling capability is reached through ``execute`` with
on-demand schema retrieval — the catalog never rides in the request.
"""

from __future__ import annotations

DISCOVER_TOOL = {
    "type": "function",
    "function": {
        "name": "discover",
        "description": (
            "Search the modeling API for available operations. Filter by namespace "
            "(e.g. mesh, sculpt, scene, render, checkpoint) or a free-text query. "
            "Always discover before executing an operation you have not used yet."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "namespace": {"type": "string", "description": "Optional namespace filter."},
                "query": {"type": "string", "description": "Optional free-text search terms."},
            },
        },
    },
}

DESCRIBE_TOOL = {
    "type": "function",
    "function": {
        "name": "describe",
        "description": (
            "Get the full typed parameter schema and description for one operation, "
            "plus the registry revision used for cache invalidation. Call before "
            "first use of any operation to learn exact parameter names."
        ),
        "parameters": {
            "type": "object",
            "properties": {"operation": {"type": "string"}},
            "required": ["operation"],
        },
    },
}

EXECUTE_TOOL = {
    "type": "function",
    "function": {
        "name": "execute",
        "description": (
            "Execute a modeling/scene operation by name with validated parameters. "
            "Returns a structured result: {ok, data | error}. Check `ok` before "
            "assuming anything succeeded. Destructive operations require explicit "
            "user approval; the backend pauses and requests it."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "operation": {"type": "string", "description": "Fully qualified operation name."},
                "parameters": {"type": "object", "description": "Operation parameters."},
            },
            "required": ["operation"],
        },
    },
}

INSPECT_TOOL = {
    "type": "function",
    "function": {
        "name": "inspect",
        "description": (
            "Inspect the current scene or a specific object: inventory, dimensions, "
            "topology stats, measured proportions and symmetry. Objective measurements "
            "you can reason about numerically."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Object name, or omit for full scene inventory.",
                },
            },
        },
    },
}

EVALUATE_TOOL = {
    "type": "function",
    "function": {
        "name": "evaluate",
        "description": (
            "Evaluate a target visually and/or geometrically. kind='renders' produces "
            "diagnostic views (image paths are returned; whether a model may see them "
            "is the external agent's vision-capability decision, reported honestly "
            "here). kind='metrics' computes measurements without rendering."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Object name to evaluate."},
                "kind": {"type": "string", "enum": ["renders", "metrics"]},
                "views": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional subset: front, side, rear, left, top, three_quarter.",
                },
            },
            "required": ["target", "kind"],
        },
    },
}

CHECKPOINT_TOOL = {
    "type": "function",
    "function": {
        "name": "checkpoint",
        "description": (
            "Manage scene checkpoints. action='save' captures the current scene state "
            "(do this before risky operations); action='list' enumerates checkpoints; "
            "action='restore' rolls back to a checkpoint (destructive, needs approval; "
            "an emergency pre-restore checkpoint is taken first and the result carries "
            "a transaction_id); action='restore_status' reports the durable outcome of "
            "restore transactions (pass transaction_id for one, omit for all)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["save", "list", "restore", "restore_status"]},
                "label": {"type": "string", "description": "Label when saving."},
                "checkpoint_id": {"type": "string", "description": "Checkpoint to restore."},
                "transaction_id": {"type": "string", "description": "Restore transaction to query (restore_status)."},
            },
            "required": ["action"],
        },
    },
}

FINISH_TOOL = {
    "type": "function",
    "function": {
        "name": "finish",
        "description": (
            "Record backend operation completion (or failure) for the project: what "
            "was built, what was verified, and known limitations. This is a backend "
            "operation record only — conversational task completion is owned by the "
            "external agent, which decides when to stop its own run."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "success": {"type": "boolean"},
                "summary": {"type": "string"},
            },
            "required": ["success", "summary"],
        },
    },
}

ALL_TOOLS = [
    DISCOVER_TOOL, DESCRIBE_TOOL, EXECUTE_TOOL, INSPECT_TOOL,
    EVALUATE_TOOL, CHECKPOINT_TOOL, FINISH_TOOL,
]

TOOL_NAMES = {t["function"]["name"] for t in ALL_TOOLS}