"""Generic tool schemas exposed to the language model.

Exactly seven tools. Modeling capability is reached through `execute` with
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
            "Get the full typed parameter schema and description for one operation. "
            "Call before first use of any operation to learn exact parameter names."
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
            "assuming anything succeeded. Destructive operations may require user "
            "approval; the harness will pause and ask."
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
            "diagnostic views (images are attached if the model supports vision; if not, "
            "the harness reports this honestly and you get geometry metrics only). "
            "kind='metrics' computes measurements without rendering."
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
            "action='restore' rolls back to a checkpoint (destructive, needs approval)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["save", "list", "restore"]},
                "label": {"type": "string", "description": "Label when saving."},
                "checkpoint_id": {"type": "string", "description": "Checkpoint to restore."},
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
            "Declare the task complete (or failed). Summarize what was built, what "
            "was verified, and any known limitations. Only call when the objective "
            "is genuinely met or irrecoverably blocked."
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