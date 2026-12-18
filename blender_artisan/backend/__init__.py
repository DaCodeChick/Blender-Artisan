"""Blender Artisan backend package (Milestone 4).

Agent-independent modeling backend: a versioned JSON protocol, a loopback
transport, and a service layer exposing the seven modeling tools without any
agent loop, LLM client, or chat UI. External agents (Pi first) own
conversation, reasoning, and model configuration; this package owns geometry,
references, evaluation, execution, authorization, cancellation, checkpoints,
persistence, and structured diagnostics.

Modules:
- protocol.py  — wire format, version negotiation, capabilities, error codes
- tooldefs.py  — authoritative schemas of the seven model-facing tools
- service.py   — ModelingService: tool dispatch over the registry (pure)
- client.py    — stdlib scripted client for tests and adapter parity
- transport.py — loopback HTTP transport + main-thread execution (bpy)
"""

from .protocol import (  # noqa: F401
    PROTOCOL_NAME, PROTOCOL_VERSION, ERROR_CODES, CAPABILITIES,
    encode_request, encode_response, decode_request, make_error,
)
from .tooldefs import ALL_TOOLS, TOOL_NAMES  # noqa: F401