"""Structured errors with stable, machine-readable codes.

Every failure surfaced to the agent carries an `code` the model can branch
on, a human `message`, and optional `details`. The harness never swallows
errors and never substitutes unrelated operations as fallbacks.
"""

from __future__ import annotations

from typing import Any, Optional


class ArtisanError(Exception):
    """Base class for all harness errors."""

    code = "E_ARTANISAN"

    def __init__(self, message: str, **details: Any):
        super().__init__(message)
        self.message = message
        self.details: dict = dict(details)

    def to_dict(self) -> dict:
        out = {"code": self.code, "message": self.message}
        if self.details:
            out["details"] = self.details
        return out


class ValidationError(ArtisanError):
    """Parameters failed schema validation before execution."""

    code = "E_VALIDATION"

    def __init__(self, message: str, errors: Optional[list] = None, **details: Any):
        super().__init__(message, **details)
        self.errors = errors or []

    def to_dict(self) -> dict:
        out = super().to_dict()
        if self.errors:
            out["details"]["errors"] = self.errors
        return out


class UnknownOperationError(ArtisanError):
    code = "E_UNKNOWN_OPERATION"


class PreconditionsError(ArtisanError):
    """Execution preconditions were not satisfied (e.g. object missing)."""

    code = "E_PRECONDITIONS"


class ExecutionError(ArtisanError):
    """The operation failed while running."""

    code = "E_EXECUTION"


class LLMError(ArtisanError):
    """Inference backend failure (network, HTTP status, malformed output)."""

    code = "E_LLM"


class LLMTransportError(LLMError):
    code = "E_LLM_TRANSPORT"


class LLMResponseError(LLMError):
    code = "E_LLM_RESPONSE"


class BudgetExceededError(ArtisanError):
    code = "E_BUDGET"


class CancelledError(ArtisanError):
    code = "E_CANCELLED"


def as_error_dict(exc: BaseException) -> dict:
    """Normalize any exception into the structured error envelope."""
    if isinstance(exc, ArtisanError):
        return exc.to_dict()
    return {"code": "E_UNEXPECTED", "message": f"{type(exc).__name__}: {exc}"}