"""LLM endpoint configuration — explicit capabilities, no model hardcoding.

Everything the harness relies on about an endpoint is declared here. When a
capability is unknown, the harness must degrade honestly (e.g. report that
visual evaluation is unavailable rather than pretending).
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class LLMConfig:
    # connection
    base_url: str = "http://localhost:1234/v1"   # OpenAI-compatible root
    api_key: str = ""                            # often ignored by local runtimes
    model: str = ""                              # user-supplied; never assumed
    # generation
    context_window: int = 8192
    max_output_tokens: int = 1024
    temperature: float = 0.2
    top_p: float = 1.0
    # capability declarations (set by the user; harness never guesses)
    supports_tools: bool = True
    supports_json_mode: bool = False
    supports_vision: bool = False
    supports_reasoning_effort: bool = False
    reasoning_effort: str = ""                   # e.g. "low"|"medium"|"high"|""
    supports_streaming: bool = True              # SSE streaming when available
    stream_include_usage: bool = False           # send stream_options.include_usage
                                                 # (strict endpoints reject it)
    # behavior
    request_timeout_s: float = 180.0
    connect_timeout_s: float = 10.0
    max_retries: int = 1

    def __post_init__(self):
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must be an http(s) URL")
        self.base_url = self.base_url.rstrip("/")
        if not self.base_url.endswith("/v1") and "/v1" not in self.base_url:
            # tolerate users pointing at the runtime root
            pass

    @property
    def chat_url(self) -> str:
        base = self.base_url
        if base.endswith("/chat/completions"):
            return base
        if not base.endswith("/v1"):
            base = base + "/v1"
        return base + "/chat/completions"

    def to_public_dict(self) -> dict:
        """Config without secrets — safe for logs and project files."""
        d = asdict(self)
        d.pop("api_key", None)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "LLMConfig":
        allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in allowed})