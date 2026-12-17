"""Revision-keyed schema cache for the agent session (pure python).

`describe` results are cached per operation and keyed to the registry
revision, so a schema retrieved once is reused while the registry is
unchanged and dropped automatically when it changes. This is a cache of the
*authoritative* registry schema — never a competing definition — and it
never forces a redundant describe: a cache hit returns the same schema the
registry would return.
"""

from __future__ import annotations

from typing import Any, Tuple


class SchemaCache:
    def __init__(self, registry: Any) -> None:
        self._registry = registry
        self._entries: dict = {}
        self.hits = 0
        self.misses = 0

    def get(self, name: str) -> Tuple[dict, bool]:
        """Return (schema, cached). Raises whatever the registry raises."""
        revision = self._registry.revision
        entry = self._entries.get(name)
        if entry is not None and entry["revision"] == revision:
            self.hits += 1
            return entry["schema"], True
        schema = self._registry.describe(name)
        self._entries[name] = {"revision": revision, "schema": schema}
        self.misses += 1
        return schema, False

    def invalidate(self) -> None:
        self._entries.clear()

    def stats(self) -> dict:
        return {"cached_operations": len(self._entries),
                "registry_revision": self._registry.revision,
                "hits": self.hits, "misses": self.misses}