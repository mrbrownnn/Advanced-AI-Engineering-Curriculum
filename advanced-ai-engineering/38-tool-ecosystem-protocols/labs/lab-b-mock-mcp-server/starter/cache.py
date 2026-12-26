"""Client-side tool-list cache (Lessons 38.2 and 38.4). Fill the TODOs.

Rules
  - scope "private": the entry belongs to (origin, auth). Never serve it to
    another authorization context. Scope "public": shared by every auth of origin.
  - An entry is usable while clock.now < fetch time + ttl_ms / 1000. ttl_ms = 0
    means it is never served from cache.
  - invalidate(origin) drops every entry of that origin.
"""
from __future__ import annotations


class ToolListCache:
    def __init__(self, clock):
        self.clock = clock

    def put(self, origin: str, auth: str, tools: list[dict], ttl_ms: int, scope: str) -> None:
        raise NotImplementedError("HINT: TODO: which parts of the request belong in the key?")

    def get(self, origin: str, auth: str) -> list[dict] | None:
        """The cached tools, or None on a miss or expiry."""
        raise NotImplementedError("HINT: TODO")

    def invalidate(self, origin: str) -> None:
        raise NotImplementedError("HINT: TODO")
