"""Corrected version of starter/bugged_cache.py."""
from __future__ import annotations


class ToolListCache:
    def __init__(self, clock):
        self.clock = clock
        self._entries = {}  # (origin, auth or None) -> (expires_at, tools)

    def put(self, origin, auth, tools, ttl_ms, scope):
        key = (origin, None if scope == "public" else auth)
        self._entries[key] = (self.clock.now + ttl_ms / 1000, list(tools))

    def get(self, origin, auth):
        for key in ((origin, auth), (origin, None)):
            entry = self._entries.get(key)
            if entry and self.clock.now < entry[0]:
                return entry[1]
        return None

    def invalidate(self, origin):
        for key in [k for k in self._entries if k[0] == origin]:
            del self._entries[key]
