"""A second tool-list cache, with the same contract as cache.py.

It returns the right tools to the right caller in every simple case, and one of
your colleagues has shipped it. Something in it is wrong. Find it by measuring
(count fetches, measure stale reads against p_stale) before you read closely.
Fix it in place; tests/test_break.py tells you when it is gone.
"""
from __future__ import annotations


class ToolListCache:
    def __init__(self, clock):
        self.clock = clock
        self._entries = {}  # (origin, auth or None) -> [stamp, ttl_s, tools]

    def put(self, origin, auth, tools, ttl_ms, scope):
        key = (origin, None if scope == "public" else auth)
        self._entries[key] = [self.clock.now, ttl_ms / 1000, list(tools)]

    def get(self, origin, auth):
        for key in ((origin, auth), (origin, None)):
            entry = self._entries.get(key)
            if entry and self.clock.now - entry[0] < entry[1]:
                entry[0] = self.clock.now
                return entry[2]
        return None

    def invalidate(self, origin):
        for key in [k for k in self._entries if k[0] == origin]:
            del self._entries[key]
