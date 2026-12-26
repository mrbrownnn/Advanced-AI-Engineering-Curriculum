"""Wire shapes, simulated clock, in-memory transport, and change generators. Provided.

This is a MOCK. Method names, the two `_meta` keys, `-32022` with
`data.supported`, `resultType`, `ttlMs`, and `cacheScope` follow Lessons 38.2 and
38.4. Everything else about the message shapes is a choice made for this lab,
including the use of JSON-RPC's -32601 / -32602 codes. Do not treat it as the
protocol's schema.
"""
from __future__ import annotations

import heapq
import itertools
import random

MODERN, LEGACY = "2026-07-28", "2025-11-25"
PV_KEY = "io.modelcontextprotocol/protocolVersion"
CAPS_KEY = "io.modelcontextprotocol/clientCapabilities"
METHOD_NOT_FOUND, INVALID_PARAMS, UNSUPPORTED_VERSION = -32601, -32602, -32022
LIST_CHANGED = "notifications/tools/list_changed"


def request(rid, method: str, params: dict | None = None, version: str | None = MODERN) -> dict:
    """A JSON-RPC request. version=None builds a legacy request without `_meta`."""
    params = dict(params or {})
    if version is not None:
        params["_meta"] = {PV_KEY: version, CAPS_KEY: {}}
    return {"jsonrpc": "2.0", "id": rid, "method": method, "params": params}


def ok(rid, payload: dict) -> dict:
    return {"jsonrpc": "2.0", "id": rid, "result": {"resultType": "complete", **payload}}


def err(rid, code: int, message: str, data: dict | None = None) -> dict:
    e = {"code": code, "message": message}
    if data is not None:
        e["data"] = data
    return {"jsonrpc": "2.0", "id": rid, "error": e}


class SimClock:
    """Time in seconds. Nothing sleeps: advance_to runs due callbacks in order."""

    def __init__(self):
        self.now = 0.0
        self._q, self._seq = [], itertools.count()

    def call_at(self, t: float, fn) -> None:
        heapq.heappush(self._q, (t, next(self._seq), fn))

    def advance_to(self, t: float) -> None:
        while self._q and self._q[0][0] <= t:
            due, _, fn = heapq.heappop(self._q)
            self.now = max(self.now, due)
            fn()
        self.now = max(self.now, t)


class StreamDropped(Exception):
    """The response was lost. The server may or may not have acted."""


class Transport:
    """Connects one client to one server object with handle(message, auth, notify)."""

    def __init__(self, server, clock: SimClock, notify_delay_s: float = 0.0,
                 notify_loss: float = 0.0, seed: int = 0):
        self.server, self.clock = server, clock
        self.origin = server.origin
        self.notify_delay_s, self.notify_loss = notify_delay_s, notify_loss
        self._rng = random.Random(seed)
        self.drop_next = 0          # drop the responses of the next n requests AFTER the server ran them
        self.log: list[dict] = []   # every request sent

    def send(self, message: dict, auth: str = "anon", on_notify=None) -> dict:
        self.log.append(message)
        notify = None
        if on_notify is not None:
            def notify(note):
                if self._rng.random() >= self.notify_loss:
                    self.clock.call_at(self.clock.now + self.notify_delay_s, lambda: on_notify(note))
        response = self.server.handle(message, auth, notify)
        if self.drop_next > 0:
            self.drop_next -= 1
            raise StreamDropped(message["method"])
        return response


def poisson_changes(rate_per_s: float, horizon_s: float, seed: int) -> list[float]:
    """Change times with a constant rate."""
    rng, t, out = random.Random(seed), 0.0, []
    while True:
        t += rng.expovariate(rate_per_s)
        if t >= horizon_s:
            return out
        out.append(t)


def bursty_changes(rate_per_s: float, horizon_s: float, seed: int,
                   burst_size: int = 5, burst_span_s: float = 30.0) -> list[float]:
    """Same mean rate, but changes arrive in bursts (several edits in one deploy)."""
    rng = random.Random(seed + 1)
    starts = poisson_changes(rate_per_s / burst_size, horizon_s, seed)
    return sorted(t for s in starts for t in (s + rng.uniform(0, burst_span_s) for _ in range(burst_size))
                  if t < horizon_s)


def make_tools(n: int = 6, tokens: int = 1000) -> list[dict]:
    """n tools. "write": True marks a tool that has an effect. "tokens" is its stated size."""
    return [{"name": f"tool_{i:02d}", "description": f"Synthetic tool number {i}.", "tokens": tokens,
             "write": i == 0, "inputSchema": {"type": "object", "properties": {}}} for i in range(n)]
