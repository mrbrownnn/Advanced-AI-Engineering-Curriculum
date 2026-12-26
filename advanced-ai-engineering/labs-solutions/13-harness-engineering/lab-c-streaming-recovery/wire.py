"""Scripted event streams, a fault-injecting provider and a simulated clock. Provided.

Wire format (server-sent events, UTF-8, "\n" line ends): lines "id: N", "event: TYPE",
"data: JSON", then a blank line. An event still incomplete at end of stream is discarded.
Event IDs count 1, 2, 3, ... within one response.

Types and data:
  tool_call.start {index, id, name}    tool_call.delta {index, delta}
  tool_call.done {index}               text.delta {delta}
  refusal {reason}                     error {class}
  response.completed {}                response.incomplete {reason}   (output limit)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Event:
    id: int
    type: str
    data: dict


def encode_event(e: Event) -> bytes:
    data = json.dumps(e.data, ensure_ascii=False, separators=(",", ":"))
    return f"id: {e.id}\nevent: {e.type}\ndata: {data}\n\n".encode()


def encode(events) -> bytes:
    return b"".join(encode_event(e) for e in events)


def numbered(pairs) -> list:
    """[(type, data), ...] -> events with IDs 1..n."""
    return [Event(i, t, d) for i, (t, d) in enumerate(pairs, 1)]


def two_calls() -> list:
    """The Lesson 13.4 fixture: two parallel tool calls, interleaved."""
    return numbered([
        ("tool_call.start", {"index": 0, "id": "call_a", "name": "lookup_city"}),
        ("tool_call.start", {"index": 1, "id": "call_b", "name": "get_weather"}),
        ("tool_call.delta", {"index": 0, "delta": '{"city":"Đà'}),
        ("tool_call.delta", {"index": 1, "delta": '{"unit":'}),
        ("tool_call.delta", {"index": 0, "delta": ' Nẵng"}'}),
        ("tool_call.delta", {"index": 1, "delta": '"C"}'}),
        ("tool_call.done", {"index": 0}),
        ("tool_call.done", {"index": 1}),
        ("response.completed", {})])


def split(data: bytes, cuts) -> list:
    """Cut bytes at the given sorted offsets (0 < offset < len)."""
    edges = [0, *cuts, len(data)]
    return [data[a:b] for a, b in zip(edges, edges[1:])]


class SimClock:
    def __init__(self):
        self.now = 0.0  # milliseconds

    def sleep(self, ms: float):
        assert ms >= 0, "cannot sleep a negative time"
        self.now += ms


@dataclass
class AttemptResult:
    status: int | None                 # HTTP status; None = no response
    chunks: list = field(default_factory=list)
    retry_after_ms: float | None = None
    tokens: int = 0                    # billed tokens of this attempt
    timed_out: bool = False
    cancelled: bool = False            # the caller cancelled during this attempt


# name -> (status, latency_ms, billed tokens)
FAULTS = {
    "ok": (200, 800, 100), "auth": (401, 50, 0), "connect_error": (None, 100, 0),
    "rate_limit": (429, 50, 0), "overload": (503, 200, 0), "hang": (200, 60_000, 100),
    "disconnect": (200, 500, 60), "duplicate": (200, 800, 100), "reorder": (200, 800, 100),
    "no_terminal": (200, 800, 100), "length": (200, 900, 100), "refusal": (200, 300, 20),
    "bad_schema": (200, 800, 100), "semantic": (200, 800, 100)}


def _events(fault, max_output_tokens):
    city = {"bad_schema": '{"town":"Đà Nẵng"}', "semantic": '{"city":"Huế"}'}.get(fault, '{"city":"Đà Nẵng"}')
    if fault == "refusal":
        return numbered([("refusal", {"reason": "policy"})])
    pairs = [("tool_call.start", {"index": 0, "id": "call_a", "name": "lookup_city"}),
             ("tool_call.delta", {"index": 0, "delta": city[:9]}),
             ("tool_call.delta", {"index": 0, "delta": city[9:]}),
             ("tool_call.done", {"index": 0}), ("response.completed", {})]
    if fault == "length" and max_output_tokens < 200:
        pairs = pairs[:2] + [("response.incomplete", {"reason": "length"})]
    ev = numbered(pairs)
    if fault == "disconnect":
        ev = ev[:2]
    if fault == "no_terminal":
        ev = ev[:-1]
    if fault == "duplicate":
        ev = ev[:3] + [ev[2]] + ev[3:]
    if fault == "reorder":
        ev[1], ev[2] = ev[2], ev[1]
    return ev


class ScriptedProvider:
    """Each attempt consumes the next fault name; the last one repeats.

    consumer_ms models a slow consumer (added per stream chunk). cancel_at is an
    absolute clock time at which the caller cancels. A client-side timeout or cancel
    does not stop provider billing.
    """

    def __init__(self, script, *, chunk=7, retry_after_ms=1000, consumer_ms=0, cancel_at=None):
        self.script, self.chunk, self.retry_after_ms = list(script), chunk, retry_after_ms
        self.consumer_ms, self.cancel_at = consumer_ms, cancel_at
        self.calls = []                # (start_ms, timeout_ms, max_output_tokens, fault)

    def attempt(self, clock: SimClock, timeout_ms: float, max_output_tokens: int = 128) -> AttemptResult:
        fault = self.script[min(len(self.calls), len(self.script) - 1)]
        self.calls.append((clock.now, timeout_ms, max_output_tokens, fault))
        status, latency, tokens = FAULTS[fault]
        chunks = []
        if status == 200:
            data = encode(_events(fault, max_output_tokens))
            chunks = split(data, range(self.chunk, len(data), self.chunk))
            latency += self.consumer_ms * len(chunks)
        duration = min(latency, timeout_ms)
        if self.cancel_at is not None and self.cancel_at < clock.now + duration:
            clock.sleep(max(0, self.cancel_at - clock.now))
            return AttemptResult(status, chunks[: len(chunks) // 2], tokens=tokens, cancelled=True)
        clock.sleep(duration)
        if latency > timeout_ms:
            return AttemptResult(None, chunks[: len(chunks) // 2], tokens=tokens, timed_out=True)
        return AttemptResult(status, chunks, self.retry_after_ms if fault == "rate_limit" else None, tokens)
