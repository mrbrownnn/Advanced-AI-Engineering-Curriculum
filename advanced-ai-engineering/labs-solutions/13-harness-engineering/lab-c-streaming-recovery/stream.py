"""Framer (bytes -> events) and assembler (events -> logical objects)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from wire import Event


@dataclass
class Call:
    call_id: str
    name: str
    arguments_text: str = ""
    state: str = "started"           # "started" | "partial" | "complete"
    arguments: dict | None = None    # set only when complete


@dataclass
class Response:
    terminal: str                    # "complete"|"truncated"|"cancelled"|"refused"|"failed"
    calls: dict = field(default_factory=dict)   # index -> Call
    text: str = ""
    reason: str | None = None


class Framer:
    """Incremental decoder. feed() accepts any byte chunk, including one that ends
    inside a multibyte character, and returns the events completed by it, in order.
    An event is dispatched at its blank line. Whatever is incomplete when the stream
    ends is never dispatched.
    """

    def __init__(self):
        self.buf = b""

    def feed(self, chunk: bytes) -> list:
        self.buf += chunk
        *blocks, self.buf = self.buf.split(b"\n\n")
        events = []
        for block in blocks:
            fields = {}
            for line in block.decode("utf-8").split("\n"):
                name, _, value = line.partition(":")
                value = value.removeprefix(" ")
                fields[name] = fields[name] + "\n" + value if name in fields else value
            if "data" in fields:
                events.append(Event(int(fields["id"]), fields["event"], json.loads(fields["data"])))
        return events


class Assembler:
    """Fold events into a Response. Fail closed.

    apply(event) rules:
    - A redelivered event (same id, same content) is ignored. Same id with other
      content, a skipped id or an older unseen id: failed.
    - tool_call.delta/done must name a started, not yet complete index; start must be new.
    - done parses the arguments; they must be a JSON object, else failed.
    - response.completed with every call complete: complete (else failed).
    - response.incomplete: truncated. refusal: refused. error: failed.
    - Any new event after a terminal state: failed. "failed" never changes again.
    cancel(): cancelled, unless a terminal state was already reached.
    result(): the Response now. With no terminal state it is "truncated".
    A call's arguments stay None until its done event.
    """

    def __init__(self):
        self.seen = {}
        self.terminal = None
        self.out = Response("truncated")

    def _end(self, terminal, reason=None):
        self.terminal, self.out.reason = terminal, reason

    def apply(self, event: Event) -> None:
        if self.terminal == "failed":
            return
        if event.id in self.seen:
            if self.seen[event.id] != event:
                self._end("failed", "conflicting duplicate id")
            return
        if event.id != len(self.seen) + 1:
            return self._end("failed", "gap or reorder")
        self.seen[event.id] = event
        if self.terminal is not None:
            return self._end("failed", "event after terminal")
        kind, data, calls = event.type, event.data, self.out.calls
        if kind == "tool_call.start":
            if data["index"] in calls:
                return self._end("failed", "index reused")
            calls[data["index"]] = Call(data["id"], data["name"])
        elif kind in ("tool_call.delta", "tool_call.done"):
            call = calls.get(data["index"])
            if call is None or call.state == "complete":
                return self._end("failed", "no open call")
            if kind == "tool_call.delta":
                call.arguments_text += data["delta"]
                call.state = "partial"
                return
            try:
                args = json.loads(call.arguments_text)
            except ValueError:
                return self._end("failed", "arguments do not parse")
            if not isinstance(args, dict):
                return self._end("failed", "arguments are not an object")
            call.arguments, call.state = args, "complete"
        elif kind == "text.delta":
            self.out.text += data["delta"]
        elif kind == "response.completed":
            if any(c.state != "complete" for c in calls.values()):
                return self._end("failed", "completed with open call")
            self._end("complete")
        elif kind == "response.incomplete":
            self._end("truncated", data["reason"])
        elif kind == "refusal":
            self._end("refused", data["reason"])
        elif kind == "error":
            self._end("failed", data["class"])
        else:
            self._end("failed", "unknown event type")

    def cancel(self) -> None:
        if self.terminal is None:
            self._end("cancelled")

    def result(self) -> Response:
        self.out.terminal = self.terminal or "truncated"
        return self.out


def assemble(chunks, cancelled: bool = False) -> Response:
    """Decode and assemble a whole stream. If cancelled, apply cancel() at the end."""
    framer, assembler = Framer(), Assembler()
    for chunk in chunks:
        for event in framer.feed(chunk):
            assembler.apply(event)
    if cancelled:
        assembler.cancel()
    return assembler.result()
