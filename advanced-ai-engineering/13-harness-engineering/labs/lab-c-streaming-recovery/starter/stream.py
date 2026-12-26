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
        raise NotImplementedError("HINT: split bytes before you decode text")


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

    def apply(self, event: Event) -> None:
        raise NotImplementedError("HINT: which protocol event authorizes each state change?")

    def cancel(self) -> None:
        raise NotImplementedError("HINT: a finished response stays finished")

    def result(self) -> Response:
        raise NotImplementedError("HINT: end of connection is not completion")


def assemble(chunks, cancelled: bool = False) -> Response:
    """Decode and assemble a whole stream. If cancelled, apply cancel() at the end."""
    raise NotImplementedError("HINT: two folds: bytes to events, events to state")
