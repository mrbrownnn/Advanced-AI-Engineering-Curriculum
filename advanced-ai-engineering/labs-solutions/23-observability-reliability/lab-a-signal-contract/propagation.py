"""W3C traceparent, version 00 only: "00-<32 hex trace id>-<16 hex parent id>-<2 hex flags>"."""
from __future__ import annotations

_HEX = set("0123456789abcdef")


def format_traceparent(trace_id: str, parent_id: str, sampled: bool) -> str:
    """Build a version-00 header. Flags are "01" when sampled, else "00".

    Raise ValueError for ids that are not lowercase hex of the right length, or all zeros.
    """
    if not (_valid_id(trace_id, 32) and _valid_id(parent_id, 16)):
        raise ValueError("invalid trace or parent id")
    return f"00-{trace_id}-{parent_id}-{'01' if sampled else '00'}"


def parse_traceparent(header: str | None):
    """Return (trace_id, parent_id, sampled), or None if the header is missing or invalid.

    A receiver that gets None starts a new trace. Never raise on bad input.
    sampled is the lowest bit of the flags byte.
    """
    if not header:
        return None
    parts = header.split("-")
    if len(parts) != 4 or parts[0] != "00":
        return None
    _, trace_id, parent_id, flags = parts
    if not (_valid_id(trace_id, 32) and _valid_id(parent_id, 16)):
        return None
    if len(flags) != 2 or not set(flags) <= _HEX:
        return None
    return trace_id, parent_id, bool(int(flags, 16) & 1)


def _valid_id(value: str, length: int) -> bool:
    return len(value) == length and set(value) <= _HEX and set(value) != {"0"}
