"""W3C traceparent, version 00 only: "00-<32 hex trace id>-<16 hex parent id>-<2 hex flags>"."""
from __future__ import annotations

_HEX = set("0123456789abcdef")


def format_traceparent(trace_id: str, parent_id: str, sampled: bool) -> str:
    """Build a version-00 header. Flags are "01" when sampled, else "00".

    Raise ValueError for ids that are not lowercase hex of the right length, or all zeros.
    """
    raise NotImplementedError("HINT: four dash-separated fields; validate before you format")


def parse_traceparent(header: str | None):
    """Return (trace_id, parent_id, sampled), or None if the header is missing or invalid.

    A receiver that gets None starts a new trace. Never raise on bad input.
    sampled is the lowest bit of the flags byte.
    """
    raise NotImplementedError("HINT: bad input is normal input here; check every field, then read one bit of the flags")
