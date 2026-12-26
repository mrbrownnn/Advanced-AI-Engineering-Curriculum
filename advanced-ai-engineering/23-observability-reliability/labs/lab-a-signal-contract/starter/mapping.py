"""Revisioned mapping layer: queries ask for canonical keys, spans carry revision names.

The attribute names and revision ids below are synthetic. They are NOT the names in any
published semantic convention. They stand for "a Development attribute was renamed".
"""
from __future__ import annotations

SCHEMAS = {
    "synthetic-r1": {"model": "app.gen.model", "input_tokens": "app.gen.input_tokens",
                     "output_tokens": "app.gen.output_tokens", "attempt": "app.attempt"},
    "synthetic-r2": {"model": "app.gen.model", "input_tokens": "app.gen.input_tokens",
                     "output_tokens": "app.gen.usage.output_tokens", "attempt": "app.attempt"},
}


class UnknownRevision(KeyError):
    """A span carries a revision that has no mapping. Silence here would hide data."""


def encode(revision: str, values: dict) -> dict:
    """Turn {canonical key: value} into {revision attribute name: value}.

    Raise UnknownRevision for a revision not in SCHEMAS.
    """
    raise NotImplementedError("HINT: look up the names for this revision; an unknown revision must be loud")


def read(span, key: str):
    """Value of canonical `key` on a span, using the span's own revision.

    Return None if the span does not carry that attribute.
    Raise UnknownRevision for a revision not in SCHEMAS.
    """
    raise NotImplementedError("HINT: which revision should choose the attribute name: yours or the span's?")


def total_output_tokens(spans) -> int:
    """Sum of output tokens over attempt spans, through the mapping layer."""
    raise NotImplementedError("HINT: never spell an attribute name in a query")


def hardcoded_total_output_tokens(spans) -> int:
    """The dashboard query someone wrote against one revision. Provided for comparison."""
    return sum(s.attributes.get("app.gen.output_tokens", 0) for s in spans if s.kind == "attempt")
