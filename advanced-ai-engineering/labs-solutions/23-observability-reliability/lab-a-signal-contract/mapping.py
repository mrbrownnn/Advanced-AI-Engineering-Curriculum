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
    names = _schema(revision)
    return {names[k]: v for k, v in values.items()}


def read(span, key: str):
    """Value of canonical `key` on a span, using the span's own revision.

    Return None if the span does not carry that attribute.
    Raise UnknownRevision for a revision not in SCHEMAS.
    """
    return span.attributes.get(_schema(span.revision)[key])


def total_output_tokens(spans) -> int:
    """Sum of output tokens over attempt spans, through the mapping layer."""
    return sum(read(s, "output_tokens") or 0 for s in spans if s.kind == "attempt")


def hardcoded_total_output_tokens(spans) -> int:
    """The dashboard query someone wrote against one revision. Provided for comparison."""
    return sum(s.attributes.get("app.gen.output_tokens", 0) for s in spans if s.kind == "attempt")


def _schema(revision: str) -> dict:
    if revision not in SCHEMAS:
        raise UnknownRevision(revision)
    return SCHEMAS[revision]
