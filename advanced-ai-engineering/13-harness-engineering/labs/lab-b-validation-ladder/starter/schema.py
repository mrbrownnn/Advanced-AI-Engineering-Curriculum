"""A small JSON Schema subset validator. Unknown vocabulary is an error, not a pass."""
from __future__ import annotations

import datetime
import json
import re

SUPPORTED = frozenset({
    "$schema", "$defs", "$ref", "type", "properties", "required", "additionalProperties",
    "items", "enum", "anyOf", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
    "minLength", "maxLength", "pattern", "format"})


class UnsupportedKeyword(ValueError):
    pass


def unsupported_keywords(schema: dict) -> set:
    """All keywords, at any depth, that this validator does not implement.

    Property names and $defs names are not keywords.
    """
    raise NotImplementedError("HINT: walk every place a sub-schema can sit; property names are data")


def validate(instance, schema: dict, assert_format: bool = False) -> list:
    """Return a list of error strings (empty means valid).

    Raise UnsupportedKeyword if the schema uses a keyword outside SUPPORTED.
    Semantics follow JSON Schema Draft 2020-12 for the supported keywords:
    bool is not a number; 1.0 is an integer; $ref is "#/$defs/<name>" and may recurse;
    pattern is unanchored; `format` is annotation only unless assert_format
    (only "date" needs asserting).
    """
    raise NotImplementedError("HINT: what should happen to a keyword you do not implement?")
