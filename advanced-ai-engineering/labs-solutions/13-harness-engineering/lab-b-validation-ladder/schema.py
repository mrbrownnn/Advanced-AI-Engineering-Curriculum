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


def _subschemas(schema):
    for key in ("properties", "$defs"):
        yield from schema.get(key, {}).values()
    yield from schema.get("anyOf", [])
    for key in ("items", "additionalProperties"):
        if isinstance(schema.get(key), dict):
            yield schema[key]


def unsupported_keywords(schema: dict) -> set:
    """All keywords, at any depth, that this validator does not implement.

    Property names and $defs names are not keywords.
    """
    found = set(schema) - SUPPORTED
    for sub in _subschemas(schema):
        found |= unsupported_keywords(sub)
    return found


def _is_type(x, t):
    if t == "object":
        return isinstance(x, dict)
    if t == "array":
        return isinstance(x, list)
    if t == "string":
        return isinstance(x, str)
    if t == "boolean":
        return isinstance(x, bool)
    if t == "null":
        return x is None
    number = isinstance(x, (int, float)) and not isinstance(x, bool)
    return number and (t == "number" or x == int(x))


def _check(x, s, root, path, fmt, errors):
    def bad(msg):
        errors.append(f"{path}: {msg}")

    if "$ref" in s:
        _check(x, root["$defs"][s["$ref"].removeprefix("#/$defs/")], root, path, fmt, errors)
    if "type" in s and not _is_type(x, s["type"]):
        bad(f"is not of type {s['type']!r}")
        return
    if "enum" in s and not any(type(x) is type(v) and x == v for v in s["enum"]):
        bad("not in enum")
    if "anyOf" in s:
        for sub in s["anyOf"]:
            trial = []
            _check(x, sub, root, path, fmt, trial)
            if not trial:
                break
        else:
            bad("matches no anyOf branch")
    if _is_type(x, "number"):
        for key, ok in (("minimum", lambda b: x >= b), ("maximum", lambda b: x <= b),
                        ("exclusiveMinimum", lambda b: x > b), ("exclusiveMaximum", lambda b: x < b)):
            if key in s and not ok(s[key]):
                bad(f"violates {key}")
    if isinstance(x, str):
        if "minLength" in s and len(x) < s["minLength"]:
            bad("too short")
        if "maxLength" in s and len(x) > s["maxLength"]:
            bad("too long")
        if "pattern" in s and not re.search(s["pattern"], x):
            bad("does not match pattern")
        if fmt and s.get("format") == "date":
            try:
                datetime.date.fromisoformat(x)
            except ValueError:
                bad("is not a date")
    if isinstance(x, dict):
        props = s.get("properties", {})
        for key in s.get("required", []):
            if key not in x:
                bad(f"missing required {key!r}")
        for key, value in x.items():
            if key in props:
                _check(value, props[key], root, f"{path}.{key}", fmt, errors)
            elif s.get("additionalProperties") is False:
                bad(f"additional property {key!r}")
    if isinstance(x, list) and "items" in s:
        for i, value in enumerate(x):
            _check(value, s["items"], root, f"{path}[{i}]", fmt, errors)


def validate(instance, schema: dict, assert_format: bool = False) -> list:
    """Return a list of error strings (empty means valid).

    Raise UnsupportedKeyword if the schema uses a keyword outside SUPPORTED.
    Semantics follow JSON Schema Draft 2020-12 for the supported keywords:
    bool is not a number; 1.0 is an integer; $ref is "#/$defs/<name>" and may recurse;
    pattern is unanchored; `format` is annotation only unless assert_format
    (only "date" needs asserting).
    """
    unknown = unsupported_keywords(schema)
    if unknown:
        raise UnsupportedKeyword(", ".join(sorted(unknown)))
    errors = []
    _check(instance, schema, schema, "$", assert_format, errors)
    return errors
