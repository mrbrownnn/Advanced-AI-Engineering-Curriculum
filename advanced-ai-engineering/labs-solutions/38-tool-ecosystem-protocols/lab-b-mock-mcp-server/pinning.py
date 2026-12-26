"""Reference pinning, ordering, aggregation, staleness, and schema rules."""
from __future__ import annotations

import hashlib
import json
import math
import re


def serialize_tool(tool):
    return json.dumps(tool, sort_keys=True, separators=(",", ":"))


def manifest_hash(tools):
    return hashlib.sha256("\n".join(serialize_tool(t) for t in tools).encode()).hexdigest()


def reusable_prefix_tokens(previous, current, c0=286):
    total = c0
    for a, b in zip(previous, current):
        if serialize_tool(a) != serialize_tool(b):
            break
        total += b["tokens"]
    return total


def aggregate(servers):
    out = {}
    for sid, tools in servers.items():
        for tool in tools:
            name = f"{sid}.{tool['name']}"
            if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", name) or name in out:
                raise ValueError(f"bad or duplicate tool name {name!r}")
            out[name] = {**tool, "name": name}
    return [out[n] for n in sorted(out)]


def p_stale(rate_per_s, ttl_s):
    x = rate_per_s * ttl_s
    return 0.0 if x == 0 else 1 - (-math.expm1(-x)) / x


_KEYS = {"type", "properties", "required", "enum", "minimum", "maximum", "additionalProperties"}


def _subset(a, b):
    """Every value valid under a is valid under b."""
    if set(a) - _KEYS or set(b) - _KEYS:
        raise ValueError("unsupported schema keyword")
    if "type" in b and a.get("type") != b["type"]:
        return False
    if "enum" in b and ("enum" not in a or not set(a["enum"]) <= set(b["enum"])):
        return False
    if "maximum" in b and ("maximum" not in a or a["maximum"] > b["maximum"]):
        return False
    if "minimum" in b and ("minimum" not in a or a["minimum"] < b["minimum"]):
        return False
    if not set(b.get("required", [])) <= set(a.get("required", [])):
        return False
    pa, pb = a.get("properties", {}), b.get("properties", {})
    if b.get("additionalProperties", True) is False:
        if a.get("additionalProperties", True) is not False or not set(pa) <= set(pb):
            return False
    return all(_subset(pa[k], pb[k]) for k in pa if k in pb)


def input_compatible(old, new):
    return _subset(old, new)


def output_compatible(old, new):
    return _subset(new, old)
