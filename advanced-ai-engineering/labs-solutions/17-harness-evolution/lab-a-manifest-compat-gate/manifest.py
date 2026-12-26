"""Harness manifest identity, diffing and change classification (Lesson 17.1)."""
from __future__ import annotations

import hashlib
import json

# Every behavior-bearing field. A manifest must have exactly these keys.
FIELDS = ("model", "region", "params", "system_prompt", "demos", "schema",
          "parser", "retry_policy", "routing")

# Field -> change type, as used in the report.
CHANGE_TYPE = {"model": "model", "region": "model", "params": "parameter",
               "system_prompt": "prompt", "demos": "prompt", "schema": "schema",
               "parser": "parser", "retry_policy": "policy", "routing": "policy"}


def digest(manifest: dict) -> str:
    """SHA-256 hex digest of the canonical manifest.

    Contract: key order (at any depth) does not matter; any changed value changes
    the digest. A missing or extra top-level field raises ValueError, because an
    incomplete manifest cannot identify a configuration.
    """
    if set(manifest) != set(FIELDS):
        raise ValueError(f"manifest fields differ: {sorted(set(manifest) ^ set(FIELDS))}")
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def diff(old: dict, new: dict) -> list[str]:
    """Names of changed top-level fields, in FIELDS order."""
    return [f for f in FIELDS if old.get(f) != new.get(f)]


def change_types(old: dict, new: dict) -> set[str]:
    """Set of CHANGE_TYPE values touched by the diff."""
    return {CHANGE_TYPE[f] for f in diff(old, new)}
