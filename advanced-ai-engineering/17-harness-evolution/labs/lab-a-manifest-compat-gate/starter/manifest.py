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
    raise NotImplementedError("HINT: serialise the manifest one canonical way before hashing")


def diff(old: dict, new: dict) -> list[str]:
    """Names of changed top-level fields, in FIELDS order."""
    raise NotImplementedError("HINT: compare field by field in a fixed order")


def change_types(old: dict, new: dict) -> set[str]:
    """Set of CHANGE_TYPE values touched by the diff."""
    raise NotImplementedError("HINT: map each changed field through CHANGE_TYPE")
