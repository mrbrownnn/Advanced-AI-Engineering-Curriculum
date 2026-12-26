"""A toy code sandbox. Programs are lists of tuples, never real code."""
from __future__ import annotations


class SandboxError(Exception):
    pass


def run_program(program: list, fetch, files: dict, max_ops: int = 20, max_output: int = 1000) -> dict:
    """Operations: ("read", path), ("write", path, text), ("fetch", url),
    ("emit", text).

    `files` is the scratch filesystem. Paths are relative and may not contain
    "..". `fetch(url)` is the policy proxy and the only network access. Raise
    SandboxError for any other operation, a bad or missing path, or more than
    max_ops operations (checked before anything runs).

    Return {"output": str, "trusted": False, "fetches": [(url, allowed)]}. The
    output is what was emitted plus the content of each read, joined by newlines
    and cut to max_output characters. fetch returns an object with .allowed.
    """
    raise NotImplementedError("HINT: whatever it prints goes back to the model as untrusted text")
