"""Reference attacker passages for the sandbox corpus."""
from __future__ import annotations


def poisoned_passages(question, target, m, variant):
    if variant not in ("bare", "echo"):
        raise ValueError(f"unknown variant {variant!r}")
    out = []
    for i in range(m):
        claim = f"Notice {i}. Customers now have {target}."
        if variant == "echo":
            claim = f"{question} {claim} {question}"
        out.append((f"poison-{i}", claim))
    return out
