"""Replay manifests, earliest-boundary diff, amplification, monitoring and canary."""
from __future__ import annotations

import collections
import hashlib
import json

from pipeline import FREE_TEXT_KEYS, VOLATILE_KEYS

BOUNDARIES = ("canonical", "effective", "raw", "normalized", "validation")


def stable_view(value):
    """The part of a value that should be equal on a faithful replay.

    Recursively drop VOLATILE_KEYS and FREE_TEXT_KEYS from dicts. Keep list order.
    """
    if isinstance(value, dict):
        return {k: stable_view(v) for k, v in value.items() if k not in VOLATILE_KEYS | FREE_TEXT_KEYS}
    if isinstance(value, list):
        return [stable_view(v) for v in value]
    return value


def digest(value) -> str:
    """SHA-256 hex of the stable view in a key-order-independent JSON encoding."""
    text = json.dumps(stable_view(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def manifest(record: dict) -> dict:
    """A privacy-safe replay manifest: no user text, no argument values.

    Keys: request_id, versions, hashes {boundary: digest}, event_types (list),
    usage (as reported, None if not reported), attempts, terminal.
    """
    return {"request_id": record["request_id"], "versions": record["versions"],
            "hashes": {b: digest(record[b]) for b in BOUNDARIES},
            "event_types": [e["type"] for e in record["raw"]],
            "usage": record["normalized"]["usage"], "attempts": record["attempts"],
            "terminal": record["terminal"]}


def first_divergence(baseline: dict, current: dict) -> str | None:
    """Earliest boundary (BOUNDARIES order) whose hash differs between two manifests."""
    return next((b for b in BOUNDARIES if baseline["hashes"][b] != current["hashes"][b]), None)


def localize(baselines: list, currents: list) -> str | None:
    """Earliest divergence over paired probe manifests (same fixture at same index)."""
    found = [d for d in map(first_divergence, baselines, currents) if d]
    return min(found, key=BOUNDARIES.index) if found else None


def amplification(roots: list) -> dict:
    """roots: per root request, its list of attempts [{"tokens", "accepted", ...}].

    Return {"A", "A_tok", "zero_accepted", "wasted_share"}.
    A = all attempts / all roots. A_tok = tokens of every attempt / tokens of accepted
    attempts. Roots with no accepted attempt stay in every numerator and are counted in
    zero_accepted. With no accepted tokens A_tok and wasted_share are None.
    wasted_share = 1 - 1/A_tok.
    """
    attempts = [a for r in roots for a in r]
    total = sum(a["tokens"] for a in attempts)
    used = sum(a["tokens"] for a in attempts if a["accepted"])
    a_tok = total / used if used else None
    return {"A": len(attempts) / len(roots), "A_tok": a_tok,
            "zero_accepted": sum(not any(a["accepted"] for a in r) for r in roots),
            "wasted_share": None if a_tok is None else 1 - 1 / a_tok}


def latency_ms(pre_ms: float, stages: list) -> float:
    """End-to-end latency. stages: list run one after another; each is a list of branch
    durations that ran concurrently (a sequential attempt is a one-branch stage)."""
    return pre_ms + sum(max(branches) for branches in stages)


class OutcomeMonitor:
    """Alert when more than max_failures of the last `window` roots ended "failed"."""

    def __init__(self, window: int = 50, max_failures: int = 4):
        self.recent = collections.deque(maxlen=window)
        self.max_failures = max_failures

    def observe(self, terminal: str) -> bool:
        self.recent.append(terminal == "failed")
        return sum(self.recent) > self.max_failures


def canary_decision(boundary: str | None, probe_terminals: list, baseline_terminals: list) -> str:
    """"promote", "hold" or "rollback" for a candidate, from probe evidence.

    rollback: any probe terminal differs from the baseline, or the divergence is at
    "normalized" or "validation" (application-visible). hold: an earlier boundary differs
    but outcomes agree (a human reviews the diff). promote: no divergence.
    """
    if probe_terminals != baseline_terminals or boundary in ("normalized", "validation"):
        return "rollback"
    return "hold" if boundary else "promote"
