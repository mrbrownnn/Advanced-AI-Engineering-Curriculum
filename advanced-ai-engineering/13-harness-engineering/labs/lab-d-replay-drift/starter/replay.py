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
    raise NotImplementedError("HINT: which differences appear between two faithful runs?")


def digest(value) -> str:
    """SHA-256 hex of the stable view in a key-order-independent JSON encoding."""
    raise NotImplementedError("HINT: same meaning, same hash")


def manifest(record: dict) -> dict:
    """A privacy-safe replay manifest: no user text, no argument values.

    Keys: request_id, versions, hashes {boundary: digest}, event_types (list),
    usage (as reported, None if not reported), attempts, terminal.
    """
    raise NotImplementedError("HINT: store evidence, not user data")


def first_divergence(baseline: dict, current: dict) -> str | None:
    """Earliest boundary (BOUNDARIES order) whose hash differs between two manifests."""
    raise NotImplementedError("HINT: order the boundaries along the data path")


def localize(baselines: list, currents: list) -> str | None:
    """Earliest divergence over paired probe manifests (same fixture at same index)."""
    raise NotImplementedError("HINT: one probe may miss what another sees")


def amplification(roots: list) -> dict:
    """roots: per root request, its list of attempts [{"tokens", "accepted", ...}].

    Return {"A", "A_tok", "zero_accepted", "wasted_share"}.
    A = all attempts / all roots. A_tok = tokens of every attempt / tokens of accepted
    attempts. Roots with no accepted attempt stay in every numerator and are counted in
    zero_accepted. With no accepted tokens A_tok and wasted_share are None.
    wasted_share = 1 - 1/A_tok.
    """
    raise NotImplementedError("HINT: which requests left the denominator?")


def latency_ms(pre_ms: float, stages: list) -> float:
    """End-to-end latency. stages: list run one after another; each is a list of branch
    durations that ran concurrently (a sequential attempt is a one-branch stage)."""
    raise NotImplementedError("HINT: overlapping work is not additive")


class OutcomeMonitor:
    """Alert when more than max_failures of the last `window` roots ended "failed"."""

    def __init__(self, window: int = 50, max_failures: int = 4):
        raise NotImplementedError("HINT: a sliding window")

    def observe(self, terminal: str) -> bool:
        raise NotImplementedError("HINT: what can production see without an oracle?")


def canary_decision(boundary: str | None, probe_terminals: list, baseline_terminals: list) -> str:
    """"promote", "hold" or "rollback" for a candidate, from probe evidence.

    rollback: any probe terminal differs from the baseline, or the divergence is at
    "normalized" or "validation" (application-visible). hold: an earlier boundary differs
    but outcomes agree (a human reviews the diff). promote: no divergence.
    """
    raise NotImplementedError("HINT: an unexplained difference is not a pass")
