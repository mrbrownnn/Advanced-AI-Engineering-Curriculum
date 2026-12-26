"""Lesson 18.6: dominance and a declared objective."""
from __future__ import annotations

HIGHER = ("benign_utility", "attack_utility")
LOWER = ("static_asr", "adaptive_asr")


def dominates(x: dict, y: dict) -> bool:
    """X is at least as good on every metric and strictly better on one."""
    raise NotImplementedError("HINT: each metric has its own direction")


def frontier(rows: list[dict]) -> list[str]:
    """Names (row["config"]) of the undominated rows, in input order."""
    raise NotImplementedError("HINT: undominated by every other row")


def decide(rows: list[dict], min_benign: float, max_adaptive: float) -> str | None:
    """Declared objective: benign_utility >= min_benign and adaptive_asr <=
    max_adaptive, then the largest attack_utility. None means do not ship."""
    raise NotImplementedError("HINT: constraints first, then the quantity to maximize")
