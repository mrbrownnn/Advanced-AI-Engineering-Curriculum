"""Exact and heuristic token counting with a measured margin (Lesson 11.1).

Reference implementation. The toy tokenizer and protocol are provided in ../_shared/toytok.py.
All counts are integers in tokens. All rates are fractions (0.05 means 5%).
"""
from __future__ import annotations

import math

import toytok

CATEGORIES = ("system", "tools", "input", "framing", "state", "memory", "evidence", "history")


class UncalibratedStratum(KeyError):
    """No margin was measured for this kind of content. Do not guess one."""


def ceil_tokens(rate: float, tokens: int) -> int:
    """Smallest whole number of tokens >= rate * tokens. Absorbs float noise (0.07*100). Provided."""
    return math.ceil(round(rate * tokens, 9))


def exact_ledger(request: dict, protocol: str = "toychat-1", rev: str = "toy-v1") -> dict[str, int]:
    """Exact input tokens per category, with every name in CATEGORIES present (0 if unused).

    Work from toytok.render(request, protocol), the serialized request. Everything the protocol
    adds goes to "framing", whichever block it sits in. The values must sum to
    toytok.server_usage(...) for the same protocol and tokenizer revision.
    """
    out = dict.fromkeys(CATEGORIES, 0)
    for s in toytok.render(request, protocol):
        out["framing" if s.kind == "framing" else s.source] += s.tokens(rev)
    return out


def heuristic_count(text: str, chars_per_token: float = 4.0) -> int:
    """Characters divided by chars_per_token, rounded up. Empty text is 0 tokens."""
    return math.ceil(len(text) / chars_per_token)


def approx_message_tokens(message: dict, chars_per_token: float = 4.0, extra: int = 3) -> int:
    """Per-message estimate, simplified from the arithmetic in the Section 05 trace.

    Characters of content + tool_call_id (if any) + role, divided by chars_per_token and
    rounded up once, plus `extra` tokens. It ignores tool_calls and images on purpose: that
    hole is one of the errors you will measure.
    """
    chars = len(message.get("content", "")) + len(message.get("tool_call_id") or "") + len(message["role"])
    return math.ceil(chars / chars_per_token) + extra


def error_summary(samples: list[dict]) -> dict[str, dict]:
    """Estimator error by stratum.

    Each sample is {"stratum": str, "exact": int, "heuristic": int}. Signed relative error is
    (heuristic - exact) / exact, so a negative value is an under-count.
    Return {stratum: {"n", "mean_signed", "mean_abs", "worst_under"}} where worst_under is the
    most negative signed error, or 0.0 if the heuristic never under-counts there.
    """
    groups: dict[str, list[float]] = {}
    for s in samples:
        groups.setdefault(s["stratum"], []).append((s["heuristic"] - s["exact"]) / s["exact"])
    return {k: {"n": len(e), "mean_signed": sum(e) / len(e), "mean_abs": sum(map(abs, e)) / len(e),
                "worst_under": min(0.0, min(e))} for k, e in groups.items()}


def calibrate_margin(samples: list[dict]) -> dict[str, float]:
    """Margin rate per stratum, from samples shaped as in error_summary.

    The rate is used as: reserved = heuristic + ceil(rate * heuristic). It must be the smallest
    rate that covers every calibration sample of the stratum (reserved >= exact), and 0.0 when
    the heuristic never under-counts. Heuristic counts are >= 1.
    """
    rates: dict[str, float] = {}
    for s in samples:
        need = max(0.0, (s["exact"] - s["heuristic"]) / s["heuristic"])
        rates[s["stratum"]] = max(rates.get(s["stratum"], 0.0), need)
    return rates


def margin_tokens(stratum: str, heuristic: int, rates: dict[str, float]) -> int:
    """Margin to add to a heuristic count. Raise UncalibratedStratum if the stratum is unknown."""
    if stratum not in rates:
        raise UncalibratedStratum(stratum)
    return ceil_tokens(rates[stratum], heuristic)
