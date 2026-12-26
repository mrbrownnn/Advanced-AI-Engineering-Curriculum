"""Exact and heuristic token counting with a measured margin (Lesson 11.1).

Fill the functions that raise NotImplementedError. The toy tokenizer and protocol are provided in ../_shared/toytok.py.
All counts are integers in tokens. All rates are fractions (0.05 means 5%).
"""
from __future__ import annotations

import math  # noqa: F401

import toytok  # noqa: F401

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
    raise NotImplementedError('HINT: a segment has a source and a kind; which of the two decides the ledger row for hidden tokens?')


def heuristic_count(text: str, chars_per_token: float = 4.0) -> int:
    """Characters divided by chars_per_token, rounded up. Empty text is 0 tokens."""
    raise NotImplementedError('HINT: an estimate should not round a partial token away')


def approx_message_tokens(message: dict, chars_per_token: float = 4.0, extra: int = 3) -> int:
    """Per-message estimate, simplified from the arithmetic in the Section 05 trace.

    Characters of content + tool_call_id (if any) + role, divided by chars_per_token and
    rounded up once, plus `extra` tokens. It ignores tool_calls and images on purpose: that
    hole is one of the errors you will measure.
    """
    raise NotImplementedError('HINT: add the characters first, then divide and round once; README Section 05 has a worked number')


def error_summary(samples: list[dict]) -> dict[str, dict]:
    """Estimator error by stratum.

    Each sample is {"stratum": str, "exact": int, "heuristic": int}. Signed relative error is
    (heuristic - exact) / exact, so a negative value is an under-count.
    Return {stratum: {"n", "mean_signed", "mean_abs", "worst_under"}} where worst_under is the
    most negative signed error, or 0.0 if the heuristic never under-counts there.
    """
    raise NotImplementedError('HINT: signed and absolute errors answer different questions; keep both, per stratum')


def calibrate_margin(samples: list[dict]) -> dict[str, float]:
    """Margin rate per stratum, from samples shaped as in error_summary.

    The rate is used as: reserved = heuristic + ceil(rate * heuristic). It must be the smallest
    rate that covers every calibration sample of the stratum (reserved >= exact), and 0.0 when
    the heuristic never under-counts. Heuristic counts are >= 1.
    """
    raise NotImplementedError('HINT: at admission time you know only the heuristic count, so what must the rate be a fraction of?')


def margin_tokens(stratum: str, heuristic: int, rates: dict[str, float]) -> int:
    """Margin to add to a heuristic count. Raise UncalibratedStratum if the stratum is unknown."""
    raise NotImplementedError('HINT: a stratum nobody measured has no margin; returning 0 would claim that it is exact')
