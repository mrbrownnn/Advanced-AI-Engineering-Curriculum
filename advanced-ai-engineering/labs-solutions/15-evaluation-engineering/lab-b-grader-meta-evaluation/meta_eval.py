"""Graders as measurement instruments (Lesson 15.3).

Verdicts by IDENTITY are "A", "B", "tie" or "abstain".
"""
from __future__ import annotations

import re

import numpy as np

LABELS = ("A", "B", "tie", "abstain")
_UNITS = {"": 1, "s": 1, "sec": 1, "secs": 1, "second": 1, "seconds": 1,
          "min": 60, "mins": 60, "minute": 60, "minutes": 60, "h": 3600, "hour": 3600, "hours": 3600}


def normalize_answer(text: str) -> str:
    """Canonical form for exact match: lower-case, strip outer spaces and a trailing
    period, then remove a leading "the answer is "."""
    t = text.casefold().strip().rstrip(".").strip()
    return t.removeprefix("the answer is ").strip()


def exact_grade(answer: str, expected: int) -> int:
    """1 when the normalized answer equals the expected number of seconds as text."""
    return int(normalize_answer(answer) == str(expected))


def semantic_grade(answer: str, expected: int) -> int | None:
    """Rule checker: the normalized answer must be exactly <integer>[ ][unit] with a
    unit of seconds, minutes or hours (no unit means seconds); return 1 if the duration
    equals `expected` seconds, else 0. Return None (cannot decide) for any other shape."""
    m = re.fullmatch(r"(\d+)\s*([a-z]*)", normalize_answer(answer))
    if not m or m.group(2) not in _UNITS:
        return None
    return int(int(m.group(1)) * _UNITS[m.group(2)] == expected)


def pairwise_from_grades(grade_a, grade_b) -> str:
    """Turn two pointwise grades into an identity verdict; any None is "abstain"."""
    if grade_a is None or grade_b is None:
        return "abstain"
    return "tie" if grade_a == grade_b else "A" if grade_a > grade_b else "B"


def to_identity(positional: str, swapped: bool) -> str:
    """Map "first"/"second" to "A"/"B". In the original order A is shown first; when
    `swapped`, B is shown first. "tie" and "abstain" pass through."""
    if positional in ("tie", "abstain"):
        return positional
    if positional not in ("first", "second"):
        raise ValueError(positional)
    return "A" if (positional == "first") != swapped else "B"


def tie_adjusted_rate(verdicts) -> float:
    """(W_B + 0.5 T) / (W_A + W_B + T): preference for B. Abstentions are not
    judgments and are excluded; report their count separately. No judgments: ValueError."""
    a, b, t = (sum(v == k for v in verdicts) for k in ("A", "B", "tie"))
    if a + b + t == 0:
        raise ValueError("no judgments")
    return (b + 0.5 * t) / (a + b + t)


def swap_consistency(original, swapped) -> float:
    """Fraction of pairs whose IDENTITY verdict is the same in both orders."""
    if len(original) != len(swapped) or not original:
        raise ValueError("need equal, non-empty verdict lists")
    return sum(x == y for x, y in zip(original, swapped)) / len(original)


def balanced_verdict(original: str, swapped: str) -> str:
    """Combine both orders: equal verdicts stand; an abstention in either order gives
    "abstain"; any other disagreement gives "tie"."""
    if "abstain" in (original, swapped):
        return "abstain"
    return original if original == swapped else "tie"


def confusion(predicted, reference) -> dict:
    """{reference_label: {predicted_label: count}} over all LABELS."""
    table = {r: {p: 0 for p in LABELS} for r in LABELS}
    for p, r in zip(predicted, reference, strict=True):
        table[r][p] += 1
    return table


def cohen_kappa(x, y) -> float:
    """Chance-corrected agreement (p_o - p_e) / (1 - p_e) over LABELS, where p_e is
    the sum over labels of the product of the two marginal shares. 1.0 if p_e == 1."""
    if len(x) != len(y) or not x:
        raise ValueError("need equal, non-empty label lists")
    n = len(x)
    p_o = sum(a == b for a, b in zip(x, y)) / n
    p_e = sum((list(x).count(k) / n) * (list(y).count(k) / n) for k in LABELS)
    return 1.0 if p_e >= 1 else (p_o - p_e) / (1 - p_e)


def wilson_interval(k: int, n: int, z: float = 1.959964):
    """Wilson score interval (low, high) for a proportion k/n. n == 0 gives (0, 1)."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def slice_report(predicted, reference, slices) -> dict:
    """Per slice: {"n", "abstain", "errors", "error_rate", "low", "high"}.

    "errors" counts decided (non-abstain) predictions that differ from the reference.
    "error_rate" is errors / decided, with its Wilson interval. A slice with nothing
    decided has error_rate None and interval (0, 1)."""
    out = {}
    for s in sorted(set(slices)):
        rows = [(p, r) for p, r, t in zip(predicted, reference, slices, strict=True) if t == s]
        decided = [(p, r) for p, r in rows if p != "abstain"]
        errors = sum(p != r for p, r in decided)
        low, high = wilson_interval(errors, len(decided))
        out[s] = {"n": len(rows), "abstain": len(rows) - len(decided), "errors": errors,
                  "error_rate": errors / len(decided) if decided else None,
                  "low": low, "high": high}
    return out


def blind_packet(pair, seed: int):
    """(packet, left_is). The packet holds only "pair_id", "question", "left" and
    "right". Which of A/B is on the left is pseudo-random per (pair_id, seed) and
    returned separately as "A" or "B". Nothing about systems, truth or any grader."""
    digest = sum((i + 1) * ord(c) for i, c in enumerate(f"{seed}:{pair.pair_id}"))
    rng = np.random.default_rng([digest, seed])
    left_is = "A" if rng.random() < 0.5 else "B"
    left, right = pair.answer_a, pair.answer_b
    if left_is == "B":
        left, right = right, left
    return {"pair_id": pair.pair_id, "question": pair.question, "left": left, "right": right}, left_is


def adjudicate(pair, raters, seed: int):
    """(identity_label, labels_used). Two raters label the same blind packet. If they
    agree, that is the label (2 labels). Otherwise a third rater labels it; the
    majority wins, and three different answers give "tie" (3 labels)."""
    packet, left_is = blind_packet(pair, seed)
    other = "B" if left_is == "A" else "A"
    name = {"left": left_is, "right": other, "tie": "tie"}
    first, second = (name[r.label(packet)] for r in raters[:2])
    if first == second:
        return first, 2
    third = name[raters[2].label(packet)]
    return (third if third in (first, second) else "tie"), 3


def corrected_rate(judge_unlabeled, judge_calibration, label_calibration, z: float = 1.959964):
    """Correct a judge's pass rate with a small labeled random sample.

    estimate = mean(judge on unlabeled) + mean(label - judge on calibration)
    SE^2     = var(judge_unlabeled)/N + var(label - judge on calibration)/n  (ddof=1)
    Returns (estimate, low, high). The two samples must not share items. Valid only
    when the calibration items are a random sample of the same population.
    """
    u = np.asarray(judge_unlabeled, float)
    diff = np.asarray(label_calibration, float) - np.asarray(judge_calibration, float)
    if len(u) < 2 or len(diff) < 2:
        raise ValueError("need at least two items in each sample")
    estimate = u.mean() + diff.mean()
    se = np.sqrt(u.var(ddof=1) / len(u) + diff.var(ddof=1) / len(diff))
    return float(estimate), float(estimate - z * se), float(estimate + z * se)


def grading_policy(slice_stats: dict, consistency: float, max_error: float = 0.10,
                   min_consistency: float = 0.90) -> dict:
    """Per slice, how the judge may be used:
      "auto"    interval upper bound <= max_error and consistency >= min_consistency
      "dual"    not auto, but the point error_rate <= max_error (errors not yet
                bounded): a second grader is needed
      "expert"  point error_rate > max_error, or nothing decided
    """
    out = {}
    for s, row in slice_stats.items():
        rate = row["error_rate"]
        if rate is None or rate > max_error:
            out[s] = "expert"
        elif row["high"] <= max_error and consistency >= min_consistency:
            out[s] = "auto"
        else:
            out[s] = "dual"
    return out
