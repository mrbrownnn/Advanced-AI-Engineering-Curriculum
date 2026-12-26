"""Proxy judge calibration, delayed labels, and detector precision.

A judge output is a reading from an instrument. Truth comes from independent adjudication.
"""
from __future__ import annotations

import numpy as np


def calibrate(rows) -> dict:
    """From adjudicated rows (keys truth_good, judge_pass):
    q1 = P(judge pass | truly good), q0 = P(judge reject | truly bad), and the counts
    n1 (truly good) and n0 (truly bad). Raise ValueError if either count is 0.
    """
    good = [r for r in rows if r["truth_good"]]
    bad = [r for r in rows if not r["truth_good"]]
    if not good or not bad:
        raise ValueError("calibration needs both truly good and truly bad items")
    return {"q1": sum(r["judge_pass"] for r in good) / len(good),
            "q0": sum(not r["judge_pass"] for r in bad) / len(bad),
            "n1": len(good), "n0": len(bad)}


def correct(p: float, q0: float, q1: float) -> float:
    """Corrected good rate (p + q0 - 1) / (q0 + q1 - 1), clipped to [0, 1].

    Raise ValueError if q0 + q1 <= 1: the judge carries no usable information.
    """
    if q0 + q1 <= 1:
        raise ValueError("judge is no better than chance")
    return min(1.0, max(0.0, (p + q0 - 1) / (q0 + q1 - 1)))


def correction_interval(p: float, n: int, cal: dict, draws: int = 2000, seed: int = 0) -> tuple:
    """95% percentile interval for the corrected rate by parametric bootstrap.

    Resample all three estimated quantities: the raw pass rate (n items), q1 (cal n1) and
    q0 (cal n0), each as binomial / count. Drop draws with q0 + q1 <= 1; clip to [0, 1].
    """
    rng = np.random.default_rng(seed)
    ps = rng.binomial(n, p, draws) / n
    q1 = rng.binomial(cal["n1"], cal["q1"], draws) / cal["n1"]
    q0 = rng.binomial(cal["n0"], cal["q0"], draws) / cal["n0"]
    keep = q0 + q1 > 1
    theta = np.clip((ps[keep] + q0[keep] - 1) / (q0[keep] + q1[keep] - 1), 0, 1)
    lo, hi = np.percentile(theta, [2.5, 97.5])
    return float(lo), float(hi)


def arrival_fraction(mature_delays, age: float) -> float:
    """F(age): share of a MATURE cohort's eventual positives that had arrived by `age` days.

    mature_delays: one delay in days per positive. Raise ValueError if empty.
    """
    d = np.asarray(mature_delays, float)
    if not d.size:
        raise ValueError("no mature positives to estimate from")
    return float(np.mean(d <= age))


def delay_adjusted_rate(n_seen: int, outcomes: int, fraction_arrived: float) -> float:
    """n_seen / (outcomes * F(d)). Raise ValueError unless 0 < F(d) <= 1."""
    if not 0 < fraction_arrived <= 1:
        raise ValueError("arrival fraction must be in (0, 1]")
    return n_seen / (outcomes * fraction_arrived)


def ppv(prior: float, sensitivity: float, fpr: float) -> float:
    """Share of alarms that are real. 0.0 if the detector never alarms."""
    hit, false = prior * sensitivity, (1 - prior) * fpr
    return hit / (hit + false) if hit + false else 0.0


def mature_quality(response_ids, labels, as_of: float) -> dict:
    """Join adjudication labels to responses as known at time `as_of` (days).

    labels: (response_id, is_bad, label_time). A label counts only if label_time <= as_of
    and its id is in response_ids. If an id has several such labels the LATEST wins.
    Return {"labelled": n, "bad": n_bad, "unlabelled": n}. Unlabelled is not "good".
    """
    ids = set(response_ids)
    latest = {}
    for rid, is_bad, when in labels:
        if rid in ids and when <= as_of and (rid not in latest or when >= latest[rid][1]):
            latest[rid] = (is_bad, when)
    return {"labelled": len(latest), "bad": sum(b for b, _ in latest.values()),
            "unlabelled": len(ids) - len(latest)}


def slice_report(rows, key: str) -> dict:
    """Per value of rows[key]: n, raw judge pass rate, true good rate."""
    groups: dict = {}
    for r in rows:
        groups.setdefault(r[key], []).append(r)
    return {k: {"n": len(v), "raw": sum(r["judge_pass"] for r in v) / len(v),
                "truth": sum(r["truth_good"] for r in v) / len(v)} for k, v in groups.items()}
