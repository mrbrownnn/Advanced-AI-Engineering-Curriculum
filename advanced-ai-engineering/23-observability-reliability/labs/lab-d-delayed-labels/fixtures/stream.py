"""Weekly cohorts of responses with a judge, a slower human audit, and complaints.

Provided plumbing. All rates are made up. `truth_good` is known here because this is a
simulator; in a real system you only have it for adjudicated samples.
"""
from __future__ import annotations

import numpy as np

# Chance that the judge passes a response of each kind, under rubric v1.
JUDGE_V1 = {"good": 0.92, "wrong_fact": 0.10, "bad_format": 0.35, "confident_novel": 0.95}
JUDGE_V2 = {**JUDGE_V1, "good": 0.80}
BASE = {"good": 0.88, "wrong_fact": 0.08, "bad_format": 0.04}
WEEK_MIX = [BASE, BASE, BASE, BASE,
            {"good": 0.85, "wrong_fact": 0.03, "bad_format": 0.12},
            {"good": 0.82, "wrong_fact": 0.06, "bad_format": 0.03, "confident_novel": 0.09},
            {"good": 0.82, "wrong_fact": 0.06, "bad_format": 0.03, "confident_novel": 0.09},
            BASE]
RUBRIC_BY_WEEK = ["v1"] * 7 + ["v2"]
ARRIVAL_DAYS, ARRIVAL_CDF = [0, 1, 7, 30, 60], [0.0, 0.40, 0.75, 0.95, 1.0]


def responses(week: int, n: int = 4000, seed: int = 0) -> list:
    """One dict per response: id, week, rubric, kind, truth_good, judge_pass, length."""
    rng = np.random.default_rng([seed, week])
    mix = WEEK_MIX[week]
    judge = JUDGE_V1 if RUBRIC_BY_WEEK[week] == "v1" else JUDGE_V2
    kinds = rng.choice(list(mix), size=n, p=list(mix.values()))
    out = []
    for i, kind in enumerate(kinds.tolist()):
        long = rng.random() < (0.9 if kind == "confident_novel" else 0.3)
        out.append({"id": f"w{week}-{i:05d}", "week": week, "rubric": RUBRIC_BY_WEEK[week],
                    "kind": kind, "truth_good": kind == "good",
                    "judge_pass": bool(rng.random() < judge[kind]),
                    "length": "long" if long else "short"})
    return out


def audit(rows: list, k: int = 300, seed: int = 0) -> list:
    """A uniform random sample of k responses sent to independent human adjudication."""
    rng = np.random.default_rng([seed, 99, rows[0]["week"]])
    return [rows[i] for i in rng.choice(len(rows), size=k, replace=False)]


def calibration_set(size: int, seed: int = 0) -> list:
    """Adjudicated responses from the week-0 mix under rubric v1, separate from the cohorts."""
    return responses(0, n=size, seed=seed + 10_000)


def complaint_delays(rows: list, seed: int = 0) -> list:
    """(response id, delay in days) for every truly bad response: it eventually complains."""
    rng = np.random.default_rng([seed, 7, rows[0]["week"]])
    bad = [r["id"] for r in rows if not r["truth_good"]]
    days = np.interp(rng.random(len(bad)), ARRIVAL_CDF, ARRIVAL_DAYS)
    return list(zip(bad, days.tolist()))
