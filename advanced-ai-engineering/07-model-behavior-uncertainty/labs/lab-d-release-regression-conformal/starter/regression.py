"""Paired release comparison and evaluator crossing (Lesson 7.6)."""
from __future__ import annotations

import math


def paired_delta(old: list[int], new: list[int], z: float = 1.96) -> dict:
    """Compare two releases on the SAME items. old[i], new[i] are 0/1 correctness.

    Return "n", "fixed" (0 -> 1), "broken" (1 -> 0), "delta" (mean new - old) and
    "ci" = delta -/+ z * se, where se is the standard error of the mean of the
    per-item differences d_i in {-1, 0, 1}, using the plug-in (divide by n) variance.
    """
    raise NotImplementedError("HINT: Items that did not change carry no variance. Work with the per-item differences.")


def judge_cross(scores: dict[tuple[str, str], list[int]]) -> dict:
    """The 2x2 of Lesson 7.6. scores[(release, judge)] are 0/1 verdicts on the same
    items, with release in {"old", "new"} and judge in {"old", "new"}.

    Return "mean" (same keys -> mean score); "release_effect" {judge: new release
    minus old release under that judge}; "judge_effect" {release: new judge minus
    old judge on that release's outputs}; "naive" = the dashboard number, which
    compares (new, new) with (old, old).
    """
    raise NotImplementedError("HINT: In each effect exactly one of the two versions may change. In the naive number, both do.")


def diagnose(cross: dict, audit_delta: float, margin: float) -> str:
    """Return "evaluator", "model", "both" or "neither".

    cross: result of judge_cross. audit_delta: new minus old accuracy on the same
    raw outputs under blinded human adjudication. The evaluator moved when any
    judge_effect is at least `margin` in size. The model moved when |audit_delta|
    is at least `margin`. Do not infer a model change from a judge's scores.
    """
    raise NotImplementedError("HINT: Two separate questions with two separate pieces of evidence. Both can be true.")


def release_gate(slices: dict[str, dict], margins: dict[str, float]) -> dict[str, str]:
    """Verdict per PRE-DECLARED slice (the keys of margins). slices[name] is a paired_delta result.

    margin is the largest loss you tolerate, as a positive number. Compare the
    interval with -margin:
    - "block": the whole interval is below -margin (the loss is too big);
    - "pass": the whole interval is above -margin (a loss that big is ruled out);
    - "inconclusive": the interval contains -margin, or the slice has no data. Get
      more items; this is not a pass.
    """
    raise NotImplementedError('HINT: "Not significantly worse" and "shown to be not much worse" are different statements. A pass needs the second.')
