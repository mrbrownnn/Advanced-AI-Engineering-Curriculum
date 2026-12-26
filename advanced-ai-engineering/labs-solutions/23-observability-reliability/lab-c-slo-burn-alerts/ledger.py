"""Offered-outcome views of a ledger, and the per-minute SLIs the alerts read."""
from __future__ import annotations

SLIS = ("offered", "span_success", "completeness", "quality")


def sli_views(c: dict) -> dict:
    """The denominator views of Lesson 23.3.

    c has: offered, rejected, ok, error, timeout, cancelled, unfinished, good
    (good = completed and passing latency and schema). Raise ValueError if the terminal
    states plus rejected and unfinished do not add up to offered.

    Return fractions under these keys:
      completion_conditioned  ok / (ok + error)
      admitted_completion     ok / (offered - rejected)
      offered_completion      ok / offered
      offered_good            good / offered
      good_excl_cancelled     good / (offered - cancelled)
      bounds                  (good / offered, (good + unfinished) / offered)
    """
    total = sum(c[k] for k in ("rejected", "ok", "error", "timeout", "cancelled", "unfinished"))
    if total != c["offered"]:
        raise ValueError(f"ledger does not reconcile: {total} != {c['offered']}")
    n, good = c["offered"], c["good"]
    return {
        "completion_conditioned": c["ok"] / (c["ok"] + c["error"]),
        "admitted_completion": c["ok"] / (n - c["rejected"]),
        "offered_completion": c["ok"] / n,
        "offered_good": good / n,
        "good_excl_cancelled": good / (n - c["cancelled"]),
        "bounds": (good / n, (good + c["unfinished"]) / n),
    }


def bad_total(minute, sli: str) -> tuple:
    """(bad events, eligible events) of one Minute for one SLI.

    offered       every terminal state reached this minute, rejections included.
                  bad = rejected + slow + error + timeout + cancelled
                  (declared policy: a cancellation counts as bad)
    span_success  diagnostic only: exported_error out of exported
    completeness  admitted terminal states (all but rejected); bad = those without an
                  exported span
    quality       labels that matured this minute; bad = labels_bad
    Raise ValueError for an unknown name.
    """
    m = minute
    admitted = m.ok + m.slow + m.error + m.timeout + m.cancelled
    if sli == "offered":
        return m.rejected + m.slow + m.error + m.timeout + m.cancelled, admitted + m.rejected
    if sli == "span_success":
        return m.exported_error, m.exported
    if sli == "completeness":
        return admitted - m.exported, admitted
    if sli == "quality":
        return m.labels_bad, m.labels
    raise ValueError(sli)
