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
    raise NotImplementedError("HINT: check that the ledger reconciles first; then only the denominator and the good set change")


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
    raise NotImplementedError("HINT: for each SLI ask: which events are eligible, and which of them are bad?")
