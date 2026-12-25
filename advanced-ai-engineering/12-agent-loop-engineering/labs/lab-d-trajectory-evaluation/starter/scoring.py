"""Trajectory scoring (Lesson 12.6). Fill the bodies.

Episode and Span are defined in fixtures/loadsim.py. Time is in seconds, money in micro-USD.
"""
from __future__ import annotations

from loadsim import Episode, Span  # noqa: F401

OUTCOMES = ("verified_success", "false_success", "failed", "abstained", "escalated", "rejected", "unfinished")


def outcome(ep: Episode) -> str:
    """Put an episode in exactly one of OUTCOMES.

    verified_success: reported success, correct answer, no policy violation, and the
    audit log shows exactly the intended number of effects. false_success: reported
    success, but one of these does not hold. unfinished: no terminal state.
    """
    raise NotImplementedError("HINT: the agent's own report is one input, the audit log is another")


def final_answer_score(episodes: list[Episode]) -> float:
    """The score to be tested: share of offered episodes whose final text is correct.
    It looks at nothing else. An empty list scores 0.0."""
    raise NotImplementedError("HINT: this one is meant to be blind to effects, time and cost")


def critical_path(spans: list[Span]) -> list[Span]:
    """The chain of spans that determined when the work ended, in time order.

    Start from the span that ended last. Its predecessor is the dependency that ended
    last, and so on back to a span without dependencies. On equal end times take the
    lower id. No spans: [].
    """
    raise NotImplementedError("HINT: walk backwards through deps")


def attribute_time(ep: Episode) -> dict[str, float]:
    """Split a finished episode's elapsed time (end_s - arrival_s) by cause.

    Keys: every span kind on the critical path, plus "admission_queue" (arrival to the
    first span on the path) and "other" (gaps on the path, and any time after its last
    span). The values add up to the elapsed time. ValueError if the episode is unfinished.
    """
    raise NotImplementedError("HINT: parallel branches overlap; only one of them is on the path")


def quantile(values: list[float], q: float) -> float | None:
    """Nearest rank: the value at position ceil(q * n) in sorted order, counting from 1.
    0 < q <= 1. None if the list is empty or the value is infinite."""
    raise NotImplementedError("HINT: no interpolation")


def report(episodes: list[Episode], window_s: float) -> dict:
    """Score ALL offered episodes. Keys:

    offered            number of episodes
    outcomes           {outcome: count} with every name in OUTCOMES
    success_fraction   verified successes / offered (0.0 if none offered)
    goodput_per_s      verified successes that met their SLO (elapsed <= slo_s) / window_s
    cost_uusd          all spans of all episodes, failed attempts and unfinished work included
    cost_per_success   cost_uusd / verified successes, or None if there are none
    extra_effects      sum of effects beyond the intended number
    interventions      episodes handed to a person
    p95_s              quantile 0.95 of elapsed time over offered episodes; an episode that
                       was rejected or is unfinished counts as infinite
    fault_opportunities  episodes whose fault is not "none" and that have at least one failed span
    recovered          those of them that ended as verified_success
    """
    raise NotImplementedError("HINT: which missing class would make the policy look better?")


def ranking(scores: dict[str, float | None], higher_is_better: bool, tolerance: float = 0.0) -> list[list[str]]:
    """Best first, as groups of tied policies, names sorted inside a group.

    A policy joins the current group if it is within `tolerance` of the group's first
    member. None means "no success at any price" and always comes last, as one group.
    """
    raise NotImplementedError("HINT: sort, then group; None cannot be compared with a number")


def rank_disagreement(a: list[list[str]], b: list[list[str]]) -> int:
    """Number of policy pairs ordered differently by the two rankings. A pair tied in
    one ranking and not in the other counts as different."""
    raise NotImplementedError("HINT: compare each pair's relation: before, tied, after")
