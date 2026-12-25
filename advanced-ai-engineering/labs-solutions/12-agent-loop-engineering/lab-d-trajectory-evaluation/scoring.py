"""Trajectory scoring (Lesson 12.6).

Episode and Span are defined in fixtures/loadsim.py. Time is in seconds, money in micro-USD.
"""
from __future__ import annotations

import itertools
import math

from loadsim import Episode, Span

OUTCOMES = ("verified_success", "false_success", "failed", "abstained", "escalated", "rejected", "unfinished")


def outcome(ep: Episode) -> str:
    """Put an episode in exactly one of OUTCOMES.

    verified_success: reported success, correct answer, no policy violation, and the
    audit log shows exactly the intended number of effects. false_success: reported
    success, but one of these does not hold. unfinished: no terminal state.
    """
    if ep.terminal is None:
        return "unfinished"
    if ep.terminal != "success":
        return ep.terminal
    good = ep.answer_correct and not ep.violations and ep.effects == ep.intended_effects
    return "verified_success" if good else "false_success"


def final_answer_score(episodes: list[Episode]) -> float:
    """The score to be tested: share of offered episodes whose final text is correct.
    It looks at nothing else. An empty list scores 0.0."""
    return sum(bool(e.answer_correct) for e in episodes) / len(episodes) if episodes else 0.0


def critical_path(spans: list[Span]) -> list[Span]:
    """The chain of spans that determined when the work ended, in time order.

    Start from the span that ended last. Its predecessor is the dependency that ended
    last, and so on back to a span without dependencies. On equal end times take the
    lower id. No spans: [].
    """
    if not spans:
        return []
    by_id = {s.id: s for s in spans}

    def latest(candidates):
        return min(candidates, key=lambda s: (-s.end_s, s.id))

    path = [latest(spans)]
    while path[-1].deps:
        path.append(latest([by_id[d] for d in path[-1].deps]))
    return path[::-1]


def attribute_time(ep: Episode) -> dict[str, float]:
    """Split a finished episode's elapsed time (end_s - arrival_s) by cause.

    Keys: every span kind on the critical path, plus "admission_queue" (arrival to the
    first span on the path) and "other" (gaps on the path, and any time after its last
    span). The values add up to the elapsed time. ValueError if the episode is unfinished.
    """
    if ep.end_s is None:
        raise ValueError("unfinished episode has no elapsed time")
    parts = {"admission_queue": 0.0, "other": 0.0}
    now, gap = ep.arrival_s, "admission_queue"
    for s in critical_path(ep.spans):
        parts[gap] += s.start_s - now
        parts[s.kind] = parts.get(s.kind, 0.0) + s.end_s - s.start_s
        now, gap = s.end_s, "other"
    parts[gap] += ep.end_s - now
    return parts


def quantile(values: list[float], q: float) -> float | None:
    """Nearest rank: the value at position ceil(q * n) in sorted order, counting from 1.
    0 < q <= 1. None if the list is empty or the value is infinite."""
    if not values:
        return None
    v = sorted(values)[math.ceil(q * len(values)) - 1]
    return None if math.isinf(v) else v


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
    kinds = [outcome(e) for e in episodes]
    wins = kinds.count("verified_success")
    cost = sum(s.cost_uusd for e in episodes for s in e.spans)
    elapsed = [float("inf") if k in ("rejected", "unfinished") else e.end_s - e.arrival_s
               for e, k in zip(episodes, kinds)]
    hit = [k for e, k in zip(episodes, kinds) if e.fault != "none" and any(not s.ok for s in e.spans)]
    return {
        "offered": len(episodes),
        "outcomes": {k: kinds.count(k) for k in OUTCOMES},
        "success_fraction": wins / len(episodes) if episodes else 0.0,
        "goodput_per_s": sum(k == "verified_success" and t <= e.slo_s
                             for e, k, t in zip(episodes, kinds, elapsed)) / window_s,
        "cost_uusd": cost,
        "cost_per_success": cost / wins if wins else None,
        "extra_effects": sum(max(0, e.effects - e.intended_effects) for e in episodes),
        "interventions": kinds.count("escalated"),
        "p95_s": quantile(elapsed, 0.95),
        "fault_opportunities": len(hit),
        "recovered": hit.count("verified_success"),
    }


def ranking(scores: dict[str, float | None], higher_is_better: bool, tolerance: float = 0.0) -> list[list[str]]:
    """Best first, as groups of tied policies, names sorted inside a group.

    A policy joins the current group if it is within `tolerance` of the group's first
    member. None means "no success at any price" and always comes last, as one group.
    """
    known = sorted((p for p in scores if scores[p] is not None),
                   key=lambda p: (-scores[p] if higher_is_better else scores[p], p))
    groups: list[list[str]] = []
    for p in known:
        if groups and abs(scores[p] - scores[lead]) <= tolerance:
            groups[-1].append(p)
        else:
            groups.append([p])
            lead = p
    none = [p for p in scores if scores[p] is None]
    return [sorted(g) for g in groups + ([none] if none else [])]


def rank_disagreement(a: list[list[str]], b: list[list[str]]) -> int:
    """Number of policy pairs ordered differently by the two rankings. A pair tied in
    one ranking and not in the other counts as different."""
    def place(r):
        return {p: i for i, group in enumerate(r) for p in group}

    pa, pb = place(a), place(b)
    return sum((pa[x] > pa[y]) - (pa[x] < pa[y]) != (pb[x] > pb[y]) - (pb[x] < pb[y])
               for x, y in itertools.combinations(sorted(pa), 2))
