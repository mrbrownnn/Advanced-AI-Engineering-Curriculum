"""Provided plumbing for Lab C, part 1: sources, the Lesson 10.4 table, two shortcut policies,
and a seeded generator of conflict cases with a hidden truth.

Dates are ISO strings, so plain string comparison orders them.
"""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Source:
    source_id: str
    lineage: str                       # versions of one document share a lineage
    version: int
    tier: str                          # "A" (policy owner) > "B" > "C" (unreviewed)
    scope: str | None                  # "global", a region such as "EU", or None if unstated
    published: str
    valid_from: str | None             # None if unstated
    value: str
    content_hash: str
    valid_to: str | None = None        # first day it no longer applies
    supersedes: tuple[str, ...] = ()   # source_ids this source says it replaces
    confirms: tuple[str, ...] = ()     # source_ids this source says are still in force
    deleted: bool = False              # tombstoned in the source system


def lesson_table() -> list[Source]:
    """The five sources of Lesson 10.4. S4 arrives as ten mirrored copies."""
    s4 = Source("S4", "wiki", 1, "C", None, "2026-03-01", None, "150 EUR", "h-wiki")
    return [
        Source("S1", "travel-policy", 3, "A", "global", "2026-01-10", "2026-01-01", "100 EUR", "h1"),
        Source("S2", "travel-policy", 4, "A", "global", "2026-02-20", "2026-04-01", "120 EUR", "h2", supersedes=("S1",)),
        Source("S3", "eu-addendum", 1, "A", "EU", "2025-11-01", "2025-12-01", "90 EUR", "h3"),
        *[replace(s4, source_id=f"S4.{i}", lineage=f"mirror-{i}") for i in range(10)],
        Source("S5", "hr-faq", 1, "B", "EU", "2026-01-15", None, "100 EUR", "h5"),
    ]


def newest_wins(sources, scope, at) -> str | None:
    """Shortcut 1: the most recently published source."""
    return max(sources, key=lambda s: (s.published, s.source_id)).value if sources else None


def majority_wins(sources, scope, at) -> str | None:
    """Shortcut 2: the value stated by most documents."""
    return Counter(s.value for s in sources).most_common(1)[0][0] if sources else None


@dataclass(frozen=True)
class ConflictCase:
    case_id: int
    kind: str
    sources: tuple[Source, ...]
    scope: str
    at: str
    truth: str | None                  # None: even the owners have not settled it


def make_cases(n: int, seed: int, record_rate: float, dated_rate: float = 0.9) -> list[ConflictCase]:
    """A hidden history decides the truth; metadata then records it imperfectly.

    INPUTS, not findings:
    record_rate: chance that the owner writes down what a new global policy means for an
                 existing regional rule (a supersedes or a confirms entry).
    dated_rate:  chance that a tier-A source states valid_from.
    Half of the later global policies are meant to replace the regional rule.
    """
    rng, out = random.Random(seed), []
    for i in range(n):
        def dated(d):
            return d if rng.random() < dated_rate else None
        kind = rng.choice(["future global", "region then global", "region only", "equal authority", "global only"])
        at, vals = "2026-06-15", [f"{v} EUR" for v in rng.sample(range(50, 200, 5), 5)]
        g1 = Source("G1", "global", 1, "A", "global", "2025-01-05", dated("2025-01-01"), vals[0], "g1")
        src, truth = [g1], vals[0]
        region = Source("R1", "region", 1, "A", "EU", "2025-06-01", dated("2025-07-01"), vals[1], "r1")
        if kind == "future global":
            src.append(Source("G2", "global", 2, "A", "global", "2026-06-01", dated("2026-09-01"), vals[2], "g2",
                              supersedes=("G1",)))
        elif kind == "region only":
            src.append(region)
            truth = vals[1]
        elif kind == "region then global":
            replaces, recorded = rng.random() < 0.5, rng.random() < record_rate
            src += [region, Source("G2", "global", 2, "A", "global", "2026-02-01", dated("2026-03-01"), vals[2], "g2",
                                   supersedes=("G1", "R1") if replaces and recorded else ("G1",),
                                   confirms=("R1",) if recorded and not replaces else ())]
            truth = vals[2] if replaces else vals[1]
        elif kind == "equal authority":
            src += [region, Source("F1", "finance-rule", 1, "A", "EU", "2025-08-01", dated("2025-08-01"), vals[3], "f1")]
            truth = None
        for m in range(rng.choice([0, 0, 3, 8])):       # recent copies of an outdated page
            src.append(Source(f"M{m}", f"mirror-{m}", 1, "C", None, "2026-06-10", None, vals[4], "mirror"))
        if rng.random() < 0.15:
            src.append(Source("D1", "withdrawn", 1, "A", "EU", "2026-05-01", "2026-05-01", "10 EUR", "d1", deleted=True))
        rng.shuffle(src)
        out.append(ConflictCase(i, kind, tuple(src), "EU", at, truth))
    return out
