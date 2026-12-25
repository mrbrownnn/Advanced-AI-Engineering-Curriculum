"""Auditable conflict policy (Lesson 10.4). Reference."""
from __future__ import annotations

from dataclasses import dataclass

from sources import Source


@dataclass(frozen=True)
class Resolution:
    state: str                     # "resolved" | "unresolved" | "no_evidence"
    values: tuple[str, ...]        # distinct surviving values, sorted; one if resolved
    cited: tuple[str, ...]         # surviving source_ids, sorted
    dissent: tuple[str, ...]       # source_ids removed by rule 3 whose value is not in `values`, sorted
    trace: tuple[tuple[str, tuple[str, ...]], ...]  # ("rule 1", sorted kept ids) ... ("rule 5", ...)


TIERS = {"A": 0, "B": 1, "C": 2}


def _age(s: Source):
    return (s.valid_from or "", s.version)


def _collapse(sources):
    kept = []
    for s in sorted((s for s in sources if not s.deleted), key=lambda s: (TIERS[s.tier], s.source_id)):
        if not any(k.content_hash == s.content_hash or (k.lineage, k.version) == (s.lineage, s.version) for k in kept):
            kept.append(s)
    return kept


def _applies(s, scope, at):
    return (s.scope in (scope, "global", None) and (s.valid_from is None or s.valid_from <= at)
            and (s.valid_to is None or at < s.valid_to))


def _top_tier(sources):
    dated = [s for s in sources if s.valid_from]
    best = min((TIERS[s.tier] for s in dated or sources), default=None)
    return [s for s in sources if TIERS[s.tier] == best and (s.valid_from or not dated)
            or dated and not s.valid_from and TIERS[s.tier] < best]


def _latest(sources):
    return [s for s in sources if _age(s) == max(_age(o) for o in sources if o.lineage == s.lineage)]


def _specific_over_general(sources, scope, strict):
    specific = [s for s in sources if s.scope == scope]
    general = [s for s in sources if s.scope != scope]
    if not specific or not general:
        return sources
    current = _latest(general)

    def later(g, s):
        return bool(g.valid_from and s.valid_from and g.valid_from > s.valid_from)

    left = [s for s in specific if not any(later(g, s) and s.source_id in g.supersedes for g in current)]
    if not left:
        return general
    if not strict:
        return left
    open_question = [g for g in current if any(later(g, s) and s.source_id not in g.supersedes + g.confirms for s in left)]
    return left + open_question


def resolve(sources: list[Source], scope: str, at: str, strict: bool = False) -> Resolution:
    trace, removed_by_tier = [], []
    kept = list(sources)
    for i, rule in enumerate([_collapse, lambda ss: [s for s in ss if _applies(s, scope, at)], _top_tier,
                              lambda ss: _specific_over_general(ss, scope, strict), _latest], 1):
        before, kept = kept, rule(kept)
        if i == 3:
            removed_by_tier = [s for s in before if s not in kept]
        trace.append((f"rule {i}", tuple(sorted(s.source_id for s in kept))))
    values = tuple(sorted({s.value for s in kept}))
    state = "no_evidence" if not values else "resolved" if len(values) == 1 else "unresolved"
    dissent = tuple(sorted(s.source_id for s in removed_by_tier if s.value not in values))
    return Resolution(state, values, tuple(sorted(s.source_id for s in kept)), dissent, tuple(trace))
