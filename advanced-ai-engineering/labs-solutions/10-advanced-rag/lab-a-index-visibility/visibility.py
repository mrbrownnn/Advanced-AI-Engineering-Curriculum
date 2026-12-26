"""Visibility and consistent reads (Lessons 10.1-10.2). Reference."""
from __future__ import annotations

from dataclasses import dataclass

from substrate import Representation


@dataclass(frozen=True)
class ReadResult:
    status: str                      # "complete" | "partial" | "abstain"
    versions: dict[str, int]         # doc_id -> the single version this request may use
    dropped: tuple[str, ...] = ()    # doc_ids withheld because representations disagree
    unavailable: tuple[str, ...] = ()  # names of representations that cannot serve the pin
    stale: bool = False              # some representation has progressed beyond the pin


def progress_watermark(decided: set[int], base: int = 0) -> int:
    s = base
    while s + 1 in decided:
        s += 1
    return s


def visibility_split(t_event: float, t_write: float, t_visible: float) -> dict[str, float]:
    if not t_event <= t_write <= t_visible:
        raise ValueError("need t_event <= t_write <= t_visible")
    return {"total": t_visible - t_event, "before_write": t_write - t_event,
            "after_write": t_visible - t_write}


def stale_fraction(probes: list[tuple[float, str]], visible_at: dict[str, float]) -> float:
    if not probes:
        raise ValueError("no probes")
    return sum(t < visible_at[r] for t, r in probes) / len(probes)


def pinned_read(reps: list[Representation], doc_ids: list[str], pin: int,
                tombstones: dict[str, int], base: int = 0) -> ReadResult:
    marks = {rep.name: progress_watermark(rep.decided, base) for rep in reps}
    serving = [rep for rep in reps if marks[rep.name] >= pin]
    unavailable = tuple(rep.name for rep in reps if marks[rep.name] < pin)
    stale = any(m > pin for m in marks.values())
    if not serving:
        return ReadResult("abstain", {}, (), unavailable, stale)
    versions, dropped = {}, []
    for doc in doc_ids:
        offers = []                       # one entry per serving representation
        for rep in serving:
            hit = rep.get(doc, at=pin) if rep.retains else rep.latest(doc)
            if hit and hit.seq <= tombstones.get(doc, -1):
                hit = None                # deleted: hidden, not "missing"
            offers.append("newer" if hit and hit.seq > pin else hit and hit.version)
        if all(o is None for o in offers):
            continue
        if len(set(offers)) == 1 and offers[0] != "newer":
            versions[doc] = offers[0]
        else:
            dropped.append(doc)
    status = "partial" if dropped or unavailable else "complete"
    return ReadResult(status, versions, tuple(dropped), unavailable, stale)
