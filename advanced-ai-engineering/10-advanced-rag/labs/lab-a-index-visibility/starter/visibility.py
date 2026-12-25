"""Visibility and consistent reads (Lessons 10.1-10.2). You write all four functions."""
from __future__ import annotations

from dataclasses import dataclass

from substrate import Representation  # noqa: F401


@dataclass(frozen=True)
class ReadResult:
    status: str                      # "complete" | "partial" | "abstain"
    versions: dict[str, int]         # doc_id -> the single version this request may use
    dropped: tuple[str, ...] = ()    # doc_ids withheld because representations disagree
    unavailable: tuple[str, ...] = ()  # names of representations that cannot serve the pin
    stale: bool = False              # some representation has progressed beyond the pin


def progress_watermark(decided: set[int], base: int = 0) -> int:
    """Largest s such that every sequence number in base+1..s is in `decided`.

    `base` is the last sequence number known complete before this window.
    Returns base if base+1 is missing.
    """
    raise NotImplementedError("HINT: Lesson 10.2 works the case where 100, 101 and 103 are visible")


def visibility_split(t_event: float, t_write: float, t_visible: float) -> dict[str, float]:
    """{"total": L_vis, "before_write": ..., "after_write": ...} in seconds.

    Raise ValueError unless t_event <= t_write <= t_visible.
    """
    raise NotImplementedError("HINT: the start endpoint is the source event, not the write")


def stale_fraction(probes: list[tuple[float, str]], visible_at: dict[str, float]) -> float:
    """Share of probes (time_s, replica) that ran strictly before that replica's visible time.

    Raise ValueError for an empty probe list.
    """
    raise NotImplementedError("HINT: each probe is judged against its own replica")


def pinned_read(reps: list[Representation], doc_ids: list[str], pin: int,
                tombstones: dict[str, int], base: int = 0) -> ReadResult:
    """Read doc_ids from every representation at one snapshot `pin`.

    Rules:
    1. A representation whose progress watermark (computed from `base`) is below `pin`
       cannot serve. List it in `unavailable`. If none can serve, abstain with no versions.
    2. A representation that retains generations is read as of `pin`. One that keeps only
       the latest version is read at latest, and a hit newer than `pin` must not be used.
    3. `tombstones` maps doc_id -> sequence number of its newest known delete, possibly
       newer than `pin`. A version produced at or before that delete is never returned.
       Hiding a deleted document is correct behaviour, so it does not make a read partial.
    4. A document is returned only if all serving representations offer the same version.
       A document that is offered or was filtered by rule 2 in some of them, without
       agreement, goes to `dropped`. A document that none of them has is simply absent.
    5. status is "partial" if anything was dropped or unavailable, else "complete".
    6. stale is True if any representation's watermark is above `pin`.
    """
    raise NotImplementedError("HINT: replay the five policies of the mixed-version table by hand first")
