"""DER, its components, and JER on exact timelines (Lesson 7.7). You write this file.

A segment is (start, end, speaker) in seconds with end > start. Segment lists may be
unsorted. The same speaker may have overlapping segments; that counts as one speaker.
A UEM is a list of (start, end) regions. Everything outside it is not scored.
Do not cut time into frames: the answer must be exact for any boundary.
"""
from __future__ import annotations

SEMANTICS = ("pyannote", "md-eval")


def no_score_zones(ref, collar: float, semantics: str) -> list[tuple[float, float]]:
    """The time a collar removes: sorted, disjoint (start, end) zones around every start and end in ref.

    "pyannote"  `collar` is the TOTAL width of each zone
    "md-eval"   `collar` is the width on EACH side
    Zones that touch or overlap are merged. collar 0 gives []. Zones may leave the file.
    Raise ValueError for other semantics.
    """
    raise NotImplementedError("HINT: how far does the zone reach on one side of a boundary?")


def timeline(ref, hyp, uem, collar=0.0, semantics="pyannote", skip_overlap=False):
    """(durations [n], ref_active [n, R], hyp_active [n, H], ref_names, hyp_names).

    Cut the time axis at every boundary of ref, hyp, uem, and the collar zones. Between two
    cuts nothing changes. Keep the pieces inside the uem and outside the zones, and with
    skip_overlap=True drop those where two or more REFERENCE speakers are active. Names are
    sorted. All arrays are numpy; the activity arrays are bool.
    """
    raise NotImplementedError("HINT: np.unique of all boundaries, then test the middle of each piece.")


def best_mapping(ref, hyp, uem, **options) -> dict:
    """{hyp name: ref name}: the one-to-one mapping with the most shared scored time.

    Leave out pairs that share no time. options are those of timeline().
    """
    raise NotImplementedError("HINT: shared time is a matrix product weighted by duration.")


def score(ref, hyp, uem, mapping: dict | None = None, **options) -> dict:
    """{"miss", "fa", "confusion", "total", "der"}: four numbers in speaker-seconds and their ratio.

    mapping=None means best_mapping with the same arguments. der is nan when total is 0.
    """
    raise NotImplementedError("HINT: per piece you need three counts: reference, system, and correct speakers.")


def jer(ref, hyp, uem) -> float:
    """Jaccard error rate, no collar, overlap scored, with best_mapping.

    Mean over the reference speakers with scored time. An unmapped speaker has error 1.
    """
    raise NotImplementedError("HINT: (false alarm + miss) / union, for one pair of speakers at a time.")
