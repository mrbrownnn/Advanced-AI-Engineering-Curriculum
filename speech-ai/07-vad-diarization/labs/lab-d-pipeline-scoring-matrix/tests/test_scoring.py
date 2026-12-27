"""The scorer against Lesson 7.7 and against identities of the definition."""
import math

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from scoring import best_mapping, jer, no_score_zones, score, timeline

HC = "HINT: pyannote's number is a total width, md-eval's is per side (Lesson 7.7)."
A, B = "A", "B"

seg = st.tuples(st.integers(0, 60), st.integers(1, 20), st.sampled_from("ABC")).map(lambda s: (s[0] / 3, (s[0] + s[1]) / 3, s[2]))
segs = st.lists(seg, min_size=1, max_size=8)
FILE = [(0.0, 30.0)]


def test_worked_example():
    ref, hyp = [(0, 4, A), (2, 4, B)], [(0, 2, "x"), (1, 4, "y")]
    s = score(ref, hyp, [(0, 4)])
    assert (s["miss"], s["fa"], s["confusion"], s["total"]) == pytest.approx((2, 1, 0, 6)) and s["der"] == pytest.approx(0.5), \
        "HINT: four one-second pieces. Count speakers in each."


def test_overlap_and_quiet_speaker():
    assert score([(0, 4, A), (0, 4, B)], [(0, 4, "x")], [(0, 4)])["der"] == pytest.approx(0.5), "HINT: two people for 4 s are 8 s."
    ref = [(0, 540, A), (540, 600, B)]
    assert score(ref, [(0, 540, "x")], [(0, 600)])["der"] == pytest.approx(0.10)
    assert jer(ref, [(0, 540, "x")], [(0, 600)]) == pytest.approx(0.50), "HINT: every speaker has the same weight in JER."


def test_der_can_exceed_one_and_jer_cannot():
    ref, hyp = [(0, 1, A)], [(0, 10, "x"), (0, 10, "y")]
    assert score(ref, hyp, [(0, 10)])["der"] == pytest.approx(19), "HINT: false alarm has no upper limit."
    assert jer(ref, hyp, [(0, 10)]) == pytest.approx(0.9), "HINT: the union contains all the errors."


def test_collar_zones():
    ref = [(10, 20, A), (20.1, 30, B)]
    assert no_score_zones(ref, 0.0, "pyannote") == []
    assert np.allclose(no_score_zones(ref, 0.5, "pyannote"), [(9.75, 10.25), (19.75, 20.35), (29.75, 30.25)]), HC
    assert np.allclose(no_score_zones(ref, 0.25, "md-eval"), no_score_zones(ref, 0.5, "pyannote")), HC
    with pytest.raises(ValueError):
        no_score_zones(ref, 0.5, "other")


def test_collar_budget():
    ref = [(36 * i + 5, 36 * i + 20, A) for i in range(50)]                       # 100 boundaries in 1800 s
    def scored(**kw):
        return timeline(ref, [], [(0, 1800)], **kw)[0].sum()
    assert 1800 - scored(collar=0.25) == pytest.approx(25) and 1800 - scored(collar=0.25, semantics="md-eval") == pytest.approx(50), HC


def test_collar_forgives_a_small_boundary_error():
    ref, hyp = [(5, 10, A)], [(5.2, 10.3, "x")]
    assert score(ref, hyp, FILE)["der"] == pytest.approx(0.5 / 5)
    s = score(ref, hyp, FILE, collar=0.5)
    assert (s["miss"], s["total"]) == pytest.approx((0, 4.5)) and s["fa"] == pytest.approx(0.05), \
        "HINT: the zone also removes reference time, and it is centred on the REFERENCE boundary."


def test_skip_overlap_looks_at_the_reference_only():
    ref, hyp = [(0, 6, A), (4, 8, B)], [(0, 6, "x"), (1, 8, "y")]
    s = score(ref, hyp, FILE, skip_overlap=True)
    assert (s["total"], s["fa"], s["miss"]) == pytest.approx((6, 3, 0)), "HINT: system overlap is an error, not a reason to skip."


def test_mapping():
    ref, hyp = [(0, 10, A), (10, 19, B), (19, 28, A)], [(0, 19, "x"), (19, 28, "y")]
    assert best_mapping(ref, hyp, FILE) == {"x": B, "y": A} or score(ref, hyp, FILE)["confusion"] == pytest.approx(10), \
        "HINT: the longest shared time need not be part of the best mapping."
    assert score(ref, hyp, FILE)["confusion"] == pytest.approx(10)
    assert score(ref, hyp, FILE, mapping={"x": A})["confusion"] == pytest.approx(18), "HINT: use the mapping you are given."
    assert best_mapping([(0, 1, A)], [(5, 6, "x")], FILE) == {}, "HINT: no shared time, no pair."


def test_mapping_weighs_pieces_by_duration():
    ref = [(0, 10, A), (10, 11, B), (12, 13, B), (14, 15, B)]
    assert best_mapping(ref, [(0, 15, "x")], FILE) == {"x": A}, "HINT: 10 s in one piece beat 3 s in three pieces."


def test_uem_limits_everything():
    ref, hyp = [(0, 10, A)], [(5, 15, "x")]
    s = score(ref, hyp, [(6, 8), (12, 14)])
    assert (s["miss"], s["fa"], s["total"]) == pytest.approx((0, 2, 2)), "HINT: time outside the UEM does not exist."
    assert math.isnan(score(ref, hyp, [(20, 30)])["der"])


@settings(max_examples=80, deadline=None)
@given(segs, segs, st.booleans(), st.sampled_from([0.0, 0.3, 1.0]))
def test_identities(ref, hyp, skip, collar):
    kw = dict(skip_overlap=skip, collar=collar)
    s = score(ref, hyp, FILE, **kw)
    d, r, h, _, _ = timeline(ref, hyp, FILE, **kw)
    assert min(s["miss"], s["fa"], s["confusion"]) >= -1e-9
    assert s["total"] == pytest.approx(d @ r.sum(1)), "HINT: total is reference speaker-time in the scored region."
    assert s["fa"] - s["miss"] == pytest.approx(d @ h.sum(1) - s["total"]), "HINT: FA - miss = system time - reference time."
    renamed = [(a, b, {"A": "q", "B": "p", "C": "r"}[n]) for a, b, n in hyp]
    assert score(ref, renamed, FILE, **kw)["der"] == pytest.approx(s["der"], nan_ok=True), "HINT: system names carry no meaning."
    assert score(ref, hyp, FILE, collar=collar / 2, semantics="md-eval", skip_overlap=skip)["der"] == pytest.approx(s["der"], nan_ok=True), HC
    assert 0 <= jer(ref, hyp, FILE) <= 1 + 1e-9
    assert jer(ref, ref, FILE) == pytest.approx(0) and score(ref, ref, FILE, **kw)["miss"] == 0
