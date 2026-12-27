"""Decision rules, checked on README numbers and on hand-made score traces."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from audit import attribute, calibrate, chance_match, flagged_fraction, islands, wilson
from toy_audio import make_clip
from toy_seal import ToySeal


def trace(total, *regions):
    s = np.full(total, 0.1)
    for a, b in regions:
        s[a:b] = 0.9
    return s


def test_worked_fractions():
    assert flagged_fraction(trace(250, (100, 150))) == pytest.approx(0.2)
    assert flagged_fraction(trace(300, (0, 15), (100, 115), (200, 215))) == pytest.approx(0.15)
    assert flagged_fraction(np.ones(100)) == 1.0 and flagged_fraction([]) == 0.0
    assert flagged_fraction([0.5, 0.5]) == 0.0, "HINT: strictly above the threshold."
    assert flagged_fraction([0.5, 0.7], 0.4) == 1.0 and flagged_fraction([0.5, 0.7], 0.6) == 0.5


def test_islands_find_what_the_fraction_hides():
    s = trace(250, (100, 150))
    assert flagged_fraction(s) < 0.5 and islands(s) == [(100, 150)], "HINT: [start, end) in frames."
    assert islands(trace(300, (0, 15), (285, 300))) == [(0, 15), (285, 300)], "HINT: check both ends of the clip."


def test_islands_gaps_and_noise():
    s = trace(60, (10, 20), (21, 30), (40, 43), (50, 51))
    assert islands(s) == [(10, 30)], "HINT: one missed frame does not end a region; three flagged frames are not one."
    assert islands(s, max_gap=0) == [(10, 20), (21, 30)]
    assert islands(s, max_gap=10) == [(10, 51)]
    assert islands(trace(20, (2, 5), (6, 8))) == [(2, 8)], "HINT: count flagged frames over the whole region."
    assert islands(trace(20, (2, 4), (5, 7))) == [], "HINT: 4 flagged frames in a region 5 frames long."
    assert islands(np.zeros(10)) == []


@settings(max_examples=60, deadline=None)
@given(st.lists(st.floats(0, 1), min_size=1, max_size=60), st.sampled_from([0.0, 0.01, 0.1, 0.5]))
def test_calibration_keeps_its_promise(values, target):
    t = calibrate(values, target)
    v = np.array(values)
    assert t in v and np.mean(v > t) <= target + 1e-12, "HINT: how many clean values may stay above t?"
    lower = v[v < t]
    if len(lower):
        assert np.mean(v > lower.max()) > target, "HINT: a smaller observed value would also keep the promise."


def test_wilson():
    assert wilson(0, 60) == (pytest.approx(0, abs=1e-12), pytest.approx(0.0602, abs=1e-3)), \
        "HINT: zero false positives in 60 clips do not prove a zero rate."
    assert wilson(5, 10) == (pytest.approx(0.2366, abs=1e-3), pytest.approx(0.7634, abs=1e-3))
    low, high = wilson(60, 60)
    assert high == pytest.approx(1) and low == pytest.approx(0.9398, abs=1e-3)
    assert wilson(0, 0) == (0.0, 1.0)


def test_attribution():
    ids = {"a": (0,) * 16, "b": (1,) * 16, "c": (0,) * 8 + (1,) * 8}
    assert attribute((0,) * 16, ids, 0) == "a"
    assert attribute((1,) + (0,) * 15, ids, 0) is None and attribute((1,) + (0,) * 15, ids, 1) == "a"
    tie = (0,) * 8 + (1,) * 4 + (0,) * 4
    assert attribute(tie, ids, 8) is None, "HINT: two IDs are 4 bits away."
    assert attribute((0,) * 16, {}, 3) is None
    with pytest.raises(ValueError):
        attribute((0,) * 8, ids, 8)


def test_chance_matches():
    assert chance_match(16, 1) == pytest.approx(1 / 65536)
    assert chance_match(16, 1000) == pytest.approx(0.0153, abs=2e-4), "HINT: README worked example."
    assert chance_match(16, 1, 1) == pytest.approx(17 / 65536), "HINT: how many messages are within one bit?"
    rng = np.random.default_rng(0)
    ids = rng.integers(0, 2, (100, 16))
    hits = np.mean([(np.abs(ids - m).sum(1) <= 2).any() for m in rng.integers(0, 2, (4000, 16))])
    assert chance_match(16, 100, 2) == pytest.approx(hits, abs=0.03)


def test_rules_on_the_toy_detector():
    seal, message = ToySeal(5), np.random.default_rng(1).integers(0, 2, 16)
    host, voice = make_clip("vowels", 10, 1), make_clip("vowels", 2, 2)
    clip = host.copy()
    clip[64000 + 123:64000 + 123 + len(voice)] = seal.embed(voice, message)
    scores, bits = seal.detect(clip)
    assert flagged_fraction(scores) < 0.5
    found = islands(scores)
    assert len(found) == 1 and abs(found[0][0] - 100) <= 3 and abs(found[0][1] - 150) <= 3
    assert (bits == message).all() and islands(seal.detect(host)[0]) == []
