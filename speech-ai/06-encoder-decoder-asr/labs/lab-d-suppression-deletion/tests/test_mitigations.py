"""The three mitigations on hand-made inputs, and one check on synthetic audio."""
import numpy as np
import pytest

from mitigations import bag_filter, build_bag, drop_isolated, vad_spans
from toy_recognizer import Emission, level_db, make_speech


def levels(*blocks):
    return np.concatenate([np.full(n, db, float) for n, db in blocks])


def close(got, want):
    return len(got) == len(want) and np.allclose(got, want) if want else got == []


def test_vad_drops_short_runs_before_extending():
    x = levels((50, -60), (9, -20), (50, -60), (10, -20), (50, -60))
    assert close(vad_spans(x, -40), [(0.89, 1.39)]), "HINT: 90 ms is too short, 100 ms is kept and grows by 0.2 s."


def test_vad_merges_and_clips():
    x = levels((10, -20), (40, -60), (20, -40), (5, -60))
    assert close(vad_spans(x, -40), [(0.0, 0.75)]), \
        "HINT: a level equal to the onset is on; the extended spans touch at 0.30 s; stay inside the audio."
    x = levels((10, -20), (41, -60), (20, -20), (80, -60))
    assert close(vad_spans(x, -40), [(0.0, 0.3), (0.31, 0.91)]), "HINT: these two spans do not touch."
    assert vad_spans(levels((100, -60)), -40) == [] and close(vad_spans(levels((30, 0)), -40), [(0.0, 0.3)])


def test_vad_loses_quiet_speech_first():
    clips = make_speech(10, seed=5)
    lost = {k: sum(not vad_spans(level_db(c.audio), -24) for c in clips if c.kind == k) for k in ("short", "quiet")}
    assert lost["short"] == 0 and lost["quiet"] >= 5


E = [Emission("bye", 1.0, 1.4, 0.6), Emission("no", 1.6, 2.0, 0.6), Emission("yes", 3.0, 3.4, 0.6), Emission("okay", 3.95, 4.0, 0.99)]


def test_drop_isolated_needs_both_conditions():
    got = [e.text for e in drop_isolated(E, 6.0, 0.5, 0.75)]
    assert got == ["bye", "no", "okay"], \
        "HINT: suspicious AND isolated on both sides. 'bye' has a close neighbour; 'okay' is confident."
    assert drop_isolated([E[0]], 1.8, 0.5, 0.75) == [E[0]], "HINT: the clip end is 0.4 s away."
    assert drop_isolated([E[0]], 2.0, 0.5, 0.75) == [] == drop_isolated([], 2.0, 0.5, 0.75)


def test_drop_isolated_uses_the_original_gaps():
    chain = [Emission("a", 1.0, 1.2, 0.1), Emission("b", 1.8, 2.0, 0.1), Emission("c", 2.3, 2.5, 0.1)]
    assert [e.text for e in drop_isolated(chain, 4.0, 0.5, 0.75)] == ["b", "c"], \
        "HINT: dropping one emission must not make its neighbour look isolated."
    edge = [Emission("a", 0.5, 1.0, 0.1)]
    assert drop_isolated(edge, 1.5, 0.5, 0.75) == [], "HINT: a gap equal to the limit counts."


def test_bag_holds_whole_outputs():
    bag = build_bag(["bye", "thank you", "", "", "thank you", "yes", "bye", "thank you", "ok", "ok"])
    assert bag == ["thank you", "bye", "ok"], "HINT: most frequent first, then alphabetical; empty is not a phrase."
    assert build_bag(["a", "a", "b"], 3) == []
    assert bag_filter("thank you", bag) == "" and bag_filter("thank you okay", bag) == "thank you okay", \
        "HINT: only an exact match of the whole output is removed."
