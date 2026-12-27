"""The linker relabels and does nothing else."""
import numpy as np
from hypothesis import given, settings, strategies as st

from linker import activity_unchanged, link, relabel
from slotkit import Run, components, conversation, stream

HCL = "HINT: one person cannot be in two slots at once. What happens to the frame count if two active runs share a name?"


def vec(degrees):
    a = np.radians(degrees)
    return np.array([np.cos(a), np.sin(a)])


def run(slot, start, end, degrees):
    return Run(slot, start, end, vec(degrees))


def test_slot_reuse_is_split_and_returning_speaker_is_joined():
    runs = [run(0, 0, 20, 0), run(1, 25, 40, 90), run(0, 45, 60, 180), run(1, 65, 80, 5)]
    assert link(runs, 0.8) == [0, 1, 2, 0], "HINT: the slot number is not evidence of identity. The vector is."


def test_cannot_link():
    runs = [run(0, 0, 20, 0), run(1, 10, 30, 2), run(2, 20, 40, 1)]
    assert link(runs, 0.8) == [0, 1, 0], f"Run 2 starts when run 0 has ended. {HCL}"
    assert link(runs, 0.8, cannot_link=False) == [0, 0, 0]
    late = [run(0, 0, 50, 0), run(1, 5, 10, 90), run(1, 12, 20, 88), run(2, 30, 40, 0)]
    assert link(late, 0.8) == [0, 1, 1, 2], f"Run 0 is still active at frame 30, though it is not the latest run. {HCL}"
    hidden = [run(0, 0, 50, 0), run(1, 60, 100, 0), run(2, 60, 70, 60), run(2, 75, 80, 30)]
    assert link(hidden, 0.8)[3] == 1, "HINT: label 0 is forbidden for the last run, label 1 is allowed."


def test_centroid_weighs_by_length():
    runs = [run(0, 0, 90, 0), run(0, 100, 110, 30), run(0, 120, 130, 34)]
    assert link(runs, np.cos(np.radians(32))) == [0, 0, 0], "HINT: 90 frames at 0 degrees and 10 at 30 give a centroid near 3 degrees."
    assert link(runs, np.cos(np.radians(30.5))) == [0, 0, 1], "HINT: a plain mean of the two vectors would sit at 15 degrees."
    assert link(runs, np.cos(np.radians(27))) == [0, 1, 1]


def test_short_runs_do_not_open_labels():
    runs = [run(0, 0, 50, 0), run(1, 60, 65, 120), run(1, 70, 120, 120)]
    assert link(runs, 0.8) == [0, 1, 1] and link(runs, 0.8, min_new=10) == [0, 0, 1], "HINT: only the exception for min_new changes."
    assert link([run(0, 0, 50, 0), run(1, 10, 15, 120)], 0.8, min_new=10) == [0, 1], f"Nothing is allowed here, so open a label. {HCL}"
    assert link([run(0, 0, 3, 0)], 0.8, min_new=10) == [0] and link([], 0.5) == []


@settings(max_examples=30, deadline=None)
@given(st.integers(0, 500), st.integers(2, 9), st.floats(-1, 1), st.sampled_from([0, 15]), st.booleans())
def test_invariants(seed, speakers, threshold, min_new, short):
    turns, total = conversation(seed, speakers, 60.0, short)
    ref, active, runs = stream(turns, total, seed)
    labels = link(runs, threshold, min_new)
    after = relabel(runs, labels, total)
    assert activity_unchanged(active, after), HCL
    a, b = components(ref, active), components(ref, after)
    assert (a["miss"], a["fa"]) == (b["miss"], b["fa"]), HCL
    assert link(runs[: len(runs) // 2], threshold, min_new) == labels[: len(runs) // 2], "HINT: no label may depend on a later run."
    first = list(dict.fromkeys(labels))
    assert first == list(range(len(first))), "HINT: number new labels in order."


def test_activity_check_can_fail():
    a = np.array([[1, 1, 0], [0, 1, 0]], bool)
    assert activity_unchanged(a, np.array([[1, 0, 0, 1], [1, 0, 0, 0]], bool)), "HINT: names and columns do not matter."
    assert not activity_unchanged(a, np.array([[1, 0], [1, 1]], bool)), "HINT: equal totals are not enough. Compare frame by frame."
