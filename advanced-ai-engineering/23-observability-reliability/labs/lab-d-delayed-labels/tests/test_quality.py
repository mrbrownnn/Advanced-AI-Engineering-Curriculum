import pytest

import quality
from stream import audit, calibration_set, complaint_delays, responses


def test_readme_correction():
    assert quality.correct(0.88, 0.80, 0.92) == pytest.approx(0.944, abs=5e-4), "HINT: Lesson 23.5 inputs."
    assert quality.correct(0.82, 0.80, 0.92) == pytest.approx(0.861, abs=5e-4)
    assert quality.correct(0.84, 117 / 150, 230 / 250) == pytest.approx(0.8857, abs=5e-5), "HINT: §09 reference check."
    assert quality.correct(0.05, 0.80, 0.92) == 0.0 and quality.correct(0.99, 0.80, 0.92) == 1.0
    with pytest.raises(ValueError):
        quality.correct(0.5, 0.4, 0.6)


def test_calibrate_conditions_on_truth():
    rows = [{"truth_good": True, "judge_pass": p} for p in [1] * 9 + [0]]
    rows += [{"truth_good": False, "judge_pass": p} for p in [1] + [0] * 3]
    assert quality.calibrate(rows) == {"q1": 0.9, "q0": 0.75, "n1": 10, "n0": 4}, \
        "HINT: q0 is about rejecting truly bad items."
    with pytest.raises(ValueError):
        quality.calibrate(rows[:10])


def test_interval_reflects_calibration_size():
    big = {"q1": 0.92, "q0": 0.80, "n1": 4000, "n0": 2000}
    small = {**big, "n1": 100, "n0": 50}
    a, b = quality.correction_interval(0.85, 100_000, big), quality.correction_interval(0.85, 100_000, small)
    point = quality.correct(0.85, 0.80, 0.92)
    assert a[0] < point < a[1]
    assert b[1] - b[0] > 3 * (a[1] - a[0]), "HINT: a large production sample does not fix a small calibration set."
    wide = quality.correction_interval(0.85, 100, big)
    assert wide[1] - wide[0] > 3 * (a[1] - a[0]), "HINT: the raw rate is uncertain too."


def test_delayed_labels():
    assert quality.delay_adjusted_rate(150, 10_000, 0.5) == pytest.approx(0.03), "HINT: Lesson 23.5."
    assert quality.arrival_fraction([0.5, 1.0, 6.0, 40.0], 1.0) == 0.5, "HINT: 'by age d' includes day d."
    with pytest.raises(ValueError):
        quality.delay_adjusted_rate(1, 10, 0)


def test_delay_adjustment_on_a_young_cohort():
    old, new = responses(0, 20_000, seed=1), responses(1, 20_000, seed=2)
    mature = [d for _, d in complaint_delays(old, seed=1)]
    later = complaint_delays(new, seed=2)
    seen = sum(d <= 1 for _, d in later)
    truth = len(later) / len(new)
    got = quality.delay_adjusted_rate(seen, len(new), quality.arrival_fraction(mature, 1))
    assert seen / len(new) < 0.6 * truth
    assert got == pytest.approx(truth, rel=0.08), "HINT: missing recent complaints are not negatives."


def test_ppv_at_low_prior():
    assert quality.ppv(0.02, 0.9, 0.1) == pytest.approx(0.155, abs=5e-4), "HINT: Lesson 23.5."
    assert quality.ppv(0.02, 0.0, 0.0) == 0.0


def test_mature_join_respects_time_and_ids():
    ids = ["a", "b", "c", "d"]
    labels = [("a", True, 1.0), ("b", False, 2.0), ("c", True, 9.0), ("zz", True, 1.0), ("a", False, 3.0),
              ("b", True, 8.0)]
    assert quality.mature_quality(ids, labels, 5.0) == {"labelled": 2, "bad": 0, "unlabelled": 2}, \
        "HINT: future labels are unknown, a later adjudication replaces an earlier one, strangers do not count."
    assert quality.mature_quality(ids, list(reversed(labels)), 10.0) == {"labelled": 3, "bad": 2, "unlabelled": 1}


def test_slices_expose_what_the_average_hides():
    rows = responses(5, 8000, seed=3)
    rep = quality.slice_report(rows, "length")
    assert sum(v["n"] for v in rep.values()) == len(rows)
    assert rep["long"]["raw"] - rep["long"]["truth"] > rep["short"]["raw"] - rep["short"]["truth"], \
        "HINT: compare judge and truth inside each slice."
    assert len(audit(rows, 300)) == len(calibration_set(300)) == 300


@pytest.mark.parametrize("order", [1, -1])
def test_latest_label_wins_in_any_arrival_order(order):
    labels = [("a", True, 1.0), ("a", False, 3.0)][::order]
    assert quality.mature_quality(["a"], labels, 5.0)["bad"] == 0, "HINT: latest by label time, not by list position."
