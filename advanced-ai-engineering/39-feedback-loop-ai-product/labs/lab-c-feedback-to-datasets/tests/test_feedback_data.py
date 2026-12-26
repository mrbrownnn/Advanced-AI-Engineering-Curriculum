import numpy as np
import pytest

import feedback_data as fd
from sim import Vote, adjudicate, draw


def vote(i, user, day, age=100.0, value="up"):
    return Vote(f"v{i}", f"t{i}", user, f"s{i}", day, age, value)


@pytest.mark.parametrize("d,m,lo,hi", [(132, 300, .385, .497), (96, 300, .270, .375),
                                       (51, 150, .269, .419), (90, 200, .383, .519)])
def test_wilson_lesson_values(d, m, lo, hi):
    assert fd.wilson(d, m) == pytest.approx((lo, hi), abs=6e-4), "HINT: Lesson 39.3 worked example."


def test_wilson_edges():
    assert fd.wilson(0, 10)[0] == pytest.approx(0) and fd.wilson(0, 10)[1] > 0.2
    with pytest.raises(ValueError):
        fd.wilson(3, 2)


def test_kto_worked_numbers():
    assert fd.lambda_d_range(12_000, 48_000) == pytest.approx((4, 6)), "HINT: Lesson 39.4."
    assert fd.lambda_d_range(1, 10) == pytest.approx((10, 15))
    assert fd.lambda_d_range(21_000, 33_000) == pytest.approx((1.571, 2.357), abs=5e-4)
    assert fd.kto_loss(2.0, True, 5, 0.1, 0.5) == pytest.approx(2.313, abs=2e-3), "HINT: Lesson 39.4."
    assert fd.kto_loss(-1.0, False, 1, 0.1, 0.5) == pytest.approx(0.463, abs=1e-3)
    assert fd.kto_loss(-1.0, True, 5, 0.1, 0.5) == pytest.approx(2.687, abs=1e-3)
    with pytest.raises(ValueError):
        fd.lambda_d_range(0, 5)


def test_eval_set_has_provenance_and_adjudicated_labels():
    exps, _, _ = draw(4000, seed=1)
    calls = []

    def rater(e, rng):
        calls.append(e.trace_id)
        return e.defect, "r1"

    items = fd.build_eval_set(exps, 300, rater, "g2", 28, np.random.default_rng(0))
    by = {e.trace_id: e for e in exps}
    assert len(calls) == len(set(calls)) == len({i.trace_id for i in items}), "HINT: one adjudication per trace."
    for name in fd.SELECTORS:
        mine = [i for i in items if i.selector == name]
        assert len(mine) == 300 == len({i.trace_id for i in mine}), "HINT: budget per selector, no repeats."
    assert all(by[i.trace_id].thumbs_down for i in items if i.selector == "thumbs_down")
    assert all(by[i.trace_id].regenerated for i in items if i.selector == "regenerate")
    assert all(i.label == by[i.trace_id].defect for i in items), "HINT: a signal selects; a rater labels."
    assert all((i.source_id, i.guide_version, i.rater_id, i.added_day)
               == (by[i.trace_id].source_id, "g2", "r1", 28) for i in items), "HINT: keep provenance."


def test_prevalence_is_reweighted_to_exposures():
    errs, raw = [], []
    for seed in range(12):
        exps, _, _ = draw(6000, seed=seed)
        rng = np.random.default_rng(seed)
        items = fd.build_eval_set(exps, 400, lambda e, r: adjudicate(e, r, 0.0), "g", 28, rng)
        truth = np.mean([e.defect for e in exps])
        errs.append(fd.prevalence(items, exps) - truth)
        raw.append(np.mean([i.label for i in items]) - truth)
    assert abs(np.mean(errs)) < 0.012, "HINT: the eval set is not a sample of your traffic as it stands."
    assert np.mean(raw) > 0.02
    with pytest.raises(ValueError):
        fd.prevalence([], exps)


def test_filter_rules_in_order():
    votes = ([vote(i, "young", 1, age=0.5) for i in range(3)]
             + [vote(10 + i, "burst", 2) for i in range(6)] + [vote(20, "burst", 3)]
             + [vote(30 + i, "heavy", d) for i, d in enumerate([9, 1, 2, 3, 4])])
    kept, man = fd.filter_votes(votes, max_per_user=3, min_age_days=1, max_per_day=5)
    assert man == {"young_account": 3, "rate": 6, "user_cap": 2}, "HINT: re-read the three rules."
    assert sorted(v.day for v in kept if v.user_id == "heavy") == [1, 2, 3], "HINT: earliest by day."
    assert [v.day for v in kept if v.user_id == "burst"] == [3]


def test_edit_cost():
    a = "the fee is 10 dollars".split()
    assert fd.edit_cost(a, a) == 0 and fd.edit_cost([], []) == 0
    assert fd.edit_cost(a, "the fee is 12 dollars".split()) == pytest.approx(0.2)
    assert fd.edit_cost(a, a[1:]) == pytest.approx(0.2), "HINT: a deletion is one edit, not five."
    assert fd.edit_cost(a, a + ["x"] * 5) == pytest.approx(0.5)
