"""Lab B: candidate-table accounting and the dependence audit (Lesson 6.2)."""
import json
import pathlib

import numpy as np
import pytest

from dependence import answer_entropy, correctness_correlation, duplicate_rate, evaluate, wrong_agreement
from passk import population_pass_at_k, same_item_correlation
from solver import make_items, probabilities, sample
from voting import normalize
from workpath import makespan, total_work

DATA = json.loads((pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "worked_example_b.json").read_text())
HG = "HINT: did a correct answer exist in the set that the selector saw? If so, why was it not selected?"
HC = "HINT: compare two DIFFERENT candidates of one item. What does pairing a candidate with itself add?"


def test_worked_example_b_exactly():
    r3, r5 = evaluate(DATA["example_b"], 3), evaluate(DATA["example_b"], 5)
    assert r5["single"] == pytest.approx(.40), "HINT: correct candidates over all 20 candidates."
    assert r3["pass_at_k"] == pytest.approx(.70), "HINT: per item first, then the mean. Use all n candidates."
    assert r3["pooled_iid"] == pytest.approx(.784), "HINT: Model 1 at the pooled single-sample accuracy."
    assert r5["oracle"] == pytest.approx(.75) and r5["selected"] == pytest.approx(.50), HG
    assert r5["majority"] == pytest.approx(.25) and r5["gap"] == pytest.approx(.25), HG


def test_guided_practice_table():
    r = evaluate(DATA["practice"], 4)
    assert r["single"] == pytest.approx(1 / 3) and r["selected"] == pytest.approx(1 / 3), HG
    assert r["oracle"] == pytest.approx(2 / 3) and r["gap"] == pytest.approx(1 / 3), HG
    assert evaluate(DATA["practice"], 2)["pass_at_k"] == pytest.approx(.5), "HINT: item B has c=1 of n=4."


def test_gap_uses_one_candidate_set():
    table = [{"item": 0, "gold": "1", "answers": ["2", "2", "2", "1", "1"]}]
    r = evaluate(table, 3)
    assert r["oracle"] == 0 and r["gap"] == 0, \
        f"The first 3 candidates hold no correct answer, so nothing was lost in selection. {HG}"
    assert r["pass_at_k"] == pytest.approx(.9), "HINT: pass@k averages over every size-k subset of the n candidates."
    with pytest.raises(ValueError):
        evaluate(table, 6)


def test_invalid_candidates_are_wrong_candidates():
    r = evaluate([{"item": 0, "gold": "1", "answers": ["1", None, None, "2"]}], 2)
    assert r["single"] == pytest.approx(.25) and r["invalid"] == pytest.approx(.5), \
        "HINT: dropping failed parses raises accuracy without improving the solver."


def test_entropy_and_duplicates():
    H = "HINT: measure the spread of the valid answers, in bits."
    assert answer_entropy(["a", "a", "b", "b"]) == pytest.approx(1), H
    assert answer_entropy(["a", "a", None]) == 0 and answer_entropy([None]) == 0, H
    assert duplicate_rate(["a", "a", "a", "b"]) == pytest.approx(.5), "HINT: 2 distinct answers among 4."
    assert duplicate_rate(["a", "b", None]) == 0 and duplicate_rate([None]) == 0, "HINT: ignore invalid parses."


def test_correlation_extremes():
    rows = lambda pats: [{"item": i, "gold": "1", "answers": list(p)} for i, p in enumerate(pats)]  # noqa: E731
    assert correctness_correlation(rows(["11", "00"])) == pytest.approx(1), HC
    assert correctness_correlation(rows(["10", "01"])) == pytest.approx(-1), HC
    assert correctness_correlation(rows(["11", "10", "01", "00"])) == pytest.approx(0), HC
    assert correctness_correlation(rows(["11", "11"])) == 0, "HINT: no variance, report 0."


def test_correlation_recovers_the_population_value():
    p = np.repeat([.8, 0.], 1500)
    draws = np.random.default_rng(5).random((len(p), 4)) < p[:, None]
    table = [{"item": i, "gold": "1", "answers": ["1" if x else "0" for x in d]} for i, d in enumerate(draws)]
    assert correctness_correlation(table) == pytest.approx(same_item_correlation([.8, 0]), abs=.04), HC


def test_wrong_agreement():
    H = "HINT: among pairs that are both wrong, how many repeat the same wrong answer?"
    t = [{"item": 0, "gold": "1", "answers": ["1", "2", "2", "3", None]}]
    assert wrong_agreement(t) == pytest.approx(1 / 3), H
    t.append({"item": 1, "gold": "1", "answers": ["4", "4", "4", "1", "1"]})
    assert wrong_agreement(t) == pytest.approx(4 / 6), f"{H} Pool pairs over items."
    assert wrong_agreement([{"item": 0, "gold": "1", "answers": ["1", "1"]}]) is None, H


def _table(items, n, **kw):
    return [{"item": i.item_id, "gold": i.gold, "answers": [normalize(c.text) for c in sample(i, n, **kw)]}
            for i in items]


def test_independent_draws_match_model_2_on_the_solver():
    items = make_items(150, seed=1)
    r = evaluate(_table(items, 8, invalid_rate=0.0), 4)
    want = population_pass_at_k([probabilities(i, 1.0)[0] for i in items], 4)
    assert r["pass_at_k"] == pytest.approx(want, abs=.03), "HINT: is one numeric answer being split into several?"
    assert r["pass_at_k"] < r["pooled_iid"] - .1, "HINT: items differ in difficulty, so the pooled value is too high."


@pytest.mark.parametrize("protocol", ["greedy", "shared_seed"])
def test_identical_candidates_buy_no_opportunity(protocol):
    t = _table(make_items(40), 6, protocol=protocol)
    assert evaluate(t, 6)["pass_at_k"] == pytest.approx(evaluate(t, 1)["pass_at_k"]), \
        "HINT: identical candidates are one attempt."
    assert correctness_correlation(t) == pytest.approx(1), HC


def test_work_and_critical_path():
    H = "HINT: work is a sum over branches; the path depends on how many run at once."
    d = [2.0, 2.4, 3.1, 2.7]
    assert total_work(d) == pytest.approx(10.2), H
    assert makespan(d, 4) == pytest.approx(3.1) and makespan(d, 9) == pytest.approx(3.1), H
    assert makespan(d, 2) == pytest.approx(5.1), f"{H} The next branch starts on the first free worker."
    assert makespan(d, 1) == pytest.approx(10.2) and makespan([], 2) == 0, H
    assert makespan([5, 1, 1, 1], 2) == pytest.approx(5), f"{H} Branches are not dealt out in turn."
    with pytest.raises(ValueError):
        makespan(d, 0)
