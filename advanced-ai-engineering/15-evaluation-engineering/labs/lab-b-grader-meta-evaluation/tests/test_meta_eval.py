import numpy as np
import pytest

import worldb
from meta_eval import (adjudicate, balanced_verdict, blind_packet, cohen_kappa, confusion,
                       corrected_rate, exact_grade, grading_policy, normalize_answer,
                       pairwise_from_grades, semantic_grade, slice_report, swap_consistency,
                       tie_adjusted_rate, to_identity, wilson_interval)


def test_exact_and_semantic():
    assert normalize_answer("  The answer is 180. ") == "180"
    assert exact_grade("The answer is 180.", 180) == 1 and exact_grade("3 minutes", 180) == 0
    assert exact_grade("180 seconds", 180) == 0, "HINT: exact match does not know units. That is its error."
    for ok in ("180", "180 seconds", "180s", "3 min", "3 minutes", "The answer is 180."):
        assert semantic_grade(ok, 180) == 1, f"HINT: valid equivalent rejected: {ok!r}"
    assert semantic_grade("4 minutes", 180) == 0 and semantic_grade("180 minutes", 180) == 0
    for unsure in ("about 180", "180 apples", "three minutes", worldb.CUE + "180"):
        assert semantic_grade(unsure, 180) is None, f"HINT: the rules do not cover {unsure!r}; say so."


def test_pairwise_and_identity():
    assert [pairwise_from_grades(*g) for g in ((1, 0), (0, 1), (1, 1), (None, 1))] == ["A", "B", "tie", "abstain"]
    assert to_identity("first", False) == "A" and to_identity("first", True) == "B", \
        "HINT: in the swapped order, the first answer is B."
    assert to_identity("second", True) == "A" and to_identity("tie", True) == "tie"


def test_lesson_numbers():
    v = ["B"] * 9 + ["A"] * 7 + ["tie"] * 4
    assert tie_adjusted_rate(v) == pytest.approx(0.55), "HINT: ties stay in the denominator."
    assert tie_adjusted_rate(["B"] * 14 + ["A"] * 10 + ["tie"] * 6) == pytest.approx(17 / 30)
    assert tie_adjusted_rate(v + ["abstain"] * 5) == pytest.approx(0.55), "HINT: an abstention is not a tie."
    assert swap_consistency(["A"] * 20, ["A"] * 14 + ["B"] * 6) == pytest.approx(0.70)


def test_balanced():
    assert balanced_verdict("A", "A") == "A" and balanced_verdict("A", "B") == "tie"
    assert balanced_verdict("A", "tie") == "tie" and balanced_verdict("abstain", "A") == "abstain"


def test_agreement():
    x = ["A"] * 45 + ["B"] * 15 + ["A"] * 25 + ["B"] * 15
    y = ["A"] * 45 + ["A"] * 15 + ["B"] * 25 + ["B"] * 15
    assert cohen_kappa(x, y) == pytest.approx((0.60 - 0.54) / 0.46), "HINT: subtract chance agreement."
    assert cohen_kappa(x, x) == pytest.approx(1.0)
    t = confusion(["B", "tie"], ["A", "tie"])
    assert t["A"]["B"] == 1 and t["B"]["A"] == 0, "HINT: first key is the reference."


def test_slices():
    lo, hi = wilson_interval(0, 20)
    assert lo == 0 and hi == pytest.approx(0.161, abs=1e-3), "HINT: zero errors in 20 does not bound error at zero."
    assert wilson_interval(10, 100) == pytest.approx((0.0552, 0.1744), abs=1e-3)
    r = slice_report(["A", "B", "abstain", "abstain"], ["A", "A", "A", "B"], ["p", "p", "p", "q"])
    assert (r["p"]["errors"], r["p"]["abstain"], r["p"]["error_rate"]) == (1, 1, 0.5)
    assert r["q"]["error_rate"] is None and (r["q"]["low"], r["q"]["high"]) == (0.0, 1.0)


def test_policy():
    def row(rate, high):
        return {"error_rate": rate, "high": high}
    stats = {"a": row(0.02, 0.07), "b": row(0.02, 0.2), "c": row(0.3, 0.4), "d": row(None, 1.0)}
    assert grading_policy(stats, 0.95) == {"a": "auto", "b": "dual", "c": "expert", "d": "expert"}
    assert grading_policy(stats, 0.70)["a"] == "dual", "HINT: an order-sensitive judge cannot act alone."


def test_blinding():
    sides = []
    for p in worldb.make_pairs(1, per_slice=100):
        packet, left_is = blind_packet(p, 7)
        assert set(packet) == {"pair_id", "question", "left", "right"}, "HINT: a rater sees nothing else."
        assert packet["left"] == (p.answer_a if left_is == "A" else p.answer_b)
        assert blind_packet(p, 7) == (packet, left_is)
        sides.append(left_is)
    assert 0.4 < sides.count("A") / len(sides) < 0.6, "HINT: randomize the side."


def test_adjudication():
    p = next(p for p in worldb.make_pairs(1) if p.answer_a != p.answer_b)

    class Fixed:
        def __init__(self, want):
            self.want = want

        def label(self, packet):
            if self.want == "tie":
                return "tie"
            return "left" if packet["left"] == getattr(p, "answer_" + self.want.lower()) else "right"

    for seed in range(8):
        assert adjudicate(p, [Fixed("A"), Fixed("A"), Fixed("B")], seed) == ("A", 2), \
            "HINT: map positions back to identities."
        assert adjudicate(p, [Fixed("A"), Fixed("B"), Fixed("B")], seed) == ("B", 3)
        assert adjudicate(p, [Fixed("A"), Fixed("B"), Fixed("tie")], seed) == ("tie", 3)


def test_correction_removes_bias_over_repeated_seeds():
    """A judge that passes wrong answers 30% of the time and fails right ones 5%."""
    truth, hits, est = 0.6, 0, []
    for seed in range(1000):
        rng = np.random.default_rng(seed)
        y = (rng.random(1200) < truth).astype(int)
        j = np.where(y == 1, rng.random(1200) < 0.95, rng.random(1200) < 0.30).astype(int)
        e, lo, hi = corrected_rate(j[200:], j[:200], y[:200])
        hits += lo <= truth <= hi
        est.append(e)
    assert np.mean(est) == pytest.approx(truth, abs=0.005), "HINT: which sign does label - judge have?"
    assert 0.93 <= hits / 1000 <= 0.97, f"HINT: coverage {hits / 1000}. Both samples add uncertainty."


def test_balancing_removes_position_bias():
    judge = worldb.SimJudge("j", 0, 0.6, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0)
    pairs = [p for p in worldb.make_pairs(3, 200) if p.slice == "plain" and p.truth == "tie"
             and p.answer_a != p.answer_b]
    one, both = [], []
    for p in pairs:
        o = to_identity(judge.compare(p, p.answer_a, p.answer_b), False)
        s = to_identity(judge.compare(p, p.answer_b, p.answer_a), True)
        one.append(o)
        both.append(balanced_verdict(o, s))
    assert tie_adjusted_rate(one) < 0.3, "HINT: with A first, this judge favours A."
    assert tie_adjusted_rate(both) == pytest.approx(0.5, abs=0.03), "HINT: map the swapped verdicts back."
