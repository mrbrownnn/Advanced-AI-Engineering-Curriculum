import numpy as np
import pytest

from sampling import (TailPolicy, estimate, ingress_gap, naive_rate, tail_sample, visibility,
                      weighted_rate, zero_window_fraction)
from traffic import Window, make_window


def test_readme_head_sampling_numbers():
    assert visibility(0.01, 40) == pytest.approx(0.331, abs=5e-4), "HINT: 1 minus the chance of missing all."
    frac = zero_window_fraction(0.01, 40, 20_000, seed=1)
    se = (0.669 * 0.331 / 20_000) ** 0.5
    assert abs(frac - 0.669) < 4 * se, "HINT: Lesson 23.2: most windows see none of the 40."


def test_readme_tail_bias_and_correction():
    y = np.r_[np.ones(40), np.zeros(10_000)]
    p = np.r_[np.ones(40), np.full(10_000, 0.01)]
    assert naive_rate(y) == pytest.approx(0.00398, abs=5e-5), "HINT: failures are over-represented among exports."
    assert weighted_rate(y, p) == pytest.approx(40 / 1_000_040), "HINT: weight by 1 / inclusion probability."
    with pytest.raises(ValueError):
        weighted_rate([1], [0.0])


def tiny(arrival, duration, failed, crashed=None):
    n = len(arrival)
    return Window(np.array(arrival, float), np.array(duration, float), np.array(failed, bool),
                  np.zeros(n, bool) if crashed is None else np.array(crashed, bool))


KEEP = TailPolicy(p_success=1.0, decision_wait=5.0)


def test_eviction_drops_the_oldest_and_counts_it():
    w = tiny([0, 1, 2], [1, 1, 1], [True, False, False])
    r = tail_sample(w, TailPolicy(p_success=1.0, decision_wait=5.0, buffer_size=2))
    assert (r.evicted, r.decided, int(r.failed_seen.sum())) == (1, 2, 0), \
        "HINT: the oldest waiting trace leaves first, and it leaves no trace of its outcome."


def test_due_traces_are_decided_before_making_room():
    w = tiny([0, 10, 20], [1, 1, 1], [False] * 3)
    r = tail_sample(w, TailPolicy(p_success=1.0, decision_wait=5.0, buffer_size=1))
    assert (r.evicted, r.decided) == (0, 3), "HINT: a decided trace no longer occupies the buffer."


def test_late_error_is_invisible_and_counted():
    r = tail_sample(tiny([0, 0], [7, 2], [True, True]), KEEP)
    assert sorted(r.failed_seen.tolist()) == [False, True], "HINT: the decision only sees what has ended."
    assert r.late_errors == 1


def test_crashed_requests_are_only_in_the_ledger():
    r = tail_sample(tiny([0, 1], [1, 1], [True, False], [True, False]), KEEP)
    assert r.decided == 1 and ingress_gap(2, r) == 1, "HINT: ingress minus decisions."


def test_recorded_probability_is_the_applied_one():
    w = make_window(20_000, fail_prob=0.05, seed=4)
    r = tail_sample(w, TailPolicy(p_success=0.1, p_error=0.5), seed=4)
    assert set(np.unique(r.inclusion_p)) == {0.1, 0.5}
    assert np.all(r.inclusion_p[r.failed_seen] == 0.5) and np.all(r.inclusion_p[~r.failed_seen] == 0.1), \
        "HINT: record the probability that this decision actually used."


def test_clean_window_is_identified_and_unbiased():
    adj, naive, truth = [], [], []
    for seed in range(20):
        w = make_window(5000, fail_prob=0.01, seed=seed)
        e = estimate(tail_sample(w, TailPolicy(p_success=0.05), seed=seed), len(w.failed))
        assert e.identified and e.lower == pytest.approx(e.upper) == pytest.approx(e.adjusted)
        adj.append(e.adjusted)
        naive.append(e.naive)
        truth.append(w.failed.mean())
    assert np.mean(adj) == pytest.approx(np.mean(truth), rel=0.1), "HINT: with known p the bias disappears."
    assert np.mean(naive) > 5 * np.mean(truth)


@pytest.mark.parametrize("policy, crash", [(TailPolicy(buffer_size=300), 0.0), (TailPolicy(), 0.01),
                                           (TailPolicy(decision_wait=3.0), 0.0)])
def test_missing_data_removes_identification(policy, crash):
    w = make_window(5000, fail_prob=0.01, crash_rate=crash, seed=2)
    r = tail_sample(w, policy, seed=2)
    e = estimate(r, len(w.failed))
    gap = ingress_gap(len(w.failed), r)
    assert gap + r.late_errors > 0
    assert not e.identified, "HINT: an unknown reason for missing means no point estimate."
    assert e.upper - e.lower == pytest.approx((gap + r.late_errors) / len(w.failed)), \
        "HINT: the width of the bounds is exactly what you cannot see."
    assert e.lower <= e.adjusted


def test_late_error_is_sampled_as_a_success():
    w = make_window(20_000, fail_prob=0.05, seed=6)
    r = tail_sample(w, TailPolicy(p_success=0.5, decision_wait=3.0), seed=6)
    assert r.late_errors > 0
    assert np.all(r.inclusion_p[~r.failed_seen] == 0.5), \
        "HINT: at decision time nobody knows that an unfinished request will fail."
