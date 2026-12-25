"""Denominators, the i.i.d. model, memory, and the policy."""
import numpy as np
import pytest

from ledger import (Cycle, acceptance_per_proposed, choose_gamma, expected_committed, iid_speedup,
                    max_concurrency, mean_cycle_ratio, ms_per_token, speedup_interval)

HRATIO = "HINT: does your aggregate equal total time divided by total committed tokens?"


def cycles(pairs, proposed=4, prompt=0):
    return [Cycle(prompt, proposed, a - 1, a, t * 0.2, t * 0.7, t * 0.1) for t, a in pairs]


def test_worked_example_b():
    c = cycles([(60, 4), (40, 1)])
    assert ms_per_token(c) == pytest.approx(20) and mean_cycle_ratio(c) == pytest.approx(27.5), HRATIO
    assert acceptance_per_proposed(c) == pytest.approx(3 / 8), "HINT: the bonus token is not an accepted draft."
    slow = cycles([(80, 4), (55, 1)])
    assert ms_per_token(slow) == pytest.approx(27), HRATIO
    c = cycles([(90, 5), (30, 1), (45, 2)])
    assert ms_per_token(c) == pytest.approx(20.625) and mean_cycle_ratio(c) == pytest.approx(23.5), HRATIO


def test_iid_model():
    assert expected_committed(0.6, 2) == pytest.approx(1.96), "HINT: sum the geometric series up to the cap."
    assert expected_committed(1.0, 4) == 5 and expected_committed(0.0, 4) == 1, "HINT: check both ends."
    assert iid_speedup(0.6, 2, 0.1) == pytest.approx(1.96 / 1.2), "HINT: gamma draft steps plus one target step."
    assert iid_speedup(0.6, 2, 0.5) == pytest.approx(0.98), "HINT: gamma draft steps plus one target step."


def test_memory_limits_concurrency():
    assert max_concurrency(24, 14, 0.5) == 20
    assert max_concurrency(24, 14 + 1.5, 0.5 + 0.1) == 14, "HINT: a request that half fits does not run."
    assert max_concurrency(10, 14, 0.5) == 0, "HINT: never a negative number of requests."


def prompts(rates, per_prompt=20, gamma=4):
    """Each prompt repeats one (ms, tokens) cycle, so cycles inside a prompt are not independent."""
    return [c for i, (t, a) in enumerate(rates) for c in cycles([(t, a)] * per_prompt, gamma, i)]


def test_interval_resamples_prompts_not_cycles():
    rng = np.random.default_rng(3)
    data = prompts([(50, int(a)) for a in rng.choice([1, 5], 16)])
    point, low, high = speedup_interval(data, 20.0)
    assert point == pytest.approx(20.0 / ms_per_token(data)), HRATIO
    assert low < point < high
    assert high - low > 0.45, \
        f"width {high - low:.2f} for 16 prompts. HINT: 20 copies of one prompt's behaviour are not 20 samples."


def test_interval_uses_every_cycle_of_a_prompt():
    data = [c for i in range(8) for c in cycles([(10, 1), (100, 1)], 4, i)]
    point, low, high = speedup_interval(data, 55.0)
    assert (low, high) == (pytest.approx(point), pytest.approx(point)),         "HINT: identical prompts leave no between-prompt spread. Did you keep all cycles of each prompt?"


def test_policy_defaults_to_off_and_wants_evidence():
    fast, slow = prompts([(50, 4)] * 12), prompts([(50, 2)] * 12)
    best = prompts([(50, 5)] * 12)
    lucky = prompts([(50, 1)] * 6 + [(50, 9)] * 4)
    assert choose_gamma({2: slow, 4: slow}, 20.0) == 0, "HINT: 25 ms/token does not beat 20."
    assert choose_gamma({2: fast, 4: best, 8: slow}, 20.0) == 4, "HINT: among qualified lengths take the best."
    assert 20.0 / ms_per_token(lucky) > 1.6 and choose_gamma({4: lucky}, 20.0) == 0, \
        "HINT: a high point estimate with a wide interval has not earned its place."
    assert choose_gamma({2: fast, 4: lucky}, 20.0) == 2, "HINT: apply the gate first, then rank."
