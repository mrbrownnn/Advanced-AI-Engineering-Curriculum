"""Timing code, checked with a fake clock and a fake model of known cost."""
import pytest

from timing import (StepCost, fit_step_cost, measure_step_ms, predict_ar_ms, real_time_factor, signed_error,
                    time_generation_ms)


class FakeModel:
    """Every call advances a fake clock. A cold cache makes the first step at a context slow."""

    def __init__(self, base=2.0, slope=0.01, spike_every=0):
        self.now, self.n, self.base, self.slope = 0.0, 0, base, slope
        self.seen, self.calls, self.spike_every = set(), 0, spike_every

    def clock(self):
        return self.now

    def prefill(self, n):
        self.n = n
        self.now += 0.5

    def step(self):
        ms = self.base + self.slope * self.n
        if self.n not in self.seen:
            ms += 100
        self.seen.add(self.n)
        self.calls += 1
        if self.spike_every and self.calls % self.spike_every == 0:
            ms += 50
        self.now += ms / 1000
        self.n += 1


def test_probe_times_one_warm_step():
    m = FakeModel()
    got = measure_step_ms(m, [100, 400], 5, m.clock)
    assert got == {100: pytest.approx(3.0), 400: pytest.approx(6.0)}, \
        "HINT: about 500 ms too much means the prefill is inside the timer; 100 ms means a cold first step."


def test_probe_warms_up_every_context():
    m = FakeModel()
    assert measure_step_ms(m, [100, 400], 1, m.clock)[400] == pytest.approx(6.0), \
        "HINT: with one repeat the median cannot hide a cold first step. Is there an untimed one before it?"


def test_probe_ignores_a_rare_spike():
    m = FakeModel(spike_every=5)
    assert measure_step_ms(m, [100], 9, m.clock)[100] == pytest.approx(3.0), \
        "HINT: another process can steal one step. Which statistic ignores that?"


def test_fit_recovers_the_cost():
    cost = fit_step_cost({100: 3.0, 400: 6.0, 1000: 12.0})
    assert (cost.base_ms, cost.per_position_ms) == (pytest.approx(2.0), pytest.approx(0.01))


def test_prediction_adds_up_every_step():
    cost = StepCost(2.0, 0.01)
    want = sum(2.0 + 0.01 * (225 + i) for i in range(751))
    assert predict_ar_ms(cost, 225, 751) == pytest.approx(want), \
        "HINT: the context grows by one per step. Which context does step 1 see, and which does the last see?"
    assert predict_ar_ms(cost, 225, 1) == pytest.approx(4.25)


def test_prediction_matches_a_run_of_the_same_model():
    m = FakeModel()
    for n in range(10, 80):
        m.seen.add(n)
    got = time_generation_ms(m, 10, 60, m.clock)
    assert got == pytest.approx(predict_ar_ms(StepCost(2.0, 0.01), 10, 60)), \
        "HINT: time all steps in one block, without the prefill."


def test_worked_hypothetical_timing():
    total = predict_ar_ms(StepCost(12.0, 0.0), 225, 751) + 7 * 30
    assert total == pytest.approx(9222) and real_time_factor(total, 10) == pytest.approx(0.9222)
    assert signed_error(120, 100) == pytest.approx(0.2) and signed_error(80, 100) == pytest.approx(-0.2)
