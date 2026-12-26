import pytest
from hypothesis import given, settings, strategies as st

from pipeline import one_shot_elapsed, ring_cycle, simulate_one_shot, simulate_ring, steady_state


def constant(stage_ms):
    return lambda b, k, i: stage_ms[i]


@pytest.mark.parametrize("stage_ms,hop,m,cycle", [
    ([6] * 4, 0.5, 1, 26), ([6] * 4, 0.5, 4, 26), ([6] * 4, 0.5, 5, 30), ([6, 6, 6, 9], 0.5, 4, 36),
    ([5, 8, 5], 0.4, 1, 19.2), ([5, 8, 5], 0.4, 2, 19.2), ([5, 8, 5], 0.4, 3, 24)])
def test_formula_and_simulation_on_lesson_numbers(stage_ms, hop, m, cycle):
    hops = [hop] * len(stage_ms)
    assert ring_cycle(stage_ms, hops, m) == pytest.approx(cycle), "HINT: when can batch 1's next token enter stage 1?"
    got = steady_state(simulate_ring(constant(stage_ms), hops, m, 40), len(stage_ms), 10)
    assert got["cycle_ms"] == pytest.approx(cycle), \
        "HINT: a hop delays the batch but leaves the stage free, and a batch waits for its own previous step."
    assert got["steps_per_s"] == pytest.approx(1000 * m / cycle)
    assert got["utilization"] == pytest.approx([m * t / cycle for t in stage_ms]), "HINT: busy time over elapsed time, per stage."


def test_one_shot():
    assert one_shot_elapsed(6, 4, 5) == 48, "HINT: the first batch needs 4 stages; each later one is 6 ms behind."
    spans = simulate_one_shot(lambda b, i: 6.0, [0.0] * 4, 5)
    assert max(s.end for s in spans) == pytest.approx(48) and len(spans) == 20


def test_first_steps_by_hand():
    spans = simulate_ring(constant([2, 3]), [1, 1], 2, 2)
    got = {(s.batch, s.step, s.stage): (s.start, s.end) for s in spans}
    assert got == {(0, 0, 0): (0, 2), (1, 0, 0): (2, 4), (0, 0, 1): (3, 6), (1, 0, 1): (6, 9),
                   (0, 1, 0): (7, 9), (1, 1, 0): (10, 12), (0, 1, 1): (10, 13), (1, 1, 1): (13, 16)}, \
        "HINT: draw the two stages as two rows. Batch 1 reaches stage 1 at 5 but the stage is busy until 6."


@settings(max_examples=40, deadline=None)
@given(st.integers(1, 4), st.integers(1, 5), st.integers(0, 10_000))
def test_timeline_is_legal_for_any_work(stages, m, seed):
    def work(b, k, i):
        return 1 + (seed + 7 * b + 13 * k + 5 * i + b * k * i) % 11
    hops = [0.5 * (i + 1) for i in range(stages)]
    spans = simulate_ring(work, hops, m, 6)
    assert len(spans) == m * 6 * stages, "HINT: every batch visits every stage once per step. Forward work only."
    assert all(s.end - s.start == pytest.approx(work(s.batch, s.step, s.stage)) for s in spans)
    arrival = {}
    for b in range(m):
        path = sorted((s for s in spans if s.batch == b), key=lambda s: (s.step, s.stage))
        arrival[b, 0, 0] = 0.0
        for a, c in zip(path, path[1:]):
            arrival[b, c.step, c.stage] = a.end + hops[a.stage]
            assert c.start >= a.end + hops[a.stage] - 1e-9, "HINT: a batch started before its previous stage was done."
    for i in range(stages):
        free = 0.0
        for s in sorted((s for s in spans if s.stage == i), key=lambda s: s.start):
            ready = arrival[s.batch, s.step, i]
            assert s.start == pytest.approx(max(free, ready)), "HINT: a stage overlapped work, or idled with work waiting."
            free = s.end
