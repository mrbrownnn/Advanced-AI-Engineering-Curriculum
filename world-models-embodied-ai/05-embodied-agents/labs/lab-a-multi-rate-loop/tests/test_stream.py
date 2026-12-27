import math

import pytest

from sim import run
from stream import ActionStream
from world import Chunk, Config


def play(stream, start, n, period=0.02):
    return [stream.command(start + i * period) for i in range(n)]


def test_nothing_before_the_first_chunk():
    s = ActionStream(50, 0.02)
    c = s.command(0.0)
    assert (c.status, c.setpoint, c.chunk_id) == ("none", None, None) and math.isinf(c.age_s)
    assert s.remaining_s() == 0


def test_ages_match_the_worked_example():
    s = ActionStream(50, 0.02)
    s.install(Chunk(0, 1.0, tuple(range(25))), now=1.35)
    out = play(s, 1.35, 25)
    assert [c.setpoint for c in out] == list(range(25)), "HINT: one action per call, in order."
    assert out[0].age_s == pytest.approx(0.37), "HINT: age starts at capture and ends at application."
    assert out[-1].age_s == pytest.approx(0.85), "HINT: the last action is 24 periods older than the first."
    assert s.remaining_s() == 0


def test_hold_repeats_and_keeps_ageing():
    s = ActionStream(50, 0.0)
    s.install(Chunk(0, 0.0, (1.0, 2.0)), now=0.1)
    out = play(s, 0.1, 5)
    assert [c.status for c in out] == ["run", "run", "hold", "hold", "hold"], "HINT: hold starts when the chunk is empty."
    assert out[-1].setpoint == 2.0 and out[-1].age_s == pytest.approx(0.18), "HINT: a held command is still getting older."


def test_new_chunk_replaces_the_rest_of_the_old_one():
    s = ActionStream(50, 0.0)
    s.install(Chunk(0, 0.0, (1.0,) * 10), now=0.1)
    play(s, 0.1, 3)
    assert s.remaining_s() == pytest.approx(7 / 50)
    s.install(Chunk(1, 0.12, (5.0, 6.0)), now=0.16)
    c = s.command(0.16)
    assert (c.setpoint, c.chunk_id) == (5.0, 1), "HINT: old actions left in the queue delay the newer ones."
    assert s.remaining_s() == pytest.approx(1 / 50)


def test_late_result_from_an_older_observation_is_ignored():
    s = ActionStream(50, 0.0)
    s.install(Chunk(1, 0.5, (5.0,)), now=0.6)
    s.install(Chunk(0, 0.2, (1.0,)), now=0.7)
    assert s.command(0.7).setpoint == 5.0, "HINT: newest observation wins, not newest arrival."


def test_watchdog_fires_inside_a_chunk_and_recovers():
    s = ActionStream(50, 0.02, max_age_s=0.5)
    s.install(Chunk(0, 1.0, (0.0,) * 25), now=1.35)
    out = play(s, 1.35, 25)
    for c in out:
        assert (c.status == "stop") == (c.age_s > 0.5), "HINT: a chunk that was fresh on arrival can go stale."
        assert (c.setpoint is None) == (c.status == "stop")
    assert any(c.status == "run" for c in out) and out[-1].status == "stop"
    assert s.remaining_s() == 0, "HINT: a stopped stream must still ask for new work."
    s.install(Chunk(1, 1.7, (9.0,)), now=1.86)
    assert s.command(1.86).status == "run"


def test_loop_reproduces_the_worked_example_within_one_period():
    log = run(Config(duration_s=6))
    ages = [c.age_s for t, c in log.applied if c.status == "run"]
    assert min(ages) == pytest.approx(0.37, abs=0.021) and max(ages) == pytest.approx(0.85, abs=0.021), \
        "HINT: the closed loop should show ages from 0.37 s to 0.85 s."
    assert not any(c.status == "hold" for _, c in log.applied), "HINT: a covered chunk leaves no gaps."


def test_blocking_inference_always_leaves_a_gap():
    for h in (25, 100):
        log = run(Config(duration_s=10, chunk_len=h, lead_ms=0))
        holds = sum(c.status == "hold" for _, c in log.applied) / 50
        # The run ends inside a cycle, so the final gap may be partial.
        cycles = sum(ready <= 10 for _, _, ready in log.chunks) - 1
        assert 0.32 * (cycles - 1) <= holds <= 0.36 * (cycles + 1), \
            "HINT: if inference starts when the chunk ends, no chunk length hides the wait."
