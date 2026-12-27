"""The parts together, in a closed loop with synthetic sound."""
import pytest
from controller import BargeInConfig
from scene import make_script
from session import run_session


def replies(*labels, seed=1):
    return [s for s in make_script(1, seed) if s.label in labels]


def test_echo_stops_the_agent_without_aec():
    (log,) = run_session(replies("quiet"), BargeInConfig(), aec=False)
    assert log.false_stops and not log.completed, "HINT: with no canceller the VAD hears the agent."


def test_aec_lets_the_reply_finish():
    (log,) = run_session(replies("quiet"), BargeInConfig())
    assert log.completed and log.false_stops == 0, f"HINT: echo still triggers the controller: {log.events}"


@pytest.mark.parametrize("config, flush, total", [(BargeInConfig(200), True, 260), (BargeInConfig(200), False, 660),
                                                  (BargeInConfig(500), True, 560)])
def test_stop_latency_of_the_lesson(config, flush, total):
    logs = run_session(replies("quiet", "interrupt"), config, flush=flush)
    assert abs(logs[-1].stop["total"] - total) <= 40, \
        f"HINT: Lesson 13.4 predicts {total} ms (frames add up to 20 ms per term). Terms: {logs[-1].stop}"


def test_no_generation_survives_an_interruption():
    logs = run_session(replies("quiet", "interrupt", "early interrupt"), BargeInConfig())
    assert sum(log.orphan_ms for log in logs) == 0, "HINT: the LLM stream still writes a reply that is dead."
    assert logs[1].heard_by_history == logs[1].heard_on_recording > 0, "HINT: history must match the recording."
