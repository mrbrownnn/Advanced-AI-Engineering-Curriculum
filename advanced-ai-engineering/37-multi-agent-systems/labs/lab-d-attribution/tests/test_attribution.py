import math

import pytest
from attribution import (Blame, all_at_once, binary_search, evaluate, log_rows, replay,
                         step_by_step, wilson)
from env import Env, Judge, make_trajectory

CLEAR = dict(noise=0.0)
TRAJ = [make_trajectory(i, seed=3) for i in range(200)]


def test_lesson_37_6_numbers():
    assert [round(x, 3) for x in wilson(27, 50)] == [0.404, 0.670], "HINT: Lesson 37.6 example"
    assert [round(x, 3) for x in wilson(7, 50)] == [0.070, 0.262]
    assert wilson(0, 10)[0] == pytest.approx(0) and wilson(10, 10)[1] == pytest.approx(1)
    with pytest.raises(ValueError):
        wilson(3, 2)


def test_log():
    t = TRAJ[0]
    rows = log_rows(t)
    assert [r["step_id"] for r in rows] == list(range(20))
    assert all(r["task_id"] == t.task_id and r["agent_id"] == t.agents[r["step_id"]] for r in rows)
    assert rows[0]["input"] == t.start and rows[-1]["output"] != t.truth
    assert all(a["output"] == b["input"] for a, b in zip(rows, rows[1:]))


@pytest.mark.parametrize("method", [all_at_once, step_by_step, binary_search])
def test_noise_free_judge_is_right(method):
    for t in TRAJ:
        judge = Judge(**CLEAR)
        blame = method(t, judge)
        assert blame.step == t.decisive, "HINT: with a perfect judge every method must find it"
        assert blame.calls == judge.calls, "HINT: report every call you made"


def test_call_costs():
    for t in TRAJ[:50]:
        assert all_at_once(t, Judge()).calls == 1
        assert binary_search(t, Judge()).calls <= math.ceil(math.log2(20)), "HINT: halve, do not scan"
        blame = step_by_step(t, Judge(**CLEAR))
        assert blame.calls == t.decisive + 1, "HINT: stop at the first flag"
    silent = Judge(noise=0.0)
    silent.is_error = lambda traj, step: False
    assert step_by_step(TRAJ[0], silent).step is None


def test_loud_symptom_splits_the_methods():
    traj = [make_trajectory(i, later_symptom=True) for i in range(100)]
    for t in traj:
        assert all_at_once(t, Judge(noise=0.0)).step == t.symptom
        assert step_by_step(t, Judge(noise=0.0)).step == t.decisive, "HINT: earliest, not loudest"


def test_deterministic_replay():
    for t in TRAJ:
        env = Env()
        blame = replay(t, env)
        assert blame.step == t.decisive and blame.conclusive, "HINT: earliest step that repairs the run"
        assert blame.calls == env.calls == 3 * (t.decisive + 1)


def test_replay_reports_what_it_cannot_settle():
    always = Env(persistence=1.0)
    blame = replay(TRAJ[0], always)
    assert blame.step is None and blame.calls == 60, "HINT: a fault that repeats cannot be replayed away"
    blames = [replay(t, Env(persistence=0.5)) for t in TRAJ]
    assert 0.2 < sum(not b.conclusive for b in blames) / 200 < 0.9
    step_right = sum(b.step == t.decisive for t, b in zip(TRAJ, blames)) / 200
    assert 0.35 < step_right < 0.65, "HINT: a majority of reruns decides, not a single lucky one"


def test_evaluate():
    t = TRAJ[0]
    other = next(i for i in range(t.length) if i != t.decisive and t.agents[i] == t.agents[t.decisive])
    stranger = next(i for i in range(t.length) if t.agents[i] != t.agents[t.decisive])
    blames = [Blame(t.decisive, 1), Blame(other, 3), Blame(stranger, 5), Blame(None, 7, False)]
    r = evaluate([t] * 4, blames, Env())
    assert (r["step_accuracy"], r["agent_accuracy"], r["calls"]) == (0.25, 0.5, 4), \
        "HINT: right agent, wrong step counts once"
    assert r["fix_success"] == 0.25 and r["inconclusive"] == 0.25 and r["symptom_blamed"] == 0
    assert r["step_ci"] == pytest.approx(wilson(1, 4))
    with pytest.raises(ValueError):
        evaluate([], [], Env())
