"""Crash sweeps: every boundary of the no-crash run, then every ordered pair."""
from itertools import combinations

import pytest
from engine import run_task, signal, start
from replay import replay
from sim import Crash, History, Injector, SimClock, World, run_worker
from workflows import REVISIONS, order


def execute(*crash_at, workflow=order, wf_id="wf-42"):
    inj, clock = Injector(*crash_at), SimClock()
    history, world = History(wf_id, clock, inj), World(clock, inj, seed=1)

    def handler():
        start(history, {})
        run_task(workflow, history, world)

    run_worker(handler, clock, inj)
    return history, world, inj


def shape(history):
    return [(e["type"], e.get("step")) for e in history.events]


def test_no_crash_run():
    history, world, _ = execute()
    assert history.events[-1]["type"] == "Completed"
    assert len(world.effects) == 6, "HINT: four reservations, one quote, one notification"
    assert all(n == 1 for n in world.dispatches.values())


def check_against_oracle(crashes, oracle, label):
    history, world, _ = execute(*crashes)
    assert shape(history) == shape(oracle[0]), f"HINT: history differs after crash at {label}: nothing may be recorded twice or skipped"
    assert set(world.effects) == set(oracle[1].effects), f"HINT: effect identities changed after crash at {label}; what is your key made of?"
    assert not world.conflicts, f"HINT: one key carried two intents after crash at {label}; which value was not recorded?"


def test_crash_at_every_boundary():
    oracle = execute()
    for i, label in enumerate(oracle[2].trace):
        check_against_oracle((i,), oracle, f"#{i} {label}")


def test_crash_twice_at_every_pair():
    oracle = execute()
    for i, j in combinations(range(len(oracle[2].trace) + 3), 2):
        check_against_oracle((i, j), oracle, f"#{i} and #{j}")


def test_keys_differ_between_workflows():
    a, b = execute(wf_id="wf-1")[1], execute(wf_id="wf-2")[1]
    assert not set(a.effects) & set(b.effects), "HINT: a logical effect belongs to one run"


def test_timer_is_not_restarted_from_zero():
    oracle = execute()
    after = oracle[2].trace.index("after:TimerStarted")
    history, _, _ = execute(after)
    events = history.events
    started = next(e for e in events if e["type"] == "TimerStarted")
    fired = next(e for e in events if e["type"] == "TimerFired")
    assert 30 <= fired["t"] - started["t"] < 59, "HINT: persist the deadline, not the remaining sleep"


@pytest.mark.parametrize("dedup_case", ["start", "signal"])
def test_client_retry_converges(dedup_case):
    """Lesson 14.1 cases S1/S2 and T1/T2: crash either side of the commit, then retry."""
    for side in (0, 1):
        history = History(inj=Injector())
        if dedup_case == "signal":
            start(history, {})
        history.inj = Injector(side)
        send = (lambda: start(history, {})) if dedup_case == "start" else (
            lambda: signal(history, "approve-1", {"ok": True}))
        with pytest.raises(Crash):
            send()
        assert len(history.events) == side + (dedup_case == "signal")
        answer = send()
        assert answer == (("started", "accepted")[dedup_case == "signal"] if side == 0 else
                          ("exists", "duplicate")[dedup_case == "signal"])
        assert len(history.events) == 1 + (dedup_case == "signal"), "HINT: the store, not the client, makes the retry converge"


@pytest.mark.parametrize("name", [n for n in REVISIONS if n != "refactor_only"])
def test_retained_history_exposes_revision(name):
    history, _, _ = execute()
    world = World(SimClock(10_000), seed=99, config={"region": "us"})
    diverged = 0
    for seed in range(20):
        world.rng.seed(seed)
        try:
            replay(REVISIONS[name], history.events, world)
        except Exception as error:
            assert type(error).__name__ == "NondeterminismError"
            diverged += 1
    assert diverged, f"HINT: {name} changes the commands; compare each emitted command in full"


def test_harmless_refactor_replays():
    history, world, _ = execute()
    assert replay(REVISIONS["refactor_only"], history.events, World()).status == "done"
