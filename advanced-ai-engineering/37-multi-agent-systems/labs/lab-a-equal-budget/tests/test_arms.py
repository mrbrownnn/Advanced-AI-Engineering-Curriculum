import statistics

import pytest
from arms import run_debate, run_orchestrator, run_sas_matched, run_sas_native, sas_input
from world import ANSWER, PLAN_THINKING, SYNTH_THINKING, Setup, Task, World

IND, CHAIN = Task(1, chain=False), Task(1, chain=True)


def tasks(chain, n=600):
    return [Task(i, chain) for i in range(n)]


def test_native_is_one_call():
    o = run_sas_native(World(), IND)
    assert len(o.calls) == 1 and o.tokens == sas_input(IND) + 1500 + IND.m * ANSWER, \
        "HINT: the native arm is one controller with its default budget"


@pytest.mark.parametrize("cap", [None, 1500, 4000])
def test_matched_arm_matches_measured_spend(cap):
    w = World(Setup(thinking_cap=cap))
    for target in (30_000, 60_000):
        o = run_sas_matched(w, IND, target)
        one_call = sas_input(IND) + IND.m * ANSWER + (cap or 0)
        assert 0.98 * target <= o.tokens <= target + 2 * one_call, \
            "HINT: match what was spent, not what was asked for"
        if cap is None:
            assert abs(o.tokens - target) <= 0.02 * target, "HINT: nothing stops you here"
        else:
            assert min(c.thinking for c in o.calls) == cap, \
                "HINT: a sample that barely thinks still gets a full vote"
        assert all(c.input_tokens == sas_input(IND) for c in o.calls), \
            "HINT: the single agent keeps the whole context on every call"
        assert len(o.calls) % 2 == 1, "HINT: an even vote can tie"


def test_matched_arm_thinks_longer_when_nothing_stops_it():
    assert len(run_sas_matched(World(), IND, 40_000).calls) == 1, \
        "HINT: without a cap, one long call already spends the target"


def test_matched_extra_samples_help():
    w = World(Setup(thinking_cap=1500, shared_error=0.0, load_penalty=0.3, skill=3.0))
    one = statistics.mean(run_sas_native(w, t).success for t in tasks(False))
    many = statistics.mean(run_sas_matched(w, t, 60_000).success for t in tasks(False))
    assert many > one + 0.05, "HINT: independent samples plus a vote should buy something"


@pytest.mark.parametrize("task", [IND, CHAIN])
def test_orchestrator_spends_the_budget(task):
    for n in (1, 3, 5):
        o = run_orchestrator(World(), task, n, 40_000)
        assert 40_000 - task.m < o.tokens <= 40_000, \
            "HINT: all tokens of all calls count against the budget"
        assert len(o.calls) == n + 2
        assert o.calls[0].thinking == PLAN_THINKING and o.calls[-1].thinking == SYNTH_THINKING


def test_orchestrator_latency_depends_on_coupling():
    ind = run_orchestrator(World(), IND, 5, 40_000)
    chain = run_orchestrator(World(), CHAIN, 5, 40_300 + 900)
    lead = ind.calls[0].seconds + ind.calls[-1].seconds
    assert ind.wall_s == pytest.approx(lead + max(c.seconds for c in ind.calls[1:-1])), \
        "HINT: independent workers run side by side"
    assert chain.wall_s == pytest.approx(sum(c.seconds for c in chain.calls)), \
        "HINT: a chain step cannot start before the step it depends on ends"


def test_handoff_loss_hurts_only_chain_boundaries():
    w = World(Setup(handoff_loss=1.0, skill=6.0, load_penalty=0.0))
    assert statistics.mean(run_orchestrator(w, t, 5, 60_000).success for t in tasks(False, 100)) > 0.8
    assert not any(run_orchestrator(w, t, 5, 60_000).success for t in tasks(True, 100)), \
        "HINT: a chain worker needs the detail that crosses the boundary"
    assert statistics.mean(run_orchestrator(w, t, 1, 60_000).success for t in tasks(True, 100)) > 0.8, \
        "HINT: one worker holding the whole chain has no worker-to-worker boundary"


def test_context_load_reaches_the_solver():
    w = World(Setup(skill=2.0, load_penalty=3.0))
    big = statistics.mean(run_sas_native(w, t, 5000).success for t in tasks(False, 300))
    split = statistics.mean(run_orchestrator(w, t, 5, sas_input(IND) + 5000 + 6000).success
                            for t in tasks(False, 300))
    assert split > big + 0.2, "HINT: pass each call's own input size to the solver"


def test_debate_tokens_and_rounds():
    o = run_debate(World(), IND, 3, 90_000)
    assert len(o.calls) == 6 and 90_000 - 6 < o.tokens <= 90_000, "HINT: n * (rounds + 1) calls"
    assert o.calls[3].input_tokens == sas_input(IND) + 3 * IND.m * ANSWER, \
        "HINT: a revising agent reads every previous answer"
    assert len({c.thinking for c in o.calls}) == 1
    assert len(run_debate(World(), IND, 1, 30_000).calls) == 1, "HINT: nobody to debate with"


def test_conformity_one_freezes_the_first_vote():
    w = World(Setup(skill=1.5, shared_error=0.0))
    frozen = [run_debate(w, t, 3, 90_000, rounds=1, conformity=1.0).success for t in tasks(False, 300)]
    more = [run_debate(w, t, 3, 130_000, rounds=2, conformity=1.0).success for t in tasks(False, 300)]
    assert abs(statistics.mean(frozen) - statistics.mean(more)) < 0.08


def test_too_small_budgets_are_refused():
    for fn in (lambda: run_orchestrator(World(), IND, 3, 5_000), lambda: run_debate(World(), IND, 3, 5_000),
               lambda: run_sas_matched(World(), IND, 5_000)):
        with pytest.raises(ValueError):
            fn()
