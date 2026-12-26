import pytest
from regimes import (REGIMES, recall, remove_all_tools, returned_tail, run_regime,
                     supervisor_input, verifiability, worker_input)
from transcript import Message, make_traces

TASK = Message("user", "task", 2000, "research question")


def example():
    # Lesson 37.3: a round appends 6,000 tokens in full, 450 as last message plus handoffs.
    return make_traces(m=3, reasoning=2000, tool_output=3450, final=400)


def test_formulas_reproduce_the_lesson_table():
    assert (supervisor_input(2000, 6000, 3), worker_input(2000, 6000, 3)) == (44_000, 24_000)
    assert (supervisor_input(2000, 450, 3), worker_input(2000, 450, 3)) == (10_700, 7_350), \
        "HINT: Lesson 37.3 table"


@pytest.mark.parametrize("regime,total", [("full_history", 68_000), ("last_message", 18_050),
                                          ("isolated", 11_300)])
def test_runs_reproduce_the_lesson_table(regime, total):
    traces, facts = example()
    run = run_regime(regime, TASK, traces, facts=facts)
    assert run.input_tokens == total, "HINT: check what each call has read at that moment"
    assert len(run.calls) == 7


def test_forward_all_is_a_chain_with_a_writer():
    traces, facts = example()
    run = run_regime("forward_all", TASK, traces)
    assert [a for a, _ in run.calls] == ["worker0", "worker1", "worker2", "writer"]
    assert [t for _, t in run.calls] == [2000, 7950, 13900, 19850]
    assert recall(run.final_view, facts) == 1.0, "HINT: nothing is dropped when everything is forwarded"


def test_returned_tail_rule():
    traces, _ = make_traces(m=2, ends_on_tool=(1,))
    assert [m.kind for m in returned_tail(traces[0])] == ["final"]
    assert [m.kind for m in returned_tail(traces[1])] == ["tool_call", "tool_output"], \
        "HINT: a tool answer without its call makes no sense to the reader"


def test_recall_follows_what_each_regime_keeps():
    traces, facts = make_traces(m=4, report_prob=0.4)
    r = {g: recall(run_regime(g, TASK, traces, facts=facts).final_view, facts) for g in REGIMES}
    assert r["full_history"] == r["forward_all"] == 1.0
    assert 0 < r["last_message"] < 1 and r["isolated"] == r["last_message"], \
        "HINT: both send the supervisor the same text back from a worker"


def test_summary_budget_limits_recall():
    traces, facts = make_traces(m=4)
    get = lambda n: run_regime("summarized", TASK, traces, facts=facts, summary_tokens=n)
    assert recall(get(100).final_view, facts) == pytest.approx(5 / 20), \
        "HINT: each new summary replaces the old one, so the budget bounds what survives"
    assert recall(get(400).final_view, facts) == 1.0, "HINT: carry the previous summary forward"
    assert [t for _, t in get(100).calls] == [2000] + [2100] * 4


def test_isolated_worker_reads_only_its_argument():
    traces, _ = example()
    run = run_regime("isolated", TASK, traces, arg_tokens=123)
    assert [t for a, t in run.calls if a.startswith("worker")] == [123] * 3


def test_tool_filter_keeps_claims_but_loses_sources():
    traces, facts = make_traces(m=4, report_prob=0.5)
    view = run_regime("forward_all", TASK, traces).final_view
    stripped = remove_all_tools(view)
    assert {m.kind for m in stripped} == {"task", "reasoning", "final"}
    cited = [f for f in facts if any(f in m.text for m in stripped)]
    assert cited and verifiability(view, cited) == 1.0
    assert recall(stripped, cited) == 1.0 and verifiability(stripped, cited) == 0.0, \
        "HINT: an assistant sentence repeating a fact is not its source"
    with pytest.raises(ValueError):
        verifiability(view, [])


def test_unknown_regime():
    with pytest.raises(ValueError):
        run_regime("broadcast", TASK, [])
