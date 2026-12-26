import copy
import functools

from corpus import DEPLOYED, HISTORY_LIMIT, corpus, fulfil_v2, v3_naive
from gate import Row, can_retire, check_history, release_decision
from revisions import v3_patched
from sim import World
from replay import replay


@functools.lru_cache(maxsize=None)
def _built():
    return corpus()


def histories():
    """Built inside each test, so an unfinished Lab A shows up as an ordinary failure."""
    return copy.deepcopy(_built())


def test_corpus_covers_every_state():
    retained = histories()
    assert len(retained) == 12
    last = {h["id"]: h["events"][-1]["type"] for h in retained}
    assert last["v1-completed"] == last["v2-completed"] == "Completed"
    assert last["v1-timer_waiting"] == "TimerStarted", "HINT: check your Lab A engine"
    assert last["v1-activity_pending"] == last["v2-compensating"] == "StepScheduled"


def rows(retained, candidate):
    return [check_history(h, candidate, HISTORY_LIMIT) for h in retained]


def test_naive_release_is_blocked():
    retained = histories()
    out = rows(retained, v3_naive)
    assert not any(r.replay_ok for r in out)
    assert {r.divergence_at for r in out} == {2}, "HINT: the first recorded command differs"
    decision = release_decision(out, {})
    assert not decision.allow and decision.stranded_fraction == 1.0
    assert release_decision(out, {1: "old", 2: "old"}).allow


def test_patched_release_passes_all_states():
    retained = histories()
    before = [h["events"] for h in retained]
    out = rows(retained, v3_patched)
    assert all(r.supported for r in out), "HINT: keep old commands for old versions"
    assert release_decision(out, {}).allow
    assert [h["events"] for h in retained] == before


def test_patched_release_changes_new_runs():
    first = replay(v3_patched, [{"type": "Started", "input": {"version": 3, "items": 1}}], World())
    assert first.command.name == "audit"


def test_patch_that_is_right_for_one_version_only_is_blocked():
    retained = histories()
    out = rows(retained, fulfil_v2)
    decision = release_decision(out, {})
    assert not decision.allow and all(i.startswith("v1-") for i in decision.stranded)
    assert release_decision(out, {1: "old"}).allow


def test_history_limit_blocks_even_when_replay_passes():
    retained = histories()
    entry = next(h for h in retained if h["id"] == "v2-near_limit")
    fine = check_history(entry, DEPLOYED[2], HISTORY_LIMIT)
    assert fine.supported and len(entry["events"]) < fine.final_events <= HISTORY_LIMIT
    tight = check_history(entry, DEPLOYED[2], fine.final_events - 1)
    assert tight.replay_ok and not tight.supported, "HINT: the run must be able to finish"


def test_practice_numbers_and_retirement():
    made = [Row(f"a{i}", 1, "open", False, 3, None, False) for i in range(120)]
    made += [Row(f"b{i}", 2, "open", True, None, 9, True) for i in range(300)]
    decision = release_decision(made, {})
    assert not decision.allow and round(100 * decision.stranded_fraction, 1) == 28.6
    runs = [{"version": 1, "open": False, "needs_code": True}, {"version": 2, "open": True, "needs_code": False}]
    assert not can_retire(1, runs) and not can_retire(2, runs)
    assert can_retire(1, [{"version": 1, "open": False, "needs_code": False}, runs[1]])
