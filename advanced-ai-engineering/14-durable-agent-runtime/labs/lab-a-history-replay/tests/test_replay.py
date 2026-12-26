import pytest
from sim import History, World
from replay import NondeterminismError, fold, reduce, replay

FOUR = [{"type": "Started", "input": {}},
        {"type": "StepScheduled", "step": 1, "name": "a", "args": {}},
        {"type": "StepCompleted", "step": 1, "result": "ok"},
        {"type": "StepScheduled", "step": 2, "name": "b", "args": {}}]


def two_steps(ctx, inp):
    yield ctx.step("a")
    yield ctx.step("b")
    return "end"


def timer_before_b(ctx, inp):
    yield ctx.step("a")
    yield ctx.timer(5)
    yield ctx.step("b")
    return "end"


def test_fold_matches_lesson_14_1_prefixes():
    want = [{}, {"status": "running"}, {"status": "running", "pending": 1},
            {"status": "running", "step": 1}, {"status": "running", "step": 1, "pending": 2}]
    got = [fold(FOUR[:n]) for n in range(5)]
    assert got == want, "HINT: compare with Guided Practice (a) of Lesson 14.1"


def test_reducer_is_pure():
    state = {"status": "running"}
    reduce(state, FOUR[1])
    assert state == {"status": "running"}, "HINT: return a new dict; checkpoints share old ones"
    assert fold(FOUR[2:], fold(FOUR[:2])) == fold(FOUR), "HINT: state_k plus the suffix is enough"


def test_replay_reports_frontier_without_side_effects():
    world = World()
    assert replay(two_steps, FOUR[:1], world).status == "new"
    pending = replay(two_steps, FOUR, world)
    assert (pending.status, pending.step) == ("pending", 2), "HINT: scheduled is not completed"
    assert not world.dispatches, "HINT: replay must not perform I/O"


def test_first_divergence_is_the_first_affected_command():
    with pytest.raises(NondeterminismError) as err:
        replay(timer_before_b, FOUR, World())
    assert err.value.position == 4, "HINT: e1-e3 replay cleanly under the revision"


def test_changed_arguments_diverge():
    def other_args(ctx, inp):
        yield ctx.step("a", {"x": 1})
    with pytest.raises(NondeterminismError):
        replay(other_args, FOUR[:2], World())


def test_code_that_stops_early_diverges():
    def one_step(ctx, inp):
        yield ctx.step("a")
        return "end"
    with pytest.raises(NondeterminismError):
        replay(one_step, FOUR, World())


def test_different_recorded_result_diverges():
    done = FOUR + [{"type": "StepCompleted", "step": 2, "result": "ok"},
                   {"type": "Completed", "result": "something else"}]
    with pytest.raises(NondeterminismError):
        replay(two_steps, done, World())


def test_recorded_value_wins_over_the_world():
    def reads(ctx, inp):
        value = yield ctx.record("random", ctx.env.random_id)
        return value
    history = [{"type": "Started", "input": {}},
               {"type": "Recorded", "step": 1, "kind": "random", "value": "abc"}]
    out = replay(reads, history, World())
    assert (out.status, out.result) == ("done", "abc"), "HINT: during replay the history answers"
