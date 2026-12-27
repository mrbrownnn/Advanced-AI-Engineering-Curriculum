import pytest
from controller import Policy, TurnController


def walk(policy, *events):
    c = TurnController(policy)
    return [getattr(c, "on_" + e)() for e in events]


def test_confirmed_turn():
    assert walk(Policy(eager=False), "eager", "confirmed", "tool_call", "tool_done") == \
        [[], ["infer"], ["run_tool"], []], "HINT: without eager starts, everything follows the confirmation."


@pytest.mark.parametrize("tools, call, confirm", [("preemptive", ["run_tool"], ["confirm"]),
                                                  ("cancel", ["drop"], ["infer"]),
                                                  ("confirmed", [], ["confirm", "run_tool"])])
def test_early_tool_call(tools, call, confirm):
    assert walk(Policy(tools=tools), "eager", "tool_call", "confirmed") == [["infer_early"], call, confirm], \
        "HINT: the three rules in the docstring of on_tool_call."


@pytest.mark.parametrize("tools", ["preemptive", "cancel", "confirmed"])
def test_tool_call_after_the_confirmation(tools):
    assert walk(Policy(tools=tools), "eager", "confirmed", "tool_call") == \
        [["infer_early"], ["confirm"], ["run_tool"]], "HINT: once the turn is confirmed, the inference is not early any more."


def test_user_comes_back():
    assert walk(Policy(tools="confirmed"), "eager", "user_back", "confirmed") == \
        [["infer_early"], ["drop"], ["infer"]], "HINT: the early inference used an old transcript."
    assert walk(Policy(tools="confirmed"), "eager", "tool_call", "user_back", "confirmed")[-1] == ["infer"], \
        "HINT: a waiting tool call is as old as its transcript."
    assert walk(Policy(tools="confirmed"), "eager", "tool_call", "user_back", "eager", "confirmed")[-1] == ["confirm"], \
        "HINT: the new early inference has not asked for a tool yet. Whose call did you run?"
    assert walk(Policy(), "confirmed", "tool_call", "user_back")[-1] == ["drop", "cancel_tool"], \
        "HINT: a correction during the tool call must stop the tool."
    assert walk(Policy(), "confirmed", "tool_call", "tool_done", "user_back")[-1] == ["drop"], \
        "HINT: a tool that has returned cannot be stopped."
    assert walk(Policy(), "user_back") == [[]], "HINT: nothing was alive."
    assert walk(Policy(), "eager", "tool_call", "user_back")[-1] == [], "HINT: the tool rule already dropped it."


def test_filler_comes_first():
    assert walk(Policy(filler=True), "eager", "confirmed")[-1] == ["filler", "confirm"], \
        "HINT: the filler covers the wait, so it goes out before anything else."
