"""The simulator with your gate, controller and ledger."""
import pytest
from controller import Policy
from ledger import expected_saving, expected_waste, measured_rates, passed, stale_bookings, tool_latency
from scripts import Times, Utterance, make_script
from sim import TurnLog, run_utterance

CLEAN = Utterance(0, "clean", ((0, 1000, "Rome"),), (True,))
FIX = Utterance(1, "self-correction", ((0, 1000, "Rome"), (1700, 2500, "Milan")), (True, True))


def test_lesson_budget():
    log = run_utterance(CLEAN, Policy(eager=False, filler=True), Times(confirm=250))
    assert (log.answer, log.first_response) == (1790, 490), "HINT: the worked example of Lesson 13.5."
    slow = run_utterance(CLEAN, Policy(eager=False), Times(confirm=250, tool=1200))
    assert slow.answer == slow.first_response == 2590, "HINT: Guided Practice (a), and no filler."


def test_rome_no_milan():
    pre = run_utterance(FIX, Policy(tools="preemptive"), Times(tool=200))
    assert [c for _, c in pre.bookings] == ["Rome", "Milan"], f"HINT: the early call books Rome. Events: {pre.events}"
    assert stale_bookings(pre) == 1 and not passed(pre) and tool_latency(pre) < 0, \
        "HINT: a negative tool latency next to a later correction is the signature of a stale commit."
    for tools in ("cancel", "confirmed"):
        log = run_utterance(FIX, Policy(tools=tools), Times(tool=200))
        assert passed(log) and stale_bookings(log) == 0 and tool_latency(log) > 0, \
            f"HINT: {tools}: no tool before the confirmation. Events: {log.events}"


def test_correction_during_the_tool_call():
    late = Utterance(2, "late correction", ((0, 1000, "Rome"), (2300, 3000, "Milan")), (False, True))
    times = Times(effect_at=1.0)
    assert passed(run_utterance(late, Policy(), times)), "HINT: cancel the tool before its effect, then book Milan."
    muted = run_utterance(late, Policy(mute=True), times)
    assert [c for _, c in muted.bookings] == ["Rome"], "HINT: a muted user is not heard."


@pytest.mark.parametrize("tools", ["preemptive", "cancel", "confirmed"])
def test_no_withdrawn_audio_is_played(tools):
    logs = [run_utterance(u, Policy(tools=tools), Times(confirm=1200)) for u in make_script(30, 3)]
    assert sum(x.withdrawn_audio for x in logs) == 0, "HINT: frames of a dropped response reached the loudspeaker."
    assert all(x.answer is not None for x in logs), "HINT: every utterance ends with an answer that is heard."


def test_formulas():
    assert expected_saving(0.8, 0.25, 300) == pytest.approx(180) and expected_waste(0.8, 0.25) == pytest.approx(0.4), \
        "HINT: the worked example of Lesson 13.3."
    assert expected_saving(0.6, 0.25, 300) == pytest.approx(135) and expected_waste(0.6, 0.25) == pytest.approx(0.55), \
        "HINT: Guided Practice (a) of Lesson 13.3."


def test_measured_rates():
    def log(**k):
        return TurnLog(0, "", True, 0.0, None, **k)
    r = measured_rates([log(eager=2, guesses_confirmed=1, released=1), log(eager=2, guesses_confirmed=2,
                       confirmed_but_cancelled=1, released=1), log()])
    assert (r["eager"], r["q"], r["waste"]) == (4, 0.75, 0.5) and r["f"] == pytest.approx(1 / 3), \
        "HINT: q is per eager event, f is per CONFIRMED event."
    assert r["waste"] == pytest.approx(expected_waste(r["q"], r["f"])), "HINT: the two definitions must agree."
    assert measured_rates([log()]) == {"eager": 0, "q": 0.0, "f": 0.0, "waste": 0.0}, "HINT: no events, no division."


def test_pass_needs_exactly_one_right_booking():
    def log(tool, *cities):
        return TurnLog(0, "", tool, 0.0, "Milan" if tool else None, bookings=[(0.0, c) for c in cities])
    assert [passed(x) for x in (log(True, "Milan"), log(True), log(True, "Rome", "Milan"), log(True, "Milan", "Milan"),
                                log(False), log(False, "Rome"))] == [True, False, False, False, True, False], \
        "HINT: a second booking does not undo the first."
