import random

import pytest
from gate import DROPPING, HOLDING, OPEN, Frame, SpeculationGate


def response(i, audio=2):
    return [Frame("start", i), *[Frame("audio", i)] * audio, Frame("end", i)]


def feed(gate, frames):
    return [f for frame in frames for f in gate.push(frame)]


def test_without_speculation_everything_passes():
    gate = SpeculationGate()
    assert feed(gate, response(1)) == response(1) and gate.confirm() == [], "HINT: a committed turn needs no gate."


def test_hold_then_release_in_order():
    gate, frames = SpeculationGate(), response(1)
    gate.begin_speculation()
    assert feed(gate, frames[:2]) == [] and gate.state == HOLDING, "HINT: nobody may hear an unconfirmed answer."
    assert gate.confirm() == frames[:2], "HINT: release in arrival order."
    assert feed(gate, frames[2:]) == frames[2:] and gate.state == OPEN, "HINT: after the release the gate is open."


def test_confirmation_before_the_first_frame():
    gate = SpeculationGate()
    gate.begin_speculation()
    assert gate.confirm() == []
    assert feed(gate, response(1)) == response(1), \
        "HINT: detail 1 of Lesson 13.3. A confirmation that comes early must not be lost."


def test_withdrawn_response_is_dropped_to_its_end():
    gate = SpeculationGate()
    gate.begin_speculation()
    feed(gate, response(1)[:2])
    assert gate.cancel() == [] and gate.state == DROPPING
    assert feed(gate, response(1)[2:]) == [], "HINT: the rest of a withdrawn response must be discarded too."
    assert feed(gate, response(2)) == response(2), "HINT: the next response is a new one."


@pytest.mark.parametrize("sent", [0, 4])
def test_cancel_with_nothing_left_to_drop(sent):
    gate = SpeculationGate()
    gate.begin_speculation()
    feed(gate, response(1)[:sent])
    gate.cancel()
    assert feed(gate, response(2)) == response(2), \
        "HINT: no frame of the old response will come. If the gate waits for one, it eats the next answer."


def test_uninterruptible_frames_survive():
    keep = [Frame("other", 1, True), Frame("other", 1, True)]
    gate = SpeculationGate()
    gate.begin_speculation()
    feed(gate, [Frame("start", 1), keep[0], Frame("audio", 1)])
    assert gate.cancel() == [keep[0]], "HINT: detail 2 of Lesson 13.3."
    assert feed(gate, [Frame("audio", 1), keep[1], Frame("end", 1)]) == [keep[1]], "HINT: also while dropping."


def test_cancel_without_speculation_does_nothing():
    gate = SpeculationGate()
    gate.push(Frame("start", 1))
    assert gate.cancel() == [] and gate.push(Frame("audio", 1)), "HINT: the committed answer goes on."


def test_random_histories():
    """Withdrawn audio never leaves, confirmed audio always does, once and in order."""
    rng = random.Random(0)
    for _ in range(500):
        gate, out, expected = SpeculationGate(), [], []
        for i in range(4):
            frames, verdict = response(i, rng.randint(0, 3)), rng.choice(["confirm", "cancel", "committed"])
            when = rng.randint(0, len(frames))
            if verdict != "committed":
                gate.begin_speculation()
            for k in range(len(frames) + 1):
                if k == when and verdict != "committed":
                    out += getattr(gate, verdict)()
                    if verdict == "cancel" and k == 0:
                        break                        # it never started, so it sends nothing
                if k < len(frames):
                    out += gate.push(frames[k])
            expected += [] if verdict == "cancel" else frames
        assert out == expected, "HINT: replay this history by hand and write the state after each frame."
