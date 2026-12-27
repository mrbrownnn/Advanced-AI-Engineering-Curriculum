import pytest

from audio import conversation, vad_flags
from endpoint import Endpointer, end_latency, endpoint_times, score_turns


def flags(text):
    return [c == "S" for c in text]


def test_budget():
    assert end_latency(0.50, 0.03, 0.15) == pytest.approx(0.68), "HINT: the frame is part of the budget."


def test_timer_starts_after_one_silent_frame():
    # Frames of 0.1 s. Speech ends at 0.3; the timer starts at 0.4.
    assert endpoint_times(flags("SSS......"), 0.3, 0.1) == pytest.approx([0.7]), "HINT: T_s + f after the last speech."
    assert endpoint_times(flags("SSS......"), 0.25, 0.1) == pytest.approx([0.7]), "HINT: decisions exist only at frame ends."
    assert endpoint_times(flags("S.."), 0.0, 0.1) == pytest.approx([0.2])


def test_speech_resets_and_silence_alone_never_fires():
    assert endpoint_times(flags("........"), 0.2, 0.1) == [], "HINT: no turn has started."
    assert endpoint_times(flags("S..S..S....."), 0.2, 0.1) == pytest.approx([1.0]), "HINT: the timer starts again from zero."
    assert len(endpoint_times(flags("S..........S......"), 0.2, 0.1)) == 2, "HINT: once per silence, and again later."


def test_scoring():
    turns = [(1.0, 3.0), (6.0, 8.0), (10.0, 11.0)]
    s = score_turns([2.0, 2.5, 3.7, 8.4, 9.9], turns)
    assert s["cutoff_rate"] == pytest.approx(1 / 3), "HINT: count turns, not endpoints."
    assert s["latencies"] == pytest.approx([0.7, 0.4]), "HINT: first endpoint after the TRUE end, cut off or not."
    assert s["missed_rate"] == pytest.approx(1 / 3), "HINT: a turn with no endpoint must stay visible."


def test_on_synthetic_audio():
    x, turns = conversation(1, turns=20)
    f, frame = vad_flags(x, "energy")
    s = score_turns(endpoint_times(f, 0.8, frame), turns)
    assert s["missed_rate"] == 0
    assert all(0.8 <= v <= 0.8 + 3 * frame + 0.03 for v in s["latencies"]), \
        "HINT: about T_s + f, plus the frame grid."
