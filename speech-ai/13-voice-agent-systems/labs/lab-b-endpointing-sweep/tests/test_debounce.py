import pytest
from debounce import Debouncer, VadParams, pauses, segments, windows_needed

YES, NO = (0.9, 0.8), (0.1, 0.2)
P = VadParams()


def test_window_counts_are_rounded():
    assert windows_needed(0.2) == 6, "HINT: 200 / 32 = 6.25 windows, rounded to the nearest."
    assert windows_needed(0.4) == 12 and windows_needed(0.5) == 16, "HINT: round, do not cut off or round up."
    assert windows_needed(0.001) == 1, "HINT: at least one window decides."


def test_short_noise_and_short_word_are_both_ignored():
    assert segments([YES] * 5 + [NO] * 30, P) == [], "HINT: a 150 ms cough covers 5 windows. 6 are needed."
    assert len(segments([YES] * 6 + [NO] * 30, P)) == 1, "HINT: the sixth window reaches the count."


def test_both_thresholds_are_needed():
    for window in ((0.9, 0.5), (0.6, 0.9)):
        assert segments([window] * 40 + [NO] * 30, P) == [], "HINT: confidence AND volume."
    assert segments([(0.7, 0.6)] * 40 + [NO] * 30, P), "HINT: a value equal to the threshold counts."


def test_one_bad_window_resets_the_start():
    machine = Debouncer(P)
    states = [machine.push(*w) for w in [YES] * 5 + [NO] + [YES] * 6]
    assert states[4:7] == ["STARTING", "QUIET", "STARTING"], "HINT: STARTING has no tolerance for a dip."
    assert states[-2:] == ["STARTING", "SPEAKING"], "HINT: the count starts again after a dip."


def test_one_speech_window_resets_the_stop():
    machine = Debouncer(P)
    states = [machine.push(*w) for w in [YES] * 6 + [NO] * 5 + [YES] + [NO] * 6]
    assert states[10:12] == ["STOPPING", "SPEAKING"], "HINT: STOPPING goes back to SPEAKING at once."
    assert states[-2:] == ["STOPPING", "QUIET"], "HINT: the stop count starts again."


def test_segment_times():
    (seg,) = segments([NO] * 3 + [YES] * 10 + [NO] * 9, P)
    assert (seg.start, seg.end) == (96, 416), "HINT: start and end describe the speech, not the decision."
    assert (seg.speaking_at, seg.quiet_at) == (288, 608), \
        "HINT: a decision exists at the end of the sixth window of its kind."


def test_dips_inside_speech_do_not_move_the_end():
    (seg,) = segments([YES] * 8 + [NO] * 3 + [YES] * 2 + [NO] * 8, P)
    assert seg.end == 13 * 32 and seg.quiet_at == 19 * 32, "HINT: end follows the last speech window."


@pytest.mark.parametrize("gap, seen", [(5, []), (6, [192]), (20, [640])])
def test_pauses_below_the_stop_debounce_are_invisible(gap, seen):
    windows = [YES] * 10 + [NO] * gap + [YES] * 10 + [NO] * 10
    assert pauses(segments(windows, P)) == seen, "HINT: a pause exists only if the state reached QUIET."
