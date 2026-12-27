import pytest
from controller import BargeInConfig, BargeInController


def play(config, speech_frames, words=lambda i: 0, total=200):
    """Feed 20 ms frames; speech_frames is a set of frame indices. Returns {frame: actions}."""
    c = BargeInController(config)
    c.reply_started()
    out = {}
    for i in range(total):
        actions = c.push((i + 1) * 20, i in speech_frames, words(i))
        if actions:
            out[i] = actions
    return out


def test_minimum_duration_counts_the_first_frame():
    assert play(BargeInConfig(200), set(range(10, 19))) == {}, "HINT: nine frames are 180 ms."
    assert 19 in play(BargeInConfig(200), set(range(10, 20))), "HINT: ten frames are 200 ms: stop on the tenth."


def test_a_gap_restarts_the_run():
    frames = set(range(10, 19)) | set(range(20, 29))
    assert play(BargeInConfig(200), frames) == {}, "HINT: a run is unbroken speech frames."


def test_wordless_sound_is_a_false_interruption():
    out = play(BargeInConfig(200), set(range(10, 25)))
    assert out == {19: ["pause"], 124: ["resume"]}, \
        "HINT: speech last seen in frame 24, then 2,000 ms of silence. Nothing is cancelled for a cough."


def test_words_make_it_real():
    out = play(BargeInConfig(200), set(range(10, 60)), lambda i: int(i >= 26))
    assert out == {19: ["pause"], 26: ["cancel", "truncate"]}, \
        "HINT: pause early, but cancel the streams only when a word arrives."


def test_word_guard_delays_the_stop():
    out = play(BargeInConfig(200, min_words=2), set(range(10, 60)), lambda i: (i - 10) // 15)
    assert out == {40: ["pause"], 41: ["cancel", "truncate"]}, "HINT: both guards must be met before the pause."


def test_without_resume_the_stop_is_final():
    out = play(BargeInConfig(200, resume=False), set(range(10, 25)))
    assert out == {19: ["pause", "cancel", "truncate"]}, "HINT: nobody will resume, so cancel now."


def test_a_resumed_reply_can_be_interrupted_again():
    out = play(BargeInConfig(200), set(range(10, 25)) | set(range(150, 190)), lambda i: int(i >= 166))
    assert out == {19: ["pause"], 124: ["resume"], 159: ["pause"], 166: ["cancel", "truncate"]}, \
        "HINT: after a resume, the next run starts from zero."


def test_speech_right_after_a_resume_needs_a_full_run():
    out = play(BargeInConfig(200), set(range(10, 25)) | set(range(125, 160)))
    assert out[124] == ["resume"] and out[134] == ["pause"] and 125 not in out, \
        "HINT: the run that caused the first pause is over. Forget when it began."


def test_nothing_happens_while_listening():
    c = BargeInController(BargeInConfig())
    assert all(c.push(20 * i, True, 3) == [] for i in range(50)), "HINT: there is no reply to stop."


def test_long_noise_does_not_time_out_while_it_lasts():
    out = play(BargeInConfig(200, false_timeout_ms=400), set(range(10, 80)))
    assert out == {19: ["pause"], 99: ["resume"]}, "HINT: the timeout counts from the last speech frame."


@pytest.mark.parametrize("finish", [True, False])
def test_reply_boundaries_reset_the_run(finish):
    c = BargeInController(BargeInConfig(200))
    c.reply_started()
    for i in range(6):
        c.push(20 * (i + 1), True, 0)
    if finish:
        c.reply_finished()
    c.reply_started()
    assert all(c.push(1000 + 20 * i, True, 0) == [] for i in range(1, 10)), "HINT: a new reply starts a new run."
