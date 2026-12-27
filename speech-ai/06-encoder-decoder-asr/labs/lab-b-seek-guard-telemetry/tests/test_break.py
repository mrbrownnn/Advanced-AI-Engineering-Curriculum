"""BREAK: bugged_transcribe.py uses your guards and your seek rule. Audit its log.

It runs, its transcripts look normal, and one of its decisions is wrong. Fix it in place.
"""
from bugged_transcribe import Options, transcribe
from guards import Thresholds
from toy_longform import WINDOW_FRAMES, Assume, make_recording

STRESS = Assume(loop_beam=0.95)          # makes every branch of the loop run
HINT = ("HINT: Lesson 6.6 lists four decisions. The first three show in one log row. "
        "Which one shows only when you read two rows together?")


def logs(assume, **kw):
    return [transcribe(make_recording(500 + i, minutes=10), Options(assume=assume, **kw)) for i in range(8)]


def test_seek_accounts_for_every_frame():
    for _, log in logs(Assume()):
        for a, b in zip(log, log[1:]):
            assert b["seek"] == a["seek"] + a["advance"], "HINT: check cut_window first."
            assert a["overlap"] == (WINDOW_FRAMES - a["advance"]) / 100


def test_every_decision_is_consistent_with_the_lesson():
    hot = cool = 0
    for _, log in logs(STRESS):
        kept = [r for r in log if not r["skipped"]]
        for a, b in zip(kept, kept[1:]):
            if a["temperature"] > 0.5:
                hot += 1
                assert b["prompt_tokens"] == 0, f"window at frame {b['seek']}: {HINT}"
            elif a["segments"]:
                cool += 1
                assert b["prompt_tokens"] > 0, f"window at frame {b['seek']}: {HINT}"
    assert hot > 5 and cool > 5


def test_text_kept_at_low_temperature_still_reaches_the_next_window():
    for _, log in logs(Assume()):
        kept, words = [r for r in log if not r["skipped"]], 0
        for a, b in zip(kept, kept[1:]):
            words = words + sum(len(s[2]) for s in a["segments"]) if a["temperature"] <= 0.5 else 0
            assert b["prompt_tokens"] == min(words, 223), "HINT: the fix must not empty the prompt after good windows."


def test_context_off_and_guards_off():
    for _, log in logs(STRESS, condition_on_previous_text=False, thresholds=Thresholds(None, None, None)):
        assert all(r["prompt_tokens"] == 0 and r["attempts"] == 1 and not r["skipped"] for r in log)
