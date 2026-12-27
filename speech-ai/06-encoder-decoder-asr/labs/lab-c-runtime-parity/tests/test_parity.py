"""Configuration alignment and output comparison."""
from dataclasses import fields, replace

import pytest

from parity import IDENTITY, active_guards, align, disagreement, first_divergence, one_at_a_time
from runtimes import RUNTIMES, run
from toy_longform import make_recording

REF, SEQ, BATCH, TF = (RUNTIMES[k] for k in ("openai", "faster sequential", "faster batched", "transformers"))


def differing(a, b):
    return {f.name for f in fields(a) if getattr(a, f.name) != getattr(b, f.name)}


def test_active_guards():
    assert active_guards(REF) == {"fallback", "skip"} and active_guards(TF) == set()
    assert active_guards(BATCH) == {"fallback", "skip", "vad"}
    copied = replace(TF, ratio_threshold=2.4, logprob_threshold=-1.0, no_speech_threshold=0.6)
    assert active_guards(copied) == {"skip"}, "HINT: Incident 06.1. What does a failed check trigger, and with what?"
    assert active_guards(replace(copied, temperatures=REF.temperatures)) == {"fallback", "skip"}
    assert active_guards(replace(REF, ratio_threshold=None, logprob_threshold=None)) == {"skip"}
    assert "vad" in active_guards(replace(REF, vad_onset=0.0)), "HINT: 0.0 is a setting, None is off."


@pytest.mark.parametrize("c", [SEQ, BATCH, TF])
def test_align_copies_settings_and_keeps_identity(c):
    a = align(c, REF, 1.35)
    assert all(getattr(a, k) == getattr(c, k) for k in IDENTITY), "HINT: you cannot configure a runtime into another."
    left = differing(a, REF) - set(IDENTITY)
    assert left == ({"ratio_threshold"} if c is TF else set()), "HINT: which parameter means something else there?"
    assert a.ratio_threshold == (1.35 if c is TF else 2.4)


def test_align_keeps_a_disabled_guard_disabled():
    off = replace(REF, ratio_threshold=None)
    assert align(TF, off, 1.35).ratio_threshold is None, "HINT: None means off in every unit."


def test_one_at_a_time():
    target = align(BATCH, REF, 1.35)
    steps = one_at_a_time(BATCH, target)
    assert set(steps) == {"beam", "condition_on_previous_text", "vad_onset", "timestamps"}, \
        "HINT: one entry per setting that differs."
    for name, c in steps.items():
        assert differing(c, BATCH) == {name}, "HINT: each variant changes one field of the start configuration."
        assert getattr(c, name) == getattr(target, name)
    assert one_at_a_time(REF, REF) == {}


def test_disagreement():
    a, b = "a b c d".split(), "a x c".split()
    assert disagreement(a, b) == disagreement(b, a) == 0.5, "HINT: symmetric. Divide by the longer side."
    assert disagreement([], []) == 0 and disagreement(a, []) == 1 and disagreement(a, a) == 0


def test_first_divergence():
    a = [(0.0, 1.0, ["a"]), (5.0, 6.0, ["b"]), (9.0, 9.5, ["c"])]
    assert first_divergence(a, [(0.3, 1.0, ["a"]), (5.0, 6.0, ["b"]), (9.0, 9.5, ["c"])]) is None, \
        "HINT: a shifted time alone is not a different transcript."
    assert first_divergence(a, [a[0], (4.0, 4.5, ["x"]), *a[1:]]) == 4.0, "HINT: an inserted segment starts at 4.0."
    assert first_divergence(a, a[:2]) == first_divergence(a[:2], a) == 9.0, "HINT: one output just stops."
    assert first_divergence([], []) is None


def test_the_reference_agrees_with_itself_only_without_numeric_differences():
    """Needs a finished Lab B."""
    rec = make_recording(3, minutes=5)
    assert run(align(SEQ, REF, 1.35), rec)[0] != [] and run(REF, rec)[0] == run(REF, rec)[0]
    same = replace(align(SEQ, REF, 1.35), jitter=0)
    assert run(same, rec)[0] == run(REF, rec)[0], "HINT: aligned and without jitter nothing is left to differ."
