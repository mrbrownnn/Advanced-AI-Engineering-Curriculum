import pathlib
import sys

import numpy as np
import pytest
from hypothesis import given, strategies as st

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / "starter"))   # speech_world.py is provided there
from length_rule import byte_rule, count_syllables, frames, slice_name, syllable_rule
from speech_world import SHORT, WORDS, Assumptions, make_text, natural_seconds

R40 = "a" * 40


def test_lesson_numbers():
    assert frames(5) == 468 and frames(6) == 562, "HINT: truncate."
    t = byte_rule(468, R40, "b" * 80)
    assert (t.generated, t.total, t.local_speed) == (936, 1404, 1.0), "HINT: Lesson 8.7 worked example."
    assert byte_rule(468, R40, "b" * 80, speed=0.5).generated == 1872, "HINT: half the speed, twice the frames."
    t = byte_rule(468, R40, "Yes.")
    assert t.generated == 156 and t.local_speed == pytest.approx(0.3), "HINT: 4 bytes is under 10."
    assert byte_rule(468, R40, "Yes.", short_override=False).generated == 46, "HINT: 11.7 * 4, truncated."


def test_length_is_counted_in_bytes():
    t = byte_rule(562, "a" * 30, "好" * 12)
    assert t.gen_bytes == 36 and t.generated == 674, "HINT: 12 characters are 36 bytes in UTF-8."
    assert byte_rule(468, R40, "没问题").local_speed == pytest.approx(0.3), "HINT: 9 bytes is still under 10."
    assert byte_rule(468, R40, "b" * 10).local_speed == 1.0, "HINT: strictly under 10."


def test_speed_and_override_multiply():
    assert byte_rule(468, R40, "Yes.", speed=2.0).local_speed == pytest.approx(0.6), \
        "HINT: at the pinned commit the caller's speed still counts."
    assert byte_rule(468, R40, "Yes.", speed=2.0).generated == 78


def test_fixed_length_and_floor():
    assert byte_rule(468, R40, "Yes.", fix_seconds=6.0).total == 562, "HINT: the fixed length includes the prompt."
    assert byte_rule(468, R40, "Yes.", fix_seconds=1.0).total == 469, "HINT: never shorter than the prompt plus one frame."
    t = byte_rule(20, "a" * 100, "b" * 50, fix_seconds=0.1)
    assert t.total == 151 and t.generated == 131, "HINT: never shorter than the text plus one frame."
    assert byte_rule(20, "好" * 100, "b" * 50, fix_seconds=0.1).total == 151, "HINT: this floor counts characters."


def test_syllable_counter():
    for word, n in {**WORDS, "table": 2, "OK.": 1}.items():
        if word not in ("evening",):
            assert count_syllables(word) == n, f"HINT: {word!r}: walk through the contract letter by letter."
    assert count_syllables("好的。") == 2 and count_syllables("OK 好的") == 3, "HINT: punctuation has no syllables."
    assert count_syllables("...") == 0


@given(st.integers(1, 60), st.integers(5, 40), st.floats(0.7, 1.4), st.sampled_from(["en", "zh"]),
       st.sampled_from(["en", "zh"]))
def test_syllable_rule_recovers_natural_length(n_gen, n_ref, tempo, a, b):
    """With the right constants and the right counts the rule must be exact."""
    w, make = Assumptions(), {"zh": lambda n: "好" * n, "en": lambda n: " ".join(["ships"] * n)}
    ref = natural_seconds(n_ref, a, tempo, w)
    got = syllable_rule(ref, make[a](n_ref), make[b](n_gen), a, b,
                        {"en": w.seconds_per_syllable_en, "zh": w.seconds_per_syllable_zh})
    want = natural_seconds(n_gen, b, tempo, w) * 24000 / 256
    assert abs(got - want) <= 1 + 1e-6, "HINT: estimate the tempo from the prompt in the prompt's own language."


def test_syllable_rule_needs_speech():
    with pytest.raises(ValueError):
        syllable_rule(0.1, "Yes.", "No.", "en", "en", {"en": 0.2})


def test_slices():
    assert slice_name(9, "en", "zh") == "under 10 bytes" and slice_name(10, "en", "zh") == "cross-script", \
        "HINT: the short slice comes first."
    assert slice_name(30, "zh", "zh") == "same script"


def test_provided_texts_are_consistent():
    rng = np.random.default_rng(0)
    text, n = make_text("zh", 7, rng)
    assert count_syllables(text) == n == 7
    assert all(len(t.encode()) < 10 for lang in SHORT.values() for t in lang), "HINT: these texts trigger the override."
