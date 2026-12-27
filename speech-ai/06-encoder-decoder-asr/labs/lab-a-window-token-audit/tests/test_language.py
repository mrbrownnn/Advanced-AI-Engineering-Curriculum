"""Masked language detection, policies, and one end-to-end check on the toy recognizer."""
import numpy as np
import pytest

from geometry import pad_or_trim
from language import choose_languages, detect_language
from tokens import build_table
from toy_checkpoint import ToyCheckpoint, log_mel, language_codes, make_file


def logits(table, background=-12.0, **z):
    v = np.full(table.vocab, background)
    for code, i in table.languages.items():
        v[i] = z.get(code, -30.0)
    v[table.nospeech] = z.get("nospeech", background)
    return v


def test_worked_probabilities():
    t = build_table(language_codes(99))
    lang, p, _ = detect_language(logits(t, en=4.0, x01=3.0, x02=2.5), t)
    assert lang == "en" and p == pytest.approx(0.629, abs=5e-4), "HINT: Lesson 6.3, worked example."
    lang, p, _ = detect_language(logits(t, en=4.0, x01=3.0, x02=4.0), t)
    assert lang == "en" and p == pytest.approx(0.422, abs=5e-4), "HINT: a tie goes to the lowest id."


def test_mask_hides_a_silent_window():
    t = build_table(language_codes(100))
    speech = detect_language(logits(t, en=4.0, x01=3.0), t)
    silent = detect_language(logits(t, en=4.0, x01=3.0, nospeech=14.0), t)
    assert silent[0] == speech[0]
    assert silent[1] == pytest.approx(speech[1]), "HINT: tokens outside the language set must not matter here."
    assert speech[2] > 0.9 and silent[2] < 0.001, "HINT: the third value uses the full vocabulary."


def test_large_logits_do_not_overflow():
    t = build_table(language_codes(99))
    _, p, mass = detect_language(logits(t, en=2000.0, x01=1999.0), t)
    assert p == pytest.approx(1 / (1 + np.exp(-1))) and mass == pytest.approx(1.0), "HINT: subtract the maximum."


def test_policies():
    t = build_table(language_codes(99))
    windows = [logits(t, en=5.0), logits(t, x02=5.0), logits(t, x01=5.0)]
    assert choose_languages(windows, t, "once") == ["en"] * 3, "HINT: Lesson 6.3, detect-once."
    assert choose_languages(windows, t, "per_window") == ["en", "x02", "x01"]
    assert choose_languages(windows, t, "forced", "x01") == ["x01"] * 3
    for policy, forced in (("forced", None), ("forced", "x99"), ("auto", None)):
        with pytest.raises(ValueError):
            choose_languages(windows, t, policy, forced)


def test_detects_synthetic_languages_from_audio():
    model = ToyCheckpoint(80, 99)
    t = build_table(model.languages)
    for lang in ("en", "x01", "x02"):
        audio, words = make_file([(lang, 8)], seed=3)
        mel = log_mel(pad_or_trim(audio), 80)
        assert detect_language(model.first_step(mel, t), t)[0] == lang
        assert model.transcribe(mel, lang) == [w for _, w in words], "HINT: check pad_or_trim."
