import pathlib
import sys

import numpy as np
import pytest

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / "starter"))   # toy.py is provided there
from decoder import Run, attention_weights, decode, gate_fires
from monitor import (attended_positions, cap_seconds, classify, diagonality, length_alarm, length_band,
                     missing_frames, precision_recall)
from toy import Config, make_sentence


def path_alignment(path, length):
    a = np.zeros((len(path), length))
    a[np.arange(len(path)), path] = 1
    return a


def test_cap_arithmetic():
    assert cap_seconds(1000) == pytest.approx(11.61, abs=0.001), "HINT: Lesson 8.2 worked example."
    assert missing_frames(15, 1000) == 292 and missing_frames(6, 1000) == 0, "HINT: 1292 frames needed, 1000 allowed."


def test_attention_is_a_stable_softmax():
    mem = np.eye(3)
    a = attention_weights(np.array([1.0, 0, 0]), mem, np.array([0.0, 1.0, 0.0]), 2.0, 3.0)
    assert a == pytest.approx(np.exp([2, 3, 0]) / np.exp([2, 3, 0]).sum()), "HINT: add the two terms, then softmax."
    big = attention_weights(np.array([1.0, 0, 0]), mem, np.zeros(3), 5000.0, 0.0)
    assert np.isfinite(big).all() and big[0] == pytest.approx(1), "HINT: exp(5000) overflows."


def test_gate_rule_is_strict():
    assert not gate_fires(0.0, 0.5) and gate_fires(1e-6, 0.5), "HINT: strictly above the threshold."
    assert gate_fires(2.0, 0.5) and not gate_fires(2.0, 0.9), "HINT: sigmoid(2) = 0.88."


def test_short_plain_sentences_work_and_replay():
    s = make_sentence(2.0, "plain", 1)
    a, b, c = decode(s, Config(), 3), decode(s, Config(), 3), decode(s, Config(), 4)
    assert a.frames == b.frames and np.array_equal(a.alignment, b.alignment), "HINT: one generator, one seed."
    assert not np.array_equal(a.alignment[:20], c.alignment[:20]), "HINT: dropout stays on at inference."
    assert not a.capped and a.alignment.shape == (a.frames, len(s.symbols))
    assert a.alignment.sum(1) == pytest.approx(1), "HINT: each row is one softmax."
    assert 0.7 < a.frames / s.durations.sum() < 1.4, \
        "HINT: length far from natural speech. Is the location score computed from past weights only?"


def test_cap_is_a_hard_limit():
    s = make_sentence(5.0, "plain", 2)
    full = decode(s, Config(), 0)
    assert not full.capped
    cut = decode(s, Config(max_decoder_steps=50), 0)
    assert cut.frames == 50 and cut.capped, "HINT: the loop ends with exactly max_decoder_steps frames."
    assert np.array_equal(cut.alignment, full.alignment[:50]), "HINT: the cap must not change earlier frames."
    edge = decode(s, Config(max_decoder_steps=full.frames), 0)
    assert edge.frames == full.frames and not edge.capped, \
        "HINT: the gate fired on the last allowed frame. frames == cap is not proof of a cap hit."


def test_first_step_starts_at_the_first_symbol():
    s = make_sentence(3.0, "plain", 5)
    assert decode(s, Config(dropout=0.0), 0).alignment[0].argmax() == 0, "HINT: check context before step 1."


def test_attended_positions():
    assert attended_positions(path_alignment([0, 0, 1, 1, 1, 2, 2], 3)) == [0, 1, 2]
    assert attended_positions(path_alignment([3, 3, 4, 3, 3], 5)) == [3], "HINT: merge after you drop short runs."
    assert attended_positions(path_alignment([0, 0, 1, 1, 0, 0], 2)) == [0, 1, 0], "HINT: keep the order of visits."


def test_diagonality():
    n = 40
    assert diagonality(path_alignment(np.repeat(np.arange(n), 5), n)) == pytest.approx(1), "HINT: clean diagonal."
    stuck = diagonality(path_alignment([0] * 100, n))
    assert stuck == pytest.approx(0.16, abs=0.011), "HINT: only the first frames of a stuck decoder are near it."
    assert diagonality(np.full((50, n), 1 / n)) == pytest.approx(0.28, abs=0.03), "HINT: divide by frames."


def test_classify_separates_the_two_cap_hits():
    ok = np.repeat(np.arange(10), 3)
    label = lambda p, capped: classify(Run(len(p), capped, path_alignment(p, 10)))
    assert label(ok, False) == "ok"
    assert label(ok[:20], True) == "truncated", "HINT: the text was not finished."
    assert label(np.r_[ok, [9] * 50], True) == "babble", "HINT: the text was finished and the loop went on."
    assert label(np.repeat([0, 1, 5, 6, 7, 8, 9], 3), False) == "skip", "HINT: positions 2-4 were never spoken."
    assert label(np.r_[ok[:15], ok[6:]], False) == "repeat", "HINT: everything was covered, some of it twice."


def test_length_detector():
    band = length_band(np.linspace(6, 8, 101))
    assert band == pytest.approx((6.02, 7.98)), "HINT: 1% and 99% quantiles."
    assert not length_alarm(700, 100, False, band) and length_alarm(700, 100, True, band), "HINT: a cap hit always alarms."
    assert length_alarm(500, 100, False, band) and length_alarm(900, 100, False, band), "HINT: two sides."
    assert precision_recall([1, 1, 0, 0], [1, 0, 1, 1]) == pytest.approx((1 / 2, 1 / 3)), "HINT: alarms, then faults."
    assert precision_recall([0, 0], [0, 0]) == (None, None)
