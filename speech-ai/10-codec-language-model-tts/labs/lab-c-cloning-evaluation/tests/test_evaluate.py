"""Evaluation functions, checked on README numbers and on cases with a known answer."""
import numpy as np
import pytest

from evaluate import (Protocol, Report, corpus_wer, cosine, edit_distance, normalise, paired_interval,
                      protocol_mismatch, segment_similarity)

PAPER = Protocol("WavLM-TDNN", "HuBERT-Large CTC", "3 s, other utterance", "prompt", "LibriSpeech test-clean 4-10 s")
HPAIR = "HINT: one draw of speakers, used for both arms."


@pytest.mark.parametrize("sim, wer, truth_sim, truth_wer, rho, delta", [
    (0.580, 5.9, 0.754, 2.2, 0.769, 3.7), (0.337, 7.7, 0.754, 2.2, 0.447, 5.5),
    (0.61, 3.0, 0.72, 1.9, 0.847, 1.1), (0.643, 1.5, 0.779, 1.6, 0.825, -0.1)])
def test_worked_normalisation(sim, wer, truth_sim, truth_wer, rho, delta):
    got = normalise(Report("x", PAPER, sim, wer, truth_sim, truth_wer))
    assert got == (pytest.approx(rho, abs=5e-4), pytest.approx(delta)), "HINT: ratio for SIM, difference for WER."


def test_missing_ground_truth_is_refused():
    with pytest.raises(ValueError):
        normalise(Report("x", PAPER, 0.6, 3.0))
    with pytest.raises(ValueError):
        normalise(Report("x", PAPER, 0.6, 3.0, truth_sim=0.7))
    assert normalise(Report("x", PAPER, 0.6, 3.0, 0.8, 0.0)) == (pytest.approx(0.75), 3.0), \
        "HINT: a ground-truth WER of 0 is a value, not a missing row."


def test_protocol_mismatch_names_the_fields():
    other = Protocol("another SV", "HuBERT-Large CTC", "3 s, other utterance", "enrolment", PAPER.test_set)
    a, b = Report("a", PAPER, 0.6, 3), Report("b", other, 0.7, 3)
    assert protocol_mismatch(a, a) == [] and protocol_mismatch(a, Report("c", PAPER, 0.1, 9)) == []
    assert protocol_mismatch(a, b) == ["sv_model", "similarity_to"], "HINT: all fields of Protocol, in order."


def test_cosine():
    assert cosine([1, 0], [2, 0]) == pytest.approx(1) and cosine([1, 0], [0, 3]) == pytest.approx(0)
    assert cosine([1, 1], [-2, -2]) == pytest.approx(-1)


def test_segments():
    x = np.arange(2400)[:, None] * np.ones((1, 2))
    seen = []

    def embed(piece):
        seen.append((int(piece[0, 0]), len(piece)))
        return np.array([1.0, piece[0, 0] / 1000])

    got = segment_similarity(x[:2300], np.array([1.0, 0.0]), embed, 500, 400)
    assert seen == [(0, 500), (500, 500), (1000, 500), (1500, 800)], \
        "HINT: 300 frames are too short to stand alone. Do not drop them either."
    assert got[0] == pytest.approx(1) and got[2] == pytest.approx(1 / np.sqrt(2))
    for length, want in ((2400, [500, 500, 500, 500, 400]), (1000, [500, 500]), (120, [120]), (700, [700])):
        seen.clear()
        segment_similarity(x[:length], np.ones(2), embed, 500, 400)
        assert [n for _, n in seen] == want, f"{length} frames. HINT: list the cut points first."


def test_edit_distance_and_corpus_wer():
    assert edit_distance([1, 2, 3], [1, 2, 3]) == 0 and edit_distance([1, 2, 3], []) == 3
    assert edit_distance([1, 2, 3, 4], [1, 9, 4]) == 2 and edit_distance([1], [2, 1, 3]) == 2
    assert corpus_wer([(1, 2), (0, 98)]) == pytest.approx(1.0), \
        "HINT: total errors over total words. A mean of rates gives 25%."


def test_interval_pairs_the_arms():
    rng = np.random.default_rng(0)
    level = rng.normal(0, 5, 12)        # speakers differ a lot; the effect is +1 for everyone
    b = {s: [level[s] + v for v in rng.normal(0, 0.1, 4)] for s in range(12)}
    a = {s: [v + 1 for v in b[s]] for s in range(12)}
    point, low, high = paired_interval(np.mean, a, b)
    assert point == pytest.approx(1) and high - low < 0.01, f"width {high - low:.2f}. {HPAIR}"


def test_interval_resamples_speakers():
    rng = np.random.default_rng(1)
    effect = rng.normal(0, 1, 10)       # the effect differs per speaker, 50 utterances repeat it
    b = {s: [0.0] * 50 for s in range(10)}
    a = {s: [effect[s]] * 50 for s in range(10)}
    _, low, high = paired_interval(np.mean, a, b)
    assert high - low > 0.6, f"width {high - low:.2f}. HINT: 50 utterances of one speaker are not 50 samples."


def test_interval_takes_pooled_statistics():
    a = {s: [(s % 3, 10), (1, 90)] for s in range(9)}
    b = {s: [(0, 10), (0, 90)] for s in range(9)}
    point, low, high = paired_interval(corpus_wer, a, b)
    assert point == pytest.approx(2.0) and low < point < high, \
        "HINT: collect all utterances of the drawn speakers, then call the statistic once per arm."
    with pytest.raises(ValueError):
        paired_interval(corpus_wer, a, {s: b[s] for s in range(8)})
    assert paired_interval(corpus_wer, a, b) == (point, low, high), "HINT: seeded, so the same every time."
