import numpy as np
import pytest
from masking import expected_fraction, sample_mask, span_lengths, to_mask_prob, to_start_prob


def test_conventions():
    assert to_mask_prob(0.065, 10) == pytest.approx(0.65), "HINT: Lesson 3.3 gives the library value for wav2vec 2.0."
    assert to_mask_prob(0.08, 10) == pytest.approx(0.8), "HINT: HuBERT's released recipes set 0.80."
    assert to_start_prob(0.05, 10) == pytest.approx(0.005), "HINT: the fine-tuning default starts few spans."


@pytest.mark.parametrize("p, M, want", [(0.065, 10, 0.4894), (0.08, 10, 0.5656), (0.0065, 10, 0.0631),
                                        (0.01, 40, 0.3310), (0.065, 5, 0.2854), (0.05, 10, 0.4013)])
def test_expected_fraction(p, M, want):
    assert expected_fraction(p, M) == pytest.approx(want, abs=1e-4), \
        "HINT: p * M counts the overlap of two spans twice."


def test_mean_fraction_matches_the_formula_on_long_utterances():
    rng = np.random.default_rng(0)
    for p, M in ((0.065, 10), (0.08, 10), (0.065, 5)):
        got = np.mean([sample_mask(rng, 1000, to_mask_prob(p, M), M).mean() for _ in range(200)])
        assert abs(got - expected_fraction(p, M)) < 0.02, \
            f"HINT: p={p}, M={M}: realized {got:.3f}. Is the library value per frame or per span?"


def test_span_count_is_right_on_average_when_it_is_not_an_integer():
    # 0.05 * 60 / 10 = 0.3 spans per utterance; with at most one span there is no overlap.
    rng = np.random.default_rng(1)
    got = np.mean([sample_mask(rng, 60, 0.05, 10).sum() / 10 for _ in range(4000)])
    assert abs(got - 0.3) < 0.03, f"HINT: plain truncation would give 0, plain rounding also 0. Got {got:.3f}"


def test_starts_are_distinct_and_whole_spans_fit():
    rng = np.random.default_rng(2)
    for _ in range(300):
        assert sample_mask(rng, 30, 1.0, 1).sum() == 30, \
            "HINT: 30 spans of length 1 on 30 frames cover everything only if no start repeats and all can be drawn."
        runs = span_lengths(sample_mask(rng, 40, 0.5, 10))
        assert min(runs) >= 10, f"HINT: a span was cut at the end of the utterance: {runs}"


def test_last_frame_can_be_masked():
    rng = np.random.default_rng(3)
    assert any(sample_mask(rng, 20, 0.5, 10)[-1] for _ in range(500)), "HINT: the last start is T - M, included."


def test_short_and_saturated_utterances():
    rng = np.random.default_rng(4)
    short = sample_mask(rng, 7, 0.65, 10)
    assert short.dtype == bool and short.shape == (7,) and not short.any(), "HINT: no span of 10 fits in 7 frames."
    assert sample_mask(rng, 12, 9.0, 10).all(), "HINT: cap the number of spans at the possible starts."


def test_mask_is_replayable():
    a, b = (sample_mask(np.random.default_rng(5), 200, 0.65, 10) for _ in range(2))
    assert (a == b).all(), "HINT: use only the generator you were given."


def test_span_lengths():
    assert span_lengths(np.array([1, 1, 0, 1, 0, 0, 1, 1, 1], dtype=bool)) == [2, 1, 3], \
        "HINT: runs at both edges count too."
    assert span_lengths(np.zeros(5, dtype=bool)) == [], "HINT: no masked frame means no run."
