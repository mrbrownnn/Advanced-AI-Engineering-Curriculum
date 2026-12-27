import itertools
import math

import numpy as np
import pytest

from align import Span, fit_offset, forced_align, group_words, merge_spans, spike_words, summarize, to_seconds


def collapse(path):
    return [k for k, _ in itertools.groupby(path) if k]


def random_lp(t, k, seed):
    x = np.random.default_rng(seed).normal(size=(t, k)) * 2
    return x - np.logaddexp.reduce(x, axis=1, keepdims=True)


@pytest.mark.parametrize("target", [[1, 2], [1, 1], [2, 1, 1], [], [2]])
def test_best_path_equals_enumeration(target):
    for seed in range(4):
        lp = random_lp(6, 3, seed)
        best = max((sum(lp[t, c] for t, c in enumerate(p)), p) for p in itertools.product(range(3), repeat=6)
                   if collapse(p) == target)
        path, score = forced_align(lp, target)
        assert collapse(path) == target, f"HINT: the path {list(path)} does not spell {target}. Check skips and the last state."
        assert math.isclose(score, best[0]) and tuple(path) == best[1], f"HINT: {list(path)} scores {score}; {best} is better."


def test_alignment_rejects_what_it_cannot_align():
    with pytest.raises(ValueError):
        forced_align(random_lp(2, 3, 0), [1, 1])
    with pytest.raises(ValueError):
        forced_align(random_lp(5, 3, 0), [1, 0])
    with pytest.raises(ValueError):
        forced_align(random_lp(5, 3, 0), [1, 2], blank=2)
    path, _ = forced_align(random_lp(5, 3, 0), [0, 1], blank=2)
    assert [k for k, _ in itertools.groupby(path) if k != 2] == [0, 1], "HINT: 0 is an ordinary label when blank is 2."


def test_lesson_worked_example():
    spans = merge_spans([0, 0, 8, 8, 0, 9, 0, 0])
    assert spans == [Span(8, 2, 4), Span(9, 5, 6)], "HINT: Lesson 5.7: h = frames 2-3, i = frame 5."
    words = group_words(spans, {8})
    assert words == [(2, 6)]
    for sub, want in ((8, (0.16, 0.48)), (4, (0.08, 0.24))):
        assert np.allclose(to_seconds(words, 0.01, sub), [want]), "HINT: the end is the END of frame 5."


def test_spans_and_words():
    assert merge_spans([3, 3, 0, 3]) == [Span(3, 0, 2), Span(3, 3, 4)], "HINT: a blank separates two equal labels."
    path = [2, 0, 3, 5, 5, 0, 0, 3, 5, 0]
    assert group_words(merge_spans(path), {5}) == [(0, 3), (3, 8), (8, 9)], "HINT: a word lasts until the next word start."
    assert group_words(merge_spans([5, 0, 5]), {5}) == [(0, 1), (2, 3)], "HINT: the same word twice is two words."
    assert group_words([], {1}) == []


def test_spikes_are_positions():
    lp = np.full((8, 10), -5.0)
    lp[np.arange(8), [0, 0, 8, 8, 0, 9, 0, 0]] = 0
    assert spike_words(lp, {8}) == [(2, 5)], "HINT: non-blank frames are 2, 3, 5. Report the first and the last."


def test_summary():
    errors = [[0.01] * 30, [0.05], [], [-0.03]]
    s = summarize(errors, tolerance=0.03)
    assert s["n_words"] == 32 and math.isclose(s["median"], 0.01), "HINT: signed errors, pooled over words."
    assert math.isclose(s["mae"], (0.3 + 0.05 + 0.03) / 32) and math.isclose(s["within_tolerance"], 31 / 32)
    low, high = s["median_ci95"]
    assert low < 0 and high >= 0.05 - 1e-9, \
        f"HINT: interval ({low}, {high}). One long utterance is one independent observation, not thirty."


def test_offset_sign():
    late = np.array([0.03, 0.05, 0.04])
    assert math.isclose(fit_offset(late), -0.04), "HINT: late words must be moved earlier."
    assert abs(np.median(late + fit_offset(late))) < 1e-12
