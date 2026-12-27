"""BREAK: starter/bugged_beam.py decodes, ranks and fuses. Its numbers are not all right.

Needs your fused_score. Measure the search on small inputs, find the cause, fix it in place.
"""
import itertools
import math
from collections import defaultdict

import numpy as np

from bugged_beam import prefix_beam_search

HINT = ("HINT: with a beam wide enough to keep everything, the second number of each row is an exact "
        "probability. Compare it with your log_likelihood, one labelling at a time, and look at what "
        "the wrong labellings have in common.")


def exact(lp):
    """Probability of every labelling, by listing every path."""
    out = defaultdict(float)
    for path in itertools.product(range(lp.shape[1]), repeat=len(lp)):
        label = tuple(k for k, _ in itertools.groupby(path) if k)
        out[label] += math.exp(sum(lp[t, c] for t, c in enumerate(path)))
    return out


def test_unpruned_search_is_exact():
    for seed in range(3):
        x = np.random.default_rng(seed).normal(size=(5, 3))
        lp = x - np.logaddexp.reduce(x, axis=1, keepdims=True)
        want = exact(lp)
        got = {p: math.exp(m) for p, m, _ in prefix_beam_search(lp, beam=10_000)}
        wrong = [p for p in want if not math.isclose(got.get(p, 0.0), want[p], rel_tol=1e-9)]
        assert not wrong, f"{len(wrong)} of {len(want)} labellings have a wrong probability. {HINT}"


def test_beam_beats_best_path_on_the_lesson_example():
    best = prefix_beam_search(np.log([[.6, .4], [.6, .4]]), beam=4)[0]
    assert best[0] == (1,) and math.isclose(math.exp(best[1]), 0.64), \
        "HINT: 'a' collects three paths (Lesson 5.2). A repair must keep merging them."
