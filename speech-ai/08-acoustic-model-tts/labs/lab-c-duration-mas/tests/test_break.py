"""BREAK: starter/bugged_aligner.py runs and logs sane averages, and its training targets are wrong.

Needs your mas(). Find the fault by measurement and fix it in place.
"""
import numpy as np

from bugged_aligner import align_batch
from mas import mas

HINT = "HINT: Lesson 8.4 names two things every valid alignment satisfies. Then ask what an utterance's result may depend on."


def batch(seed=0):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(n, t)) - 3 for n, t in [(3, 9), (5, 20), (2, 6), (5, 5)]]


def test_batched_targets_match_the_single_utterance_search():
    for seed in range(5):
        data = batch(seed)
        for b, (m, d) in enumerate(zip(data, align_batch(data))):
            assert list(d) == list(mas(m)[1]), f"batch {seed}, utterance {b} of shape {m.shape}: got {list(d)}. {HINT}"


def test_result_does_not_depend_on_neighbours():
    data = batch(9)
    alone = [align_batch([m])[0] for m in data]
    for order in ([0, 1, 2, 3], [2, 0], [3, 2]):
        got = align_batch([data[i] for i in order])
        assert all(list(g) == list(alone[i]) for g, i in zip(got, order)), HINT
