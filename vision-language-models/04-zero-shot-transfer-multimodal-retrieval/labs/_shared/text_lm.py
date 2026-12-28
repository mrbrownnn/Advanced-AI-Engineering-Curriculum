"""A text-only baseline: a bigram language model of the training captions. Not part of any exercise.

It never sees an image. If it picks the right caption, the probe can be solved from text alone.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from toy_world import VOCAB, training_scene


class BigramLM:
    def __init__(self, texts, add: float = 0.1):
        self.pairs, self.left, self.add = Counter(), Counter(), add
        for t in texts:
            w = ["<s>", *t.split(), "</s>"]
            self.pairs.update(zip(w, w[1:]))
            self.left.update(w[:-1])

    def score(self, texts) -> np.ndarray:
        """Total log-probability of each text, natural log. Longer texts usually score lower."""
        v = len(VOCAB)
        out = []
        for t in texts:
            w = ["<s>", *t.split(), "</s>"]
            out.append(sum(math.log((self.pairs[p] + self.add) / (self.left[p[0]] + self.add * v))
                           for p in zip(w, w[1:])))
        return np.array(out)


def caption_lm(n: int = 20000, seed: int = 9) -> BigramLM:
    """A model of fresh captions from the distribution the encoders were trained on."""
    rng = np.random.default_rng(seed)
    return BigramLM([training_scene(rng)[1](rng) for _ in range(n)])
