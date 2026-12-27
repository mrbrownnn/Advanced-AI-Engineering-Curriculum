"""Lab A data: text, a bigram word LM, and synthetic CTC posteriors. Not part of any exercise.

There is no audio and no trained network here. Posteriors are drawn directly: the true path
gets a fixed logit margin and every logit gets Gaussian noise. Words are built from few
letters on purpose, so that a wrong letter or a wrong space often makes another word.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

SYMBOLS = ["_", " ", "a", "e", "m", "n"]          # blank is index 0, the word separator is index 1
BLANK, SPACE = 0, 1
WORDS = ["a", "an", "am", "me", "man", "men", "name", "mean", "amen", "anna", "emma", "mama"]


def encode(text: str) -> list[int]:
    return [SYMBOLS.index(c) for c in text]


def decode_words(ids) -> list[str]:
    """Label ids -> list of words. Extra spaces do not make words."""
    return "".join(SYMBOLS[i] for i in ids).split()


class Text:
    """Word sequences from one random bigram chain."""

    def __init__(self, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.p = rng.dirichlet(np.full(len(WORDS), 0.25), size=len(WORDS))

    def sentence(self, rng, low: int = 3, high: int = 7) -> list[str]:
        w = int(rng.integers(len(WORDS)))
        out = [w]
        for _ in range(int(rng.integers(low, high)) - 1):
            w = int(rng.choice(len(WORDS), p=self.p[w]))
            out.append(w)
        return [WORDS[i] for i in out]


class BigramLM:
    """Add-k bigram over a fixed vocabulary. Unknown words get a small fixed probability."""

    def __init__(self, sentences, k: float = 0.1, unk: float = 1e-4):
        self.vocab = {w for s in sentences for w in s}
        self.uni = Counter(w for s in sentences for w in s)
        self.bi = Counter((a, b) for s in sentences for a, b in zip(["<s>"] + s, s))
        self.hist = Counter(a for s in sentences for a in ["<s>"] + s[:-1])
        self.k, self.unk = k, unk

    def logp(self, word: str, prev: str = "<s>") -> float:
        """Natural-log probability of `word` after `prev`."""
        if word not in self.vocab:
            return math.log(self.unk)
        v = len(self.vocab)
        return math.log((self.bi[prev, word] + self.k) / (self.hist[prev] + self.k * v) * (1 - self.unk))


def posteriors(words, rng, margin: float = 3.6, noise: float = 1.3) -> np.ndarray:
    """(T, 6) natural-log posteriors whose clean best path spells `words`."""
    ids = encode(" ".join(words))
    path = [BLANK]
    for i, c in enumerate(ids):
        if i and ids[i - 1] == c:
            path.append(BLANK)
        path += [c] * int(rng.integers(1, 3)) + [BLANK] * int(rng.integers(0, 2))
    logits = rng.normal(0, noise, (len(path), len(SYMBOLS)))
    logits[np.arange(len(path)), path] += margin
    return logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)


def dataset(n: int, seed: int, text: Text, low: int = 3, high: int = 7):
    """n pairs (reference words, log posteriors)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        s = text.sentence(rng, low, high)
        out.append((s, posteriors(s, rng)))
    return out
