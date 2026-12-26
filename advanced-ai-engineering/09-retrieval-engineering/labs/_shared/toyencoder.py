"""A small co-occurrence encoder (latent semantic analysis). Plumbing, not an exercise.

A truncated SVD of a TF-IDF matrix gives every known word a vector. A text vector is
the weighted sum of its word vectors. It stands in for a trained dual encoder: queries
and documents are encoded separately, rare codes are squeezed into few dimensions, and
unknown words have no vector. It is not a neural model and its numbers say nothing
about one. Text vectors are NOT normalized; the caller chooses the metric.
"""
from __future__ import annotations

import functools
import zlib

import numpy as np

from toycorpus import make_docs


class ToyEncoder:
    def __init__(self, vocab: dict, weight: np.ndarray, word_vectors: np.ndarray):
        self.vocab, self.weight, self.word_vectors = vocab, weight, word_vectors
        self.dim = word_vectors.shape[1]

    @classmethod
    def fit(cls, texts, dim=32):
        toks = [t.lower().split() for t in texts]
        vocab = {w: i for i, w in enumerate(sorted({w for t in toks for w in t}))}
        X = np.zeros((len(toks), len(vocab)))
        for i, t in enumerate(toks):
            for w in t:
                X[i, vocab[w]] += 1
        weight = np.log((1 + len(toks)) / (1 + (X > 0).sum(0))) + 1
        X = np.log1p(X) * weight
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        _, _, vt = np.linalg.svd(X, full_matrices=False)
        vt = vt[:dim]
        vt = vt * np.sign(vt[np.arange(len(vt)), np.abs(vt).argmax(1)])[:, None]  # fix SVD signs
        return cls(vocab, weight, vt.T.copy())

    def bag(self, texts) -> np.ndarray:
        """(len(texts), vocab) weighted word counts. Unknown words are dropped."""
        X = np.zeros((len(texts), len(self.vocab)))
        for i, t in enumerate(texts):
            for w in t.lower().split():
                if w in self.vocab:
                    X[i, self.vocab[w]] += 1
        return np.log1p(X) * self.weight

    def encode(self, texts) -> np.ndarray:
        """(len(texts), dim), not normalized. A text with no known word is all zeros."""
        return self.bag(texts) @ self.word_vectors

    def encode_tokens(self, text) -> np.ndarray:
        """(tokens, dim), one unit vector per token, in text order.

        An unknown word (a product code, a typo) gets a fixed pseudo-random direction, so
        it matches itself exactly and everything else only by chance.
        """
        rows = [self.word_vectors[self.vocab[w]] if w in self.vocab else _hashed(w, self.dim)
                for w in text.lower().split()]
        if not rows:
            return np.zeros((0, self.dim))
        V = np.array(rows)
        return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)


@functools.lru_cache(maxsize=None)
def _hashed(word, dim):
    return np.random.default_rng(zlib.crc32(word.encode())).normal(size=dim)


@functools.lru_cache(maxsize=None)
def glossary_encoder(dim=32) -> ToyEncoder:
    """An encoder fitted elsewhere: 3000 other articles whose authors mix synonyms and
    languages half of the time (mix=0.5), with product codes removed.

    This is an assumption, not a finding. It plays the part of a pretrained encoder that
    has seen words used interchangeably and has never seen your product codes.
    """
    texts = [d.text.replace(d.code, "") for d in make_docs(3000, seed=99, mix=0.5)]
    return ToyEncoder.fit(texts, dim)
