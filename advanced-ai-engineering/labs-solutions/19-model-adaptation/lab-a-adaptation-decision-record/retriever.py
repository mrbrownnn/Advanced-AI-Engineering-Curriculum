"""Provided. A toy dense retriever over versioned policy documents.

Each entity has a random unit vector. A document stores that vector. A query stores the
vector plus noise, so the retriever sometimes ranks the wrong entity first. The noise level
is an assumption of this simulation, not a property of any real retriever.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DIM, QUERY_NOISE = 24, 0.21


@dataclass(frozen=True)
class Doc:
    entity: int
    code: tuple[int, int]
    version: int


class Index:
    def __init__(self, n_entities: int, seed: int = 0):
        v = np.random.default_rng(seed).normal(size=(n_entities, DIM))
        self.vectors = v / np.linalg.norm(v, axis=1, keepdims=True)
        self.docs: list[Doc] = []

    def write(self, doc: Doc, replace: bool = True) -> None:
        """Add a document. With replace, older versions for the same entity are deleted first."""
        if replace:
            self.docs = [d for d in self.docs if d.entity != doc.entity]
        self.docs.append(doc)

    def search(self, entity: int, k: int, rng) -> list[Doc]:
        """The k best documents for a noisy question about `entity`, best first."""
        q = self.vectors[entity] + rng.normal(0, QUERY_NOISE, DIM)
        scores = np.array([q @ self.vectors[d.entity] for d in self.docs])
        return [self.docs[i] for i in np.argsort(-scores, kind="stable")[:k]]
