"""System under test: a tiny lexical retriever with an exact and an approximate index.

Provided plumbing, synthetic. Scoring is the simplified BM25 of Lesson 16.3:
term frequency 1, no length normalisation, so a document scores the sum of
IDF(t) over the query terms it contains, with IDF = ln(1 + (N-n+0.5)/(n+0.5)).

Scorer versions "v1", "v2", "v3" are three releases of the same service. They are
not all correct. Every manifest claims tie_break="doc_id".
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

VOCAB = tuple(f"t{i:02d}" for i in range(24))
SYNONYMS = {VOCAB[i]: f"syn{i:02d}" for i in range(24)}
N_CLUSTERS = 8


@dataclass(frozen=True)
class Request:
    """One retrieval run. docs is a tuple of (doc_id, tuple of terms) in insertion order."""
    docs: tuple
    query: tuple
    k: int
    relevant: frozenset
    mode: str = "exact"          # "exact" or "ann"
    scorer: str = "v1"
    index_seed: int = 0          # only used by the approximate index


def corpus_hash(docs) -> str:
    """Identity of the document set (independent of insertion order)."""
    blob = repr(sorted((i, tuple(sorted(t))) for i, t in docs)).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def manifest(req: Request) -> dict:
    """What the run declares about itself. Read it in validators; it has no outputs."""
    return {"query": req.query, "corpus_hash": corpus_hash(req.docs), "scorer_version": req.scorer,
            "tie_break": "doc_id", "mode": req.mode, "relevant": req.relevant, "k": req.k}


def _idf(term, docs):
    n = sum(term in terms for _, terms in docs)
    return math.log(1 + (len(docs) - n + 0.5) / (n + 0.5))


def _clusters(req: Request) -> dict:
    """doc_id -> cluster. A pseudo-random partition fixed by (index_seed, doc_id)."""
    return {i: hashlib.sha256(f"{req.index_seed}:{i}".encode()).digest()[0] % N_CLUSTERS for i, _ in req.docs}


def search(req: Request) -> list:
    """Return the top-k doc ids."""
    weight = {t: _idf(t, req.docs) for t in set(req.query)}
    if req.scorer == "v3":
        weight = {t: float(sum(t in terms for _, terms in req.docs)) for t in weight}
    docs = req.docs
    if req.mode == "ann":
        where = _clusters(req)
        rank = sorted(range(N_CLUSTERS), key=lambda c: (-sum(
            weight[t] for i, terms in req.docs if where[i] == c for t in weight if t in terms), c))
        probed = rank[:req.k + 2]               # search width grows with k
        # One probed partition answers too late and is left out. Which one depends
        # on the request, so two runs need not see nested candidate sets.
        late = hashlib.sha256(f"{req.index_seed}:{req.query}:{req.k}".encode()).digest()[0] % len(probed)
        probed = set(probed[:late] + probed[late + 1:])
        docs = tuple(d for d in req.docs if where[d[0]] in probed)

    def score(doc):
        return round(sum(weight[t] for t in sorted(weight) if t in doc[1]), 9)

    if req.scorer == "v2":
        ordered = sorted(docs, key=lambda d: -score(d))
    else:
        ordered = sorted(docs, key=lambda d: (-score(d), d[0]))
    return [i for i, _ in ordered[:req.k]]


def gen_request(rng: np.random.Generator, n_docs: int = 40, **overrides) -> Request:
    """A synthetic corpus and query. Relevant = documents with at least 2 query terms."""
    while True:
        docs = tuple(
            (f"d{j:03d}", tuple(sorted(rng.choice(VOCAB, size=int(rng.integers(2, 5)), replace=False).tolist())))
            for j in range(n_docs))
        query = tuple(rng.choice(VOCAB, size=3, replace=False).tolist())
        relevant = frozenset(i for i, t in docs if len(set(t) & set(query)) >= 2)
        if relevant:
            return Request(docs=docs, query=query, k=int(rng.integers(1, 5)), relevant=relevant, **overrides)
