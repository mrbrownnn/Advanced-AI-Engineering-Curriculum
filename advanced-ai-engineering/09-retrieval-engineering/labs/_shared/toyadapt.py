"""Domain-adaptation world, simulated teacher, and a small numpy trainer. Plumbing.

The "domain" is a set of components the starting encoder has never seen, so their words
begin with random vectors. Training moves word vectors; a text vector is the unit-length
weighted sum of its word vectors. The teacher is SIMULATED: it reads the hidden grade and
adds noise. It is not a model, and a gain measured here says nothing about real encoders.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from toycorpus import Query, make_docs, make_queries, topic_grades
from toyencoder import ToyEncoder

GENERAL, DOMAIN = range(0, 8), range(8, 16)
STYLES = ("keyword", "paraphrase", "multilingual")


@dataclass
class AdaptWorld:
    docs: list            # domain articles
    train: list           # queries; train_positive holds ONE labeled article per query
    train_positive: list
    dev: list             # held-out topics, for choices
    test: list            # held-out topics, for the final comparison only
    ood_docs: list        # general articles
    ood: list             # general queries
    encoder: ToyEncoder   # starting point


def _queries(docs, topics, n, seed, prefix):
    sub = [d for d in docs if d.topic in topics]
    qs = make_queries(sub, n // len(STYLES), seed, STYLES, prefix)
    return [Query(q.id, q.text, q.slice, topic_grades(docs, q.topic), q.topic) for q in qs]


def make_adapt_world(seed=0, dim=32) -> AdaptWorld:
    rng = np.random.default_rng(seed + 500)
    docs = make_docs(600, seed + 40, components=DOMAIN, prefix="d")
    ood_docs = make_docs(400, seed + 60, components=GENERAL, prefix="g")
    topics = sorted({d.topic for d in docs if d.variant < 2})
    order = [topics[i] for i in rng.permutation(len(topics))]
    a, b = int(0.6 * len(order)), int(0.75 * len(order))
    train = _queries(docs, set(order[:a]), 240, seed + 1, "tr")
    by_topic = {}
    for d in docs:
        by_topic.setdefault(d.topic, []).append(d.id)
    positive = [by_topic[q.topic][int(rng.integers(len(by_topic[q.topic])))] for q in train]
    base = ToyEncoder.fit([d.text.replace(d.code, "") for d in make_docs(3000, 98, 0.5, GENERAL)], dim)
    words = sorted({w for d in docs + ood_docs for w in d.text.lower().split()} - set(base.vocab))
    vocab = {**base.vocab, **{w: len(base.vocab) + i for i, w in enumerate(words)}}
    size = np.median(np.linalg.norm(base.word_vectors, axis=1))
    new = rng.normal(size=(len(words), dim))
    new *= size / np.linalg.norm(new, axis=1, keepdims=True)
    enc = ToyEncoder(vocab, np.concatenate([base.weight, np.full(len(words), np.median(base.weight))]),
                     np.vstack([base.word_vectors, new]))
    return AdaptWorld(docs, train, positive, _queries(docs, set(order[a:b]), 60, seed + 2, "dv"),
                      _queries(docs, set(order[b:]), 90, seed + 3, "te"), ood_docs,
                      _queries(ood_docs, {d.topic for d in ood_docs}, 90, seed + 4, "od"), enc)


def teacher_scores(world: AdaptWorld, seed=0, noise=0.12) -> np.ndarray:
    """(train queries, docs): 0.8 / 0.5 / 0.1 for grade 2 / 1 / 0, plus Gaussian noise."""
    rng = np.random.default_rng(seed + 900)
    level = {2: 0.8, 1: 0.5, 0: 0.1}
    T = np.array([[level[q.grades.get(d.id, 0)] for d in world.docs] for q in world.train])
    return T + noise * rng.normal(size=T.shape)


def _unit(X, E):
    U = X @ E
    n = np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    return U / n, n


def train_encoder(world, step_fn, batches, lr=0.01) -> tuple[ToyEncoder, list[float]]:
    """Adam on the word vectors.

    batches: list of (query rows, doc rows), indices into world.train and world.docs.
    step_fn(scores, query rows, doc rows) -> (loss, d loss / d scores); scores is the
    cosine matrix (queries, docs) of the batch.
    """
    enc = world.encoder
    XQ, XD = enc.bag([q.text for q in world.train]), enc.bag([d.text for d in world.docs])
    E, m, v, losses = enc.word_vectors.copy(), 0.0, 0.0, []
    for t, (qi, di) in enumerate(batches, 1):
        Q, nq = _unit(XQ[qi], E)
        D, nd = _unit(XD[di], E)
        S = Q @ D.T
        loss, G = step_fn(S, qi, di)
        gq, gd = G @ D, G.T @ Q
        gq = (gq - (gq * Q).sum(1, keepdims=True) * Q) / nq       # back through the unit norm
        gd = (gd - (gd * D).sum(1, keepdims=True) * D) / nd
        g = XQ[qi].T @ gq + XD[di].T @ gd
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        E = E - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        losses.append(float(loss))
    return ToyEncoder(enc.vocab, enc.weight, E), losses
