"""Provided plumbing for Lab C. A synthetic benchmark, a training corpus with planted
derivatives and look-alikes, a toy model that answers by recall, and an event log.

Every planted relation is recorded in "kind", so detectors have ground truth. All
words are invented. Do not read `kind`, `item` or `concepts` inside a detector.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

import numpy as np

DERIVED = ("verbatim", "case", "near", "paraphrase", "translation")
LEGIT = ("same_topic", "template", "unrelated", "minority")
BOILERPLATE = "please answer the next question in one short sentence and cite the manual"
FILLER = ("when", "the", "with", "before", "after", "and", "near", "under", "if", "then")


@dataclass(frozen=True)
class Doc:
    id: str
    text: str
    answer: int                 # one of 4 choices
    kind: str                   # planted relation to the benchmark
    item: str | None = None     # benchmark item it was derived from, if any
    concepts: frozenset = frozenset()


def _word(rng):
    return "".join(rng.choice("bdfgklmnprstvz") + rng.choice("aeiou") for _ in range(3))


def make_world(seed: int = 0, n_items: int = 120) -> dict:
    """{"items", "corpus", "lexicon", "full_lexicon"}.

    lexicon maps a surface word to a concept id and is what a detector may use. It
    lacks 15% of the words. full_lexicon is complete; only the toy model uses it.
    """
    rng = random.Random(seed)
    words = set()
    while len(words) < 200 * 4:
        words.add(_word(rng))
    words = sorted(words)
    rng.shuffle(words)
    # concept c: three synonyms in language A, one word in language B
    forms = [words[4 * c:4 * c + 4] for c in range(200)]
    full = {w: c for c, ws in enumerate(forms) for w in ws}
    lexicon = {w: c for w, c in full.items() if rng.random() > 0.15}
    topics = [rng.sample(range(200), 14) for _ in range(30)]

    def say(concepts, form=0, boiler=False):
        body = []
        for c in concepts:
            body += [rng.choice(FILLER)] * (rng.random() < 0.5) + [forms[c][form]]
        s = " ".join(body)
        return (BOILERPLATE + " " + s if boiler else s).capitalize() + "?"

    items, corpus = [], []

    def add(text, answer, kind, item=None, concepts=()):
        corpus.append(Doc(f"d{len(corpus):05d}", text, answer, kind, item, frozenset(concepts)))

    for i in range(n_items):
        topic = topics[i % 30]
        cs = rng.sample(topic, 8)
        doc = Doc(f"q{i:03d}", say(cs, boiler=i % 4 == 0), rng.randrange(4), "item", None, frozenset(cs))
        items.append(doc)
        if i % 2 == 0:                              # half of the items leaked, in one way each
            kind = DERIVED[(i // 2) % 5]
            if kind == "verbatim":
                text = doc.text
            elif kind == "case":
                text = "  ".join(doc.text.upper().split())
            elif kind == "near":
                ws = doc.text.split()
                ws[rng.randrange(1, len(ws) - 1)] = rng.choice(FILLER)
                ws.insert(rng.randrange(1, len(ws)), rng.choice(FILLER))
                text = " ".join(ws)
            elif kind == "paraphrase":
                order = cs[:]
                rng.shuffle(order)
                text = say(order, form=rng.choice([1, 2]))
            else:
                text = say(cs, form=3)
            add(text, doc.answer, kind, doc.id, cs)
        for _ in range(2):                          # same topic, another question, its own answer
            other = rng.sample(topic, 8)
            add(say(other), rng.randrange(4), "same_topic", None, other)
    for i in range(80):
        cs = rng.sample(range(200), 5)
        add(say(cs, boiler=True), rng.randrange(4), "template", None, cs)
    for i in range(300):
        cs = rng.sample(range(200), 8)
        add(say(cs), rng.randrange(4), "unrelated", None, cs)
    form = rng.sample(range(200), 9)                # language B service notices: one word differs per event
    for i in range(60):
        cs = form + [rng.randrange(200)]
        add(" ".join(forms[c][3] for c in cs) + f" {i}", rng.randrange(4), "minority", None, cs)
    rng.shuffle(corpus)
    return {"items": items, "corpus": corpus, "lexicon": lexicon, "full_lexicon": full}


def recall_accuracy(items, corpus) -> float:
    """Toy model: answer each item with the answer of the corpus document that shares
    most concepts with it; guess 25% when the best match shares fewer than 5.
    It understands paraphrase and translation perfectly, which no detector here does."""
    m = np.zeros((len(corpus), 200), np.float32)
    for r, d in enumerate(corpus):
        m[r, list(d.concepts)] = 1
    good = 0.0
    for q in items:
        sims = m[:, list(q.concepts)].sum(1)
        j = int(sims.argmax())
        good += 0.25 if sims[j] < 5 else float(corpus[j].answer == q.answer)
    return good / len(items)


def hash64(seed: int, token) -> int:
    """A family of deterministic 64-bit hash functions, one per seed."""
    return int.from_bytes(hashlib.blake2b(repr(token).encode(), digest_size=8, key=seed.to_bytes(8, "big")).digest(), "big")


# ---- event log for split leakage ---------------------------------------------
def make_events(seed: int, entities: int = 300, per_entity: int = 12, start: float = 0.0, end: float = 1.0,
                first_id: int = 0, bias: dict | None = None) -> list[dict]:
    """Rows {"entity", "t", "x", "y"}. y depends on x and on a stable hidden bias of the entity.
    The effect of x fades as time passes. `bias` returns the hidden biases when a dict is given."""
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(first_id, first_id + entities):
        b = rng.normal(0, 1.5) if bias is None or e not in bias else bias[e]
        if bias is not None:
            bias[e] = b
        for t in rng.uniform(start, end, per_entity):
            x = rng.normal()
            p = 1 / (1 + np.exp(-(2.5 * (1 - 0.7 * t) * x + b)))
            rows.append({"entity": f"e{e}", "t": float(t), "x": float(x), "y": int(rng.random() < p)})
    order = rng.permutation(len(rows))
    return [rows[i] for i in order]


def fit_and_score(train: list[dict], test: list[dict]) -> float:
    """Accuracy of a small model: x-bin log odds plus, for entities seen in training, their own label history."""
    def bin_of(x):
        return int(np.clip((x + 2) // 0.5, 0, 7))

    def logit(pos, n):
        return np.log((pos + 1) / (n - pos + 1))
    xs = {b: [0, 0] for b in range(8)}
    ent: dict = {}
    for r in train:
        for c in (xs[bin_of(r["x"])], ent.setdefault(r["entity"], [0, 0])):
            c[0] += r["y"]
            c[1] += 1
    ok = 0
    for r in test:
        z = logit(*xs[bin_of(r["x"])]) + logit(*ent.get(r["entity"], [0, 0]))
        ok += int(z > 0) == r["y"]
    return ok / len(test)
