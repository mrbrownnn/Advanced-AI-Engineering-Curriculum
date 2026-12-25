"""Synthetic support-article corpus, queries and relevance grades. Plumbing, not an exercise.

What the generator assumes (state this whenever you report a number):
- A concept (an issue or a component) has three surface words: two English synonyms
  and one Spanish word. An author sticks mostly to one of them.
- Relevance is defined on concepts and product codes, never on surface words.
- Some authors mix variants inside one article (`mix`). That is the only way a
  co-occurrence encoder can learn that two words mean the same thing.
Nothing here sets how well BM25 or the encoder does; those are measured.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ISSUES = [("crash", "abend", "colapso"), ("timeout", "stall", "demora"),
          ("overheat", "thermal", "calor"), ("corruption", "garbled", "corrupto"),
          ("leak", "bloat", "fuga"), ("reboot", "restart", "reinicio"),
          ("login", "signin", "acceso"), ("upgrade", "patching", "actualizar"),
          ("backup", "snapshot", "respaldo"), ("noise", "hum", "ruido"),
          ("flicker", "strobe", "parpadeo"), ("pairing", "bonding", "emparejar")]
COMPONENTS = [("router", "gateway", "enrutador"), ("printer", "plotter", "impresora"),
              ("battery", "cell", "bateria"), ("display", "screen", "pantalla"),
              ("firmware", "microcode", "programa"), ("disk", "drive", "disco"),
              ("keyboard", "keypad", "teclado"), ("antenna", "aerial", "antena"),
              ("fan", "blower", "ventilador"), ("cable", "cord", "cordon"),
              ("camera", "imager", "camara"), ("sensor", "probe", "detector"),
              ("speaker", "loudspeaker", "altavoz"), ("charger", "adapter", "cargador"),
              ("memory", "ram", "memoria"), ("switch", "bridge", "conmutador")]
FILLER_EN = ("the to a check then if after before open unit support page step press hold "
             "wait light cover replace contact case note setting value table office home "
             "minutes first again remove connect 200 100 dpi volt").split()
FILLER_ES = "el la de un si luego antes abrir unidad paso pulse espere luz tapa nota valor".split()
BOILERPLATE = ("this article is provided by the support team please read the safety notice "
               "before you open the unit and keep this page for later warranty terms apply "
               "in every region").split()
SLICES = ("identifier", "keyword", "paraphrase", "multilingual", "misspelled")


@dataclass(frozen=True)
class Doc:
    id: str
    text: str
    code: str
    topic: tuple[int, int]        # (issue, component) the article is about
    aside: tuple[int, int]        # (issue, component) mentioned once
    variant: int                  # 0 / 1 = English synonym set, 2 = Spanish
    tenant: str


@dataclass(frozen=True)
class Query:
    id: str
    text: str
    slice: str
    grades: dict = field(hash=False)   # doc id -> 2 (on topic) or 1 (partly relevant)
    topic: tuple = ()


@dataclass(frozen=True)
class World:
    docs: list
    queries: list


def _codes(rng, n):
    letters = ["xj", "xk", "rt", "pq", "mv", "zd"]
    allc = [f"{a}-{100 + 10 * i}" for a in letters for i in range(20)]
    return [allc[i] for i in rng.permutation(len(allc))[:n]]


def _typo(rng, word):
    """Swap two neighbouring, different letters."""
    spots = [i for i in range(len(word) - 1) if word[i] != word[i + 1]]
    i = int(rng.choice(spots))
    return word[:i] + word[i + 1] + word[i] + word[i + 2:]


def make_docs(n_docs=600, seed=0, mix=0.15, components=range(len(COMPONENTS)), prefix="d"):
    rng = np.random.default_rng(seed)
    components = list(components)
    codes = _codes(rng, 100)
    tenants = [f"t{i}" for i in range(8)]
    p_tenant = 1.0 / np.arange(1, 9) ** 1.2
    p_tenant /= p_tenant.sum()
    docs = []
    for n in range(n_docs):
        variant = int(rng.choice(3, p=[0.42, 0.38, 0.20]))
        topic = (int(rng.integers(len(ISSUES))), int(rng.choice(components)))
        aside = (int(rng.integers(len(ISSUES))), int(rng.choice(components)))

        def word(concept):
            v = variant if rng.random() >= mix else int(rng.integers(3))
            return concept[v]

        content = []
        for _ in range(int(rng.integers(2, 5))):
            content += [word(ISSUES[topic[0]]), word(COMPONENTS[topic[1]])]
        content += [word(ISSUES[aside[0]]), word(COMPONENTS[aside[1]])]
        code = codes[int(rng.integers(len(codes)))]
        content += [code] * int(rng.integers(1, 3))
        filler = FILLER_ES if variant == 2 else FILLER_EN
        content += [filler[int(i)] for i in rng.integers(len(filler), size=rng.integers(12, 30))]
        content = [content[int(i)] for i in rng.permutation(len(content))]
        if rng.random() < 0.25:   # templated article: the useful text comes last
            content = BOILERPLATE + content
        docs.append(Doc(f"{prefix}{n:04d}", " ".join(content), code, topic, aside, variant,
                        tenants[int(rng.choice(8, p=p_tenant))]))
    return docs


def topic_grades(docs, topic):
    g = {}
    for d in docs:
        if d.topic == topic:
            g[d.id] = 2
        elif d.aside == topic:
            g[d.id] = 1
    return g


def code_grades(docs, code, issue):
    return {d.id: 2 if d.topic[0] == issue else 1 for d in docs if d.code == code}


def make_queries(docs, per_slice=40, seed=1, slices=SLICES, prefix="q"):
    """Each query starts from a random target article; grades cover the whole corpus."""
    rng = np.random.default_rng(seed)
    out = []
    english = [d for d in docs if d.variant < 2]
    for s in slices:
        for _ in range(per_slice):
            d = english[int(rng.integers(len(english)))]
            issue, comp = ISSUES[d.topic[0]], COMPONENTS[d.topic[1]]
            v = {"paraphrase": 1 - d.variant, "multilingual": 2}.get(s, d.variant)
            if s == "identifier":
                text, grades = f"{d.code} {issue[v]}", code_grades(docs, d.code, d.topic[0])
            else:
                a, b = issue[v], comp[v]
                if s == "misspelled":
                    a, b = (_typo(rng, a), b) if rng.random() < 0.5 else (a, _typo(rng, b))
                text, grades = f"{a} {b}", topic_grades(docs, d.topic)
            out.append(Query(f"{prefix}{len(out):03d}", text, s, grades, d.topic))
    return out


def make_world(n_docs=600, per_slice=40, seed=0, mix=0.15):
    docs = make_docs(n_docs, seed, mix)
    return World(docs, make_queries(docs, per_slice, seed + 1))


def passages(docs, size=24):
    """Split articles into passages. Returns (ids, texts, parent) with ids like d0001#0."""
    ids, texts, parent = [], [], {}
    for d in docs:
        w = d.text.split()
        for i in range(0, len(w), size):
            pid = f"{d.id}#{i // size}"
            ids.append(pid)
            texts.append(" ".join(w[i:i + size]))
            parent[pid] = d.id
    return ids, texts, parent
