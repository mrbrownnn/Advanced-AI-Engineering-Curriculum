"""Provided plumbing for Lab B: a seeded synthetic corpus, seven query slices, a small lexical
retriever, and three mechanical query transformations. Nothing here needs editing.

ASSUMPTIONS, not measurements:
- Chunk text is templated. A chunk "states" the fact ids listed in Chunk.facts.
- `rewrite` imitates a normalising rewriter: it lower-cases, replaces user words with corpus
  words, and drops stop words and any token containing a digit. That it damages identifiers
  is an input of this lab. How much opportunity that costs, and where, is what you measure.
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter
from dataclasses import dataclass

NAMES = "alder birch cedar dogwood elm fir ginkgo hazel ivy juniper".split()
LINES = "gateway storage billing".split()      # every name exists in three product lines
PRODUCTS = [f"{n} {line}" for n in NAMES for line in LINES]
SETTINGS = "deadline backoff interval warmup heartbeat cooldown lease grace jitter window".split()
PLANS = "basic starter team growth pro scale enterprise partner".split()
YEARS = range(2020, 2026)
TEAMS = "atlas borealis comet dynamo ember falcon granite harbor".split()
SYNONYMS = {"timeout": "deadline", "quota": "limit", "login": "authentication", "price": "cost"}
STOP = set("what is the a an of for in on which does do not who to and are by it".split())
SLICES = ("plain", "paraphrase", "identifier", "negation", "temporal", "multihop", "noanswer")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    version: int
    current_version: int      # newest version of doc_id in the metadata store
    readable: bool            # does this request's user pass the access check?
    tokens: int
    text: str
    facts: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Case:
    case_id: int
    slice: str
    query: str
    required: frozenset[str]  # every fact the answer needs; empty for noanswer
    topic: str


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[-.'][a-z0-9]+)*", text.lower())


def make_world(seed: int = 3, cases_per_slice: int = 30) -> tuple[list[Chunk], list[Case]]:
    rng = random.Random(seed)
    raw: list[tuple] = []     # (doc_id, version, current, readable, text, facts)
    cases: list[tuple] = []

    def add(doc, text, fact):
        """Current chunk, plus sometimes an old version, an overlapping copy, a foreign copy."""
        cur = 2 if rng.random() < 0.35 else 1
        if cur == 2:
            raw.append((doc, 1, 2, True, text + " (earlier edition)", {"old:" + fact}))
        raw.append((doc, cur, cur, True, text, {fact}))
        if rng.random() < 0.5:
            raw.append((doc, cur, cur, True, text + " see also the overview", {fact}))
        if rng.random() < 0.1:
            raw.append((doc + "-private", 1, 1, False, text, {"foreign:" + fact}))

    for p in PRODUCTS[:cases_per_slice]:
        slug = p.replace(" ", "-")
        for name in SETTINGS:
            add(f"{slug}-ops", f"{p} service {name} is {rng.randint(5, 90)} seconds", f"{p}:{name}")
        codes = rng.sample(range(4000, 4040), 12)        # codes repeat across products
        for c in codes:
            add(f"{slug}-errors", f"{p} error err-{c} is fixed by step {rng.randint(1, 40)}", f"{p}:err-{c}")
        for y in YEARS:
            add(f"{slug}-limits-{y}", f"{p} request limit in {y} is {rng.randint(1, 9)}00 per minute", f"{p}:limit-{y}")
        without = rng.choice(PLANS)
        for pl in PLANS:
            neg = "does not support" if pl == without else "does support"
            add(f"{slug}-plans", f"{p} {pl} plan {neg} single sign on", f"{p}:sso-{pl}")
        team = rng.choice(TEAMS)
        add(f"{slug}-owner", f"{p} is owned by team {team}", f"{p}:owner")
        code, year = rng.choice(codes), rng.choice(YEARS)
        cases += [
            ("plain", f"What is the {p} service deadline?", {f"{p}:deadline"}, p),
            ("paraphrase", f"What is the {p} timeout?", {f"{p}:deadline"}, p),
            ("identifier", f"How is {p} error ERR-{code} fixed?", {f"{p}:err-{code}"}, p),
            ("negation", f"Which {p} plan does not support single sign on?", {f"{p}:sso-{without}"}, p),
            ("temporal", f"What is the {p} request quota in {year}?", {f"{p}:limit-{year}"}, p),
            ("multihop", f"Who is on call for the team that owns {p}?", {f"{p}:owner", f"{team}:oncall"}, p),
            ("noanswer", f"What is the {p} warehouse address?", set(), p),
        ]
    for t in TEAMS:
        add(f"team-{t}", f"team {t} on call rotation is roster {rng.randint(1, 99)}", f"{t}:oncall")
        add(f"team-{t}-about", f"team {t} holds a weekly review", f"{t}:about")
    rng.shuffle(raw)          # chunk ids carry no information about relevance
    chunks = [Chunk(f"c{i:04d}", d, v, cur, ok, rng.randint(80, 400), text, frozenset(f))
              for i, (d, v, cur, ok, text, f) in enumerate(raw)]
    return chunks, [Case(i, s, q, frozenset(r), t) for i, (s, q, r, t) in enumerate(cases)]


class Retriever:
    """Sum of idf over shared words, divided by sqrt(chunk length). Ties break on chunk_id."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bags = [set(words(c.text)) for c in chunks]
        df = Counter(w for b in self.bags for w in b)
        self.idf = {w: math.log(1 + len(chunks) / n) for w, n in df.items()}
        self.calls = 0

    def search(self, query: str, depth: int) -> list[Chunk]:
        self.calls += 1
        q = set(words(query))
        scored = [(-sum(self.idf[w] for w in q & b) / math.sqrt(len(b)), c.chunk_id, c)
                  for b, c in zip(self.bags, self.chunks) if q & b]
        return [c for _, _, c in sorted(scored, key=lambda s: s[:2])[:depth]]


def rewrite(query: str) -> str:
    """Lossy normaliser (see module docstring)."""
    return " ".join(SYNONYMS.get(w, w) for w in words(query)
                    if w not in STOP and not any(ch.isdigit() for ch in w))


def expand(query: str) -> str:
    """Keep the original words and append corpus synonyms."""
    return " ".join([query] + [SYNONYMS[w] for w in words(query) if w in SYNONYMS])


def decompose_search(retriever: Retriever, case: Case, depth: int) -> list[Chunk]:
    """Two-step retrieval for "team that owns X"; other queries pass through unchanged.

    Step 2 is built from the best owner chunk of step 1, so a step 1 miss propagates.
    """
    m = re.search(r"team that owns (\w+ \w+)", case.query.lower())
    if not m:
        return retriever.search(case.query, depth)
    first = retriever.search(f"{m.group(1)} owned by team", depth)
    team = next((re.search(r"owned by team (\w+)", c.text) for c in first if "owned by team" in c.text), None)
    if not team:
        return first
    second = retriever.search(f"team {team.group(1)} on call rotation", depth)
    merged = [c for pair in zip(first, second) for c in pair]
    return list(dict.fromkeys(merged))[:depth]
