"""Synthetic reader for Lab B. Provided. Measure it as a black box before you read the mechanism.

SIMULATION. It is not a language model and its numbers describe no real model.

--- mechanism (read after your first surface) -------------------------------------------------
The reader gives every line of the prompt a score for the key it is looking for:

    score = match(line, key)^2 + depth_bias(line) + noise

- match is the fraction of the key's three parts (team, number, attribute) found in the line:
  1.0 for the evidence, 2/3 for a distractor, 0 for filler.
- depth_bias = -mid_penalty * 4x(1-x), where x is the line's token depth from 0 to 1.
  This is an ASSUMPTION. Revision reader-a has it, reader-b does not.
- noise is Gaussian, seeded per (seed, step), independent per line.

One lookup takes the best line, and answers "unknown" when no line reaches the threshold or when
the best line states no fact. "sum" and "latest" use every matching line above the threshold.
Two hops are two lookups with fresh noise. Length enters nowhere explicitly: a longer prompt only
has more lines that compete with the evidence.

The noise and penalty values were set by one rule: a plain lookup without distractors must work at
1,000 tokens at every depth. They were not set to produce any interaction.
"""
from __future__ import annotations

import functools
import re
from dataclasses import dataclass

import numpy as np

import toytok


class ContextOverflow(Exception):
    """The prompt is longer than the advertised window."""


@dataclass(frozen=True)
class Revision:
    name: str
    noise: float
    mid_penalty: float
    threshold: float = 0.6
    advertised_limit: int = 65_536


REVISIONS = {r.name: r for r in (Revision("reader-a", 0.12, 0.20), Revision("reader-b", 0.20, 0.0))}
FACT = re.compile(r"^([a-z]+)-(\d+) ([a-z]+) is ([a-z0-9-]+)\.")


@functools.lru_cache(maxsize=100_000)
def _parse(line: str):
    m = FACT.match(line)
    return m.groups() if m else None


@functools.lru_cache(maxsize=100_000)
def line_tokens(line: str) -> int:
    return toytok.count(line)


@dataclass(frozen=True)
class Reply:
    answer: str            # a value, or "unknown"
    input_tokens: int
    output_tokens: int
    latency_ms: float      # simulated: 0.02 ms per input token + 12 ms per output token, per step


def ask(lines: list[str], question: dict, revision: str, seed: int) -> Reply:
    """question: {"type": "lookup" | "hop" | "sum" | "latest", "key": (team, number, attribute)},
    plus "then": attribute for the second lookup of a "hop"."""
    rev = REVISIONS[revision]
    tokens = np.array([line_tokens(x) for x in lines], dtype=float)
    total = int(tokens.sum())
    if total > rev.advertised_limit:
        raise ContextOverflow(f"{total} > {rev.advertised_limit}")
    depth = (np.cumsum(tokens) - tokens / 2) / total
    bias = -rev.mid_penalty * 4 * depth * (1 - depth)
    facts = [(i, f) for i, f in enumerate(map(_parse, lines)) if f]

    def scores(key, step):
        s = bias + np.random.default_rng([seed, step]).normal(0, rev.noise, len(lines))
        for i, f in facts:
            s[i] += (sum(a == b for a, b in zip(f, key)) / 3) ** 2
        return s

    def lookup(key, step):
        s = scores(key, step)
        i = int(np.argmax(s))
        f = _parse(lines[i])
        return f[3] if f and s[i] >= rev.threshold else "unknown"

    key, steps = tuple(question["key"]), 1
    if question["type"] == "lookup":
        answer = lookup(key, 0)
    elif question["type"] == "hop":
        steps, answer = 2, lookup(key, 0)
        if answer != "unknown":
            team, _, number = answer.partition("-")
            answer = lookup((team, number, question["then"]), 1)
    else:
        s = scores(key, 0)
        hits = [f[3] for i, f in facts if s[i] >= rev.threshold]
        if not hits:
            answer = "unknown"
        elif question["type"] == "latest":
            answer = hits[-1]
        elif question["type"] == "sum":
            answer = str(sum(int(h) for h in hits if h.isdigit()))
        else:
            raise ValueError(question["type"])
    out = toytok.count(answer)
    return Reply(answer, total, out, steps * (0.02 * total + 12 * out))
