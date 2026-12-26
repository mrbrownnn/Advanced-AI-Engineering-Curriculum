"""A toy token model over a few candidate documents. Provided. Simulation only.

Each case in fixtures/cases.json lists candidate outputs with weights. The model emits
lexical tokens. After a prefix, it follows the candidates that start with that prefix;
a small floor probability sits on every other token. This is enough to show what
masking does. It says nothing about any real model.
"""
from __future__ import annotations

import json
import pathlib
import random
import re

EOS = "<eos>"
_LEX = re.compile(r'\s+|"(?:\\.|[^"\\])*"|-?\d+(?:\.\d+)?|\w+|.', re.S)


def tokenize(text: str) -> tuple:
    return tuple(_LEX.findall(text))


def load_cases(path) -> dict:
    return {c["id"]: c for c in json.loads(pathlib.Path(path).read_text(encoding="utf-8"))}


class ToyModel:
    """profile "small" puts more weight on flawed candidates than "large"."""

    FLOOR = 1e-6

    def __init__(self, case: dict, profile: str = "large"):
        boost = {"large": 1.0, "small": 3.0}[profile]
        self.cands = [(tokenize(x["text"]), x["weight"] * (boost if x.get("flawed") else 1.0))
                      for x in case["candidates"]]
        self.vocab = sorted({t for toks, _ in self.cands for t in toks} | {EOS})

    def next_probs(self, prefix: tuple) -> dict:
        n = len(prefix)
        probs = dict.fromkeys(self.vocab, self.FLOOR)
        live = [(t, w) for t, w in self.cands if t[:n] == prefix]
        total = sum(w for _, w in live)
        for toks, w in live:
            tok = toks[n] if n < len(toks) else EOS
            probs[tok] += w / total
        return probs


def sample(probs: dict, rng: random.Random) -> str:
    tokens = sorted(probs)
    return rng.choices(tokens, [probs[t] for t in tokens])[0]


def checks_for(case: dict) -> dict:
    """Application checks for one case, as keyword arguments for run_ladder.

    invariant(obj) and evidence(obj) return True/False, or None if not evaluable.
    authority(obj) checks the caller's permissions.
    """
    inv, ev, may = case.get("invariant"), case.get("evidence"), case.get("may_debit")

    def invariant(obj):
        if not inv:
            return True
        key, op, bound = inv
        return obj[key] > bound if op == "gt" else obj[key] < bound

    return {
        "invariant": invariant,
        "evidence": lambda obj: None if ev is None else all(obj.get(k) == v for k, v in ev.items()),
        "authority": lambda obj: True if may is None else obj.get("account") in may,
    }
