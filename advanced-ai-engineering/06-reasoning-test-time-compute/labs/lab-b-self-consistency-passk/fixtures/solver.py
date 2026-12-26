"""Seeded synthetic solver for Lab B. A simulation, not a language model.

Each item has one logit per possible answer. A candidate is one draw from
softmax(logits / temperature), wrapped in text with varying number formats. So accuracy,
repeated wrong answers and the effect of temperature all come from the same logits.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STRATA = ("easy", "split", "trap", "unreachable")
PROTOCOLS = ("independent", "greedy", "shared_seed", "copy_previous")


@dataclass(frozen=True)
class Item:
    item_id: int
    stratum: str
    gold: str
    answers: tuple[str, ...]     # possible answers; answers[0] is the gold answer
    logits: tuple[float, ...]


@dataclass(frozen=True)
class Candidate:
    item_id: int
    index: int
    seed: tuple[int, ...]
    text: str          # raw answer field, not normalized; may be unparseable
    tokens: int
    seconds: float     # simulated generation time


def make_items(n_per_stratum: int, seed: int = 0) -> list[Item]:
    rng, items = np.random.default_rng([seed, 662]), []
    base = {"easy": [2.6, 0, 0, 0, 0, 0, 0], "split": [1.0, 0, 0, 0, 0, 0, 0],
            "trap": [0.8, 2.2, -.5, -.5, -.5, -.5, -.5], "unreachable": [-40, .5, 0, 0, 0, 0, 0]}
    for stratum in STRATA:
        for _ in range(n_per_stratum):
            gold = int(rng.integers(20, 5000))
            offs = rng.choice([o for o in range(-9, 10) if o], size=6, replace=False)
            logits = np.array(base[stratum], float) + rng.normal(0, 0.35, 7)
            items.append(Item(len(items), stratum, str(gold), tuple(str(gold + int(o)) for o in (0, *offs)),
                              tuple(float(x) for x in logits)))
    return items


def probabilities(item: Item, temperature: float) -> np.ndarray:
    """Answer distribution. For checking your estimates; a deployed system never sees it."""
    z = np.array(item.logits) / temperature
    z = np.exp(z - z.max())
    return z / z.sum()


def _render(value: int, u: float) -> str:
    return (f"{value}", f"{value:,}", f" {value} ", f"{value}.0", f"${value:,}", f"{2 * value}/2")[int(u * 6)]


def sample(item: Item, n: int, *, protocol: str = "independent", temperature: float = 1.0,
           run_seed: int = 0, invalid_rate: float = 0.03) -> list[Candidate]:
    """n candidates for one item.

    independent    each candidate has its own random stream
    greedy         the most likely answer, every time
    shared_seed    every candidate reuses one stream
    copy_previous  each later candidate sees the previous one and repeats it 70% of the time
    """
    if protocol not in PROTOCOLS:
        raise ValueError(protocol)
    p, out, prev = probabilities(item, temperature), [], 0
    for j in range(n):
        key = (run_seed, item.item_id, 0 if protocol in ("greedy", "shared_seed") else j)
        rng = np.random.default_rng([663, *key])
        u = rng.random(4)
        a = int(np.argmax(p)) if protocol == "greedy" else min(int(np.searchsorted(np.cumsum(p), u[0])), len(p) - 1)
        if protocol == "copy_previous" and j and u[3] < 0.7:
            a = prev
        prev = a
        text = _render(int(item.answers[a]), u[1])
        if protocol != "greedy" and u[2] < invalid_rate:
            text = "cannot determine"
        tokens = int(np.clip(rng.lognormal(5.0, 0.35), 40, 600))
        out.append(Candidate(item.item_id, j, key, text, tokens, tokens * 0.01))
    return out
