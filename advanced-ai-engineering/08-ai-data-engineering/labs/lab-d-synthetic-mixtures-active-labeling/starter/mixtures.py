"""Declared mixtures and synthetic ancestry (Lesson 8.5).

A record is a dict with id, origin ("real" or "synthetic"), x (2 floats), y (0 or
1) and tokens (int). A synthetic record also carries the fields in REQUIRED.
"""
from __future__ import annotations

import numpy as np

REQUIRED = ("parents", "generator", "prompt", "seed", "round", "judge", "decision")


def synthetic_share(records, unit: str) -> float:
    """Share of synthetic records, unit = "examples" or "tokens". ValueError for another unit."""
    raise NotImplementedError("HINT: the same mixture has two shares; Lesson 8.5 works both out")




def compose(real, synthetic, budget_tokens: float, share: float, seed: int) -> list[dict]:
    """A training list with synthetic share `share` BY TOKENS at a fixed total budget.

    Real records get (1 - share) * budget_tokens, synthetic ones share *
    budget_tokens. For each part: visit its records in a random order; if all were
    used and budget remains, shuffle again and repeat (a further epoch); stop at
    the first record that would exceed that part's budget. Real part first in the
    output. Same seed, same list.

    ValueError if share is outside [0, 1] or a part that needs records is empty.
    """
    raise NotImplementedError("HINT: synthetic tokens replace real tokens here; they do not come on top. A helper used for both parts keeps this short")


def ancestry_errors(records) -> dict[str, list[str]]:
    """{synthetic id: [problems]} for records with incomplete ancestry; {} if all is well.

    Problems, in this order: the name of each REQUIRED field that is missing, None,
    "" or []; then "ungrounded" if it has parents but some chain of parents does not
    end at a real record in `records` (unknown parent, or a cycle). The values 0 and
    False are valid. Real records are never listed.
    """
    raise NotImplementedError("HINT: seed 0 is a seed. For grounding: which records are certainly fine, and which become fine because of them?")


def novelty(synthetic_x, real_x, radius: float) -> dict[str, float]:
    """Two coverage numbers with Euclidean distance.

    novel: share of synthetic points farther than radius from every real point.
    real_covered: share of real points with a synthetic point within radius.
    """
    raise NotImplementedError("HINT: nearest neighbour in each direction; the two questions are not the same")
