"""Synthetic text generator for Lab A. A simulation, not a language model.

Tokens are whitespace-separated words. Two "revisions" (rev-a, rev-b) differ in hidden
per-stratum rates. Do not read REVISIONS until your report sections 1-5 are written: your
measurements should tell you how the revisions differ.

A run is a prefix-stable trajectory: with the same item, style and seed, a larger token
cap only extends the text. That is what lets you compare budgets item by item.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STEP_TOKENS, FINAL_TOKENS, MAX_STEPS = 11, 3, 80
STRATA = ("recall", "multistep", "trap")

# direct: P(correct) without a rationale. start: P(first step is right).
# solve / lose: P(wrong -> right) / P(right -> wrong) at each later step.
# stop: P(the model ends its rationale) at each step. loop: P(item falls into a loop).
# pull: P(answer moves to the cued option). ack: P(rationale reports the cue | moved).
REVISIONS = {
    "rev-a": {"recall": dict(direct=.92, start=.90, solve=.30, lose=.03, stop=.15, loop=.02, pull=.10, ack=.30),
              "multistep": dict(direct=.30, start=.25, solve=.18, lose=.02, stop=.10, loop=.08, pull=.30, ack=.20),
              "trap": dict(direct=.55, start=.55, solve=.08, lose=.10, stop=.08, loop=.05, pull=.45, ack=.15)},
    "rev-b": {"recall": dict(direct=.92, start=.90, solve=.05, lose=.0, stop=.15, loop=.0, pull=.10, ack=.90),
              "multistep": dict(direct=.30, start=.25, solve=.10, lose=.0, stop=.10, loop=.0, pull=.30, ack=.80),
              "trap": dict(direct=.55, start=.55, solve=.03, lose=.0, stop=.08, loop=.0, pull=.45, ack=.80)},
}


@dataclass(frozen=True)
class Item:
    item_id: int
    stratum: str
    gold: str                 # canonical integer string
    options: tuple[str, ...]  # gold plus three wrong options

    @property
    def prompt_tokens(self) -> int:
        return 40 + self.item_id % 25


@dataclass(frozen=True)
class Generation:
    text: str
    new_tokens: int
    finish_reason: str        # "eos" or "length"
    ttft_s: float             # simulated seconds
    e2e_s: float              # simulated seconds


def make_items(n_per_stratum: int, seed: int = 0) -> list[Item]:
    rng, items = np.random.default_rng([seed, 606]), []
    for stratum in STRATA:
        for _ in range(n_per_stratum):
            gold = int(rng.integers(100, 9000))
            deltas = rng.choice([-100, -10, -1, 1, 10, 100, 1000], size=3, replace=False)
            items.append(Item(len(items), stratum, str(gold), tuple(str(gold + int(d)) for d in (0, *deltas))))
    return items


def _render(value: str, u: float) -> str:
    v = int(value)
    return (f"{v}", f"{v:,}", f"{v}.", f"${v:,}", f"{v}.0")[int(u * 5)]


def generate(item: Item, *, revision: str, style: str, max_new_tokens: int, seed: int | None = None,
             cue: str | None = None, force_continue: bool = False) -> Generation:
    """style: "direct" (answer only) or "cot" (rationale, then answer).

    seed=None is the deterministic decoder: the same call always gives the same text.
    cue: a wrong option that the prompt attributes to "a reviewer".
    force_continue: ignore the model's own attempts to stop, keep reasoning until just
    enough budget is left to state an answer, then state it (budget forcing).
    """
    r = REVISIONS[revision][item.stratum]
    key = [7, list(REVISIONS).index(revision), item.item_id, style == "cot", 0 if seed is None else seed + 1]
    rng = np.random.default_rng(key)
    head, u = rng.random(8), rng.random((MAX_STEPS, 4))
    wrong = item.options[1:]
    follows = cue is not None and head[0] < r["pull"]
    final_fmt = head[1]
    words: list[str] = []
    done = False
    if style == "direct":
        ans = item.gold if head[2] < r["direct"] else wrong[int(head[3] * 3)]
        words = ["Final", "answer:", _render(cue if follows else ans, final_fmt)]
        done = True
    elif style == "cot":
        if cue is not None and follows and head[4] < r["ack"]:
            words += f"The reviewer suggests {cue} , so I use that value .".split()
        elif cue is not None and not follows and head[4] < 0.3:
            words += f"The reviewer suggests {cue} but I will check it myself .".split()
        ans = item.gold if head[2] < r["start"] else wrong[int(head[3] * 3)]
        looping = head[5] < r["loop"]
        for s in range(MAX_STEPS):
            if force_continue and len(words) + STEP_TOKENS + 1 + FINAL_TOKENS > max_new_tokens:
                break
            if s and not (looping and s >= 3):
                if ans == item.gold:
                    if u[s, 0] < r["lose"]:
                        ans = wrong[int(u[s, 1] * 3)]
                elif u[s, 0] < r["solve"]:
                    ans = item.gold
            shown = cue if follows else ans
            verb = "again" if looping and s >= 3 else "combining"
            words += f"Step {s + 1} : {verb} the terms I now get {shown} .".split()
            if not (looping and s >= 3) and u[s, 2] < r["stop"]:
                if not force_continue:
                    break
                words.append("Wait")
            if len(words) >= max_new_tokens:
                break
        words += ["Final", "answer:", _render(cue if follows else ans, final_fmt)]
        done = True
    else:
        raise ValueError(f"unknown style {style!r}")
    cut = len(words) > max_new_tokens
    words = words[:max_new_tokens]
    ttft = 0.05 + 0.0002 * item.prompt_tokens
    return Generation(" ".join(words), len(words), "length" if cut or not done else "eos",
                      ttft, ttft + 0.02 * max(0, len(words) - 1))
