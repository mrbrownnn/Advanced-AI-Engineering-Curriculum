"""Toy model that answers 4-way questions. Provided; not an exercise. SIMULATION.

World: item i has true class log-odds u_i, and the label is drawn from softmax(u_i).
Model: logits z_i = scale * (u_i + noise). scale > 1 makes the model overconfident,
scale < 1 underconfident. More noise makes it less accurate without making it
less sure. Users own 5 items each; their items share a difficulty.

Each entry of SHIFTS changes one assumption. The direction in which `scale` moves
is chosen here, so whether temperature scaling survives a shift is a property of
the shift you picked. It is not evidence about any real model.
"""
import numpy as np

K, ITEMS_PER_USER = 4, 5
BASE = {"scale_en": 1.7, "scale_xx": 3.2, "noise": 0.5, "share_xx": 0.3, "relabel": 0.0, "filler": 0.10}
SHIFTS = {
    "in_dist": {},
    "prompt": {"scale_en": 1.2, "scale_xx": 2.2},     # new template, less extreme logits
    "domain": {"noise": 1.6},                         # knows less, sounds the same
    "language": {"share_xx": 0.9},                    # traffic mix moves to language xx
    "time": {"relabel": 0.2},                         # a fifth of the facts changed
    "model_v2": {"scale_en": 0.7, "scale_xx": 0.9},   # new release, flatter logits
}


def make(n_users: int, shift: str, seed: int) -> dict:
    """Return arrays: unit, lang ("en"/"xx"), z (n, 4), label (n,), self_report (n,),
    and tokens (list of per-token log-probability arrays for the delivered answer)."""
    p = {**BASE, **SHIFTS[shift]}
    rng = np.random.default_rng([seed, list(SHIFTS).index(shift)])
    n = n_users * ITEMS_PER_USER
    unit = np.repeat(np.arange(n_users), ITEMS_PER_USER)
    lang = np.where(rng.random(n_users) < p["share_xx"], "xx", "en")[unit]
    spread = rng.uniform(1.0, 3.0, n_users)[unit]
    u = rng.normal(size=(n, K)) * spread[:, None]
    label = (u + rng.gumbel(size=(n, K))).argmax(1)          # a draw from softmax(u)
    moved = rng.random(n) < p["relabel"]
    label = np.where(moved, rng.integers(K, size=n), label)
    scale = np.where(lang == "xx", p["scale_xx"], p["scale_en"])
    z = scale[:, None] * (u + p["noise"] * rng.normal(size=(n, K)))
    e = np.exp(z - z.max(1, keepdims=True))
    q = (e / e.sum(1, keepdims=True)).max(1)
    # The model speaks in round numbers and rounds up: "90% sure", "100% sure".
    self_report = np.minimum(1.0, np.ceil(q * 10 + rng.normal(0, 0.5, n)) / 10).clip(0.1, 1.0)
    # The answer token carries ln q. Extra wording adds tokens that say nothing about correctness.
    tokens = [np.concatenate([[np.log(a)], -rng.exponential(p["filler"], size=m)])
              for a, m in zip(q, rng.integers(0, 8, size=n))]
    return {"unit": unit, "lang": lang, "z": z, "label": label, "self_report": self_report, "tokens": tokens}
