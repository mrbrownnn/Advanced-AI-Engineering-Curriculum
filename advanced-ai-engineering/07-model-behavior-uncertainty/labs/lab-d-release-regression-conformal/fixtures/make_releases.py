"""Two synthetic releases answering the same anchor items. Provided. SIMULATION.

`effect` maps a slice "lang/time" to the change in the true success probability
from the old to the new release. effect={} is the null world: nothing changed.
The regression is planted here on purpose. What you test is whether your
analysis can find it, and how often it raises a false alarm when effect={}.
"""
import random

SHARE = {"en/stable": 0.50, "en/dated": 0.20, "vi/stable": 0.20, "vi/dated": 0.10}
BASE = {"en/stable": 0.85, "en/dated": 0.75, "vi/stable": 0.80, "vi/dated": 0.72}
PLANTED = {"en/stable": +0.02, "en/dated": +0.02, "vi/stable": +0.02, "vi/dated": -0.18}
OUTAGE = {"en/dated": -0.35, "vi/dated": -0.35}      # dated questions need retrieval
JUDGE_FALSE_PASS = {"old": 0.03, "new": 0.25}        # share of wrong answers the judge passes
JUDGE_FALSE_FAIL = {"old": 0.04, "new": 0.01}


def make(n: int, seed: int, effect: dict | None = None, new_outage: bool = False) -> list[dict]:
    """Return items: id, slice, severity ("high" for dated facts), and for each release
    "old"/"new": gold (0/1), judge_old, judge_new (0/1), confidence in [0, 1]."""
    rng, items = random.Random(seed), []
    effect = PLANTED if effect is None else effect
    for i in range(n):
        name = rng.choices(list(SHARE), list(SHARE.values()))[0]
        u = rng.random()             # item difficulty, shared by both releases
        row = {"id": f"anchor-{i}", "slice": name, "severity": "high" if name.endswith("dated") else "normal"}
        for release in ("old", "new"):
            p = BASE[name] + (effect.get(name, 0) if release == "new" else 0)
            if release == "new" and new_outage:
                p += OUTAGE.get(name, 0)
            fresh = u if rng.random() < 0.8 else rng.random()     # some run-to-run noise
            gold = int(fresh < p)
            verdict = {}
            for judge in ("old", "new"):
                flip = JUDGE_FALSE_FAIL[judge] if gold else JUDGE_FALSE_PASS[judge]
                verdict[f"judge_{judge}"] = gold ^ int(rng.random() < flip)
            # Confidence follows the OLD success rate of the slice: it does not see the change.
            # The old release is also overconfident everywhere; the new one is less so.
            conf = BASE[name] + (0.10 if release == "old" else 0.02) + rng.gauss(0, 0.04)
            row[release] = {"gold": gold, **verdict, "confidence": min(0.999, max(0.001, conf))}
        items.append(row)
    return items
