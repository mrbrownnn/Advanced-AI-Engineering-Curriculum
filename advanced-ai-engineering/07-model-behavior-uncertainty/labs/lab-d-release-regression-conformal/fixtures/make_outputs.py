"""Synthetic long-form outputs for the conformal filter. Provided. SIMULATION.

Each output has 1-4 claims with a score s in [0, 1]. A claim is true with
probability a + b * s. Shift changes a and b while the scorer keeps the same
scores, so the scorer does not notice. The sizes are chosen here.
"""
import random

TRUTH = {                      # (a, b) for each language slice
    "in_dist": {"en": (0.35, 0.60), "vi": (0.15, 0.60)},
    "time_shift": {"en": (0.30, 0.45), "vi": (0.10, 0.45)},      # facts changed after calibration
    "domain_shift": {"en": (0.30, 0.00), "vi": (0.30, 0.00)},    # the score says nothing here
}
SHARE_VI = 0.25
RETRIEVAL_OUTAGE_LOSS = 0.20   # subtracted from the truth probability
LENIENT_PASS = 0.35            # judge v2 calls this share of false claims true


def make(n: int, world: str, seed: int, *, outage: bool = False, digits: int | None = 3):
    """Return a list of {"id", "lang", "claims": [(score, is_true)], "judge_v2": [...]}.

    "claims" carries adjudicated labels. "judge_v2" has the same scores with the
    labels of the lenient automatic judge. digits rounds scores (1 = many ties,
    None = no rounding).
    """
    rng = random.Random(f"{world}/{seed}/{outage}")
    out = []
    for i in range(n):
        lang = "vi" if rng.random() < SHARE_VI else "en"
        a, b = TRUTH[world][lang]
        a -= RETRIEVAL_OUTAGE_LOSS if outage else 0
        claims, lenient = [], []
        for _ in range(rng.randint(1, 4)):
            s = rng.random()
            s = s if digits is None else round(s, digits)
            ok = rng.random() < a + b * s
            claims.append((s, ok))
            lenient.append((s, ok or rng.random() < LENIENT_PASS))
        out.append({"id": f"{world}-{seed}-{i}", "lang": lang, "claims": claims, "judge_v2": lenient})
    return out
