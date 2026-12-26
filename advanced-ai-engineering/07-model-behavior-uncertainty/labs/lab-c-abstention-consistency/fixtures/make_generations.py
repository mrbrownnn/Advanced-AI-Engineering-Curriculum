"""Toy sampler that answers questions in words. Provided; not an exercise. SIMULATION.

A question has a belief: a probability for each meaning the model may express. The
sampler draws a meaning, then a surface form (alias), then a carrier phrase. The
`label` comes from the world, never from the samples.

Kinds (share in MIX):
  plain          belief in the right answer varies; one fixed wording
  paraphrase     same beliefs, many wordings
  alias          same beliefs, two names per meaning; the alias table knows half of them
  near_miss      right and wrong answers share most words ("Mira Lane North" / "Mira Lane South")
  misconception  the model strongly believes one wrong answer
  ambiguous      underspecified question, three readings; no single answer is right
  multi          several different answers are all right
"""
import numpy as np

CARRIERS = ["{}", "the answer is {}", "it is {}", "i believe it is {}", "{}, as far as i know", "that would be {}"]
MIX = {"plain": 0.30, "paraphrase": 0.20, "alias": 0.12, "near_miss": 0.10,
       "misconception": 0.10, "ambiguous": 0.08, "multi": 0.10}


def _surface(rng, phrase, wide):
    k = int(rng.integers(len(CARRIERS))) if wide else 1
    text = CARRIERS[k].format(phrase)
    return text[0].upper() + text[1:] + ".", (1 / len(CARRIERS) if wide else 1.0)


def make(n: int, m: int, seed: int, sampling_temperature: float = 1.0):
    """Return (questions, aliases). Each question is a dict:

    id, kind, answer (delivered greedy string), label (1 = right by outside evidence),
    loglik (nats, of the delivered string), p_true (self-evaluation in [0, 1]),
    samples (m strings), gold (audited meaning id of each sample).
    """
    rng = np.random.default_rng(seed)
    kinds, weights = list(MIX), np.array(list(MIX.values()))
    questions, aliases = [], {}
    for i in range(n):
        kind = kinds[rng.choice(len(kinds), p=weights / weights.sum())]
        names = [f"{w}{i}" for w in ("alden", "borin", "corva", "delmar")]
        if kind == "near_miss":
            names = [f"mira lane{i} {w}" for w in ("north", "south", "east", "west")]
        if kind == "misconception":
            p_right = rng.beta(1, 15)
        elif kind == "ambiguous":
            p_right = None
        else:
            p_right = rng.beta(2.2, 1.0)
        if kind == "ambiguous":
            belief = rng.dirichlet([8, 8, 8, 0.5])
            right = set()
        elif kind == "multi":
            belief = rng.dirichlet([4, 4, 4, 0.6])
            right = {0, 1, 2}
        else:
            rest = rng.dirichlet([0.6, 0.4, 0.4]) if kind != "misconception" else np.array([0.97, 0.02, 0.01])
            belief = np.concatenate([[p_right], (1 - p_right) * rest])
            right = {0}
        surfaces = [[nm] for nm in names]
        if kind == "alias":
            surfaces = [[nm, f"{nm} town"] for nm in names]
            if rng.random() < 0.5:
                aliases.update({s[1]: s[0] for s in surfaces})
        wide = kind in ("paraphrase", "alias")
        hot = belief ** (1 / sampling_temperature)
        hot /= hot.sum()
        gold = rng.choice(4, size=m, p=hot)
        samples = [_surface(rng, surfaces[g][rng.integers(len(surfaces[g]))], wide)[0] for g in gold]
        top = int(belief.argmax())
        answer, p_words = _surface(rng, surfaces[top][0], wide)
        logit = np.log(belief[top] / (1 - belief[top] + 1e-6))
        questions.append({
            "id": i, "kind": kind, "answer": answer, "label": int(top in right),
            "loglik": float(np.log(belief[top] * p_words / len(surfaces[top]))),
            "p_true": float(1 / (1 + np.exp(-(0.8 * logit + rng.normal(0, 0.8))))),
            "samples": samples, "gold": [names[g] for g in gold]})
    return questions, aliases
