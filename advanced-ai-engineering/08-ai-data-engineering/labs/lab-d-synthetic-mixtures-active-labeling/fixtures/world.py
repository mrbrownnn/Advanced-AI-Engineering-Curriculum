"""Provided plumbing for Lab D. A 2-D classification world, a small classifier, a
generator that can be refitted on its own output, two judges and three raters.

Slices of the target population:
  common (95%)  x ~ Normal((0, 0), 1),      P(y = 1 | x) = sigmoid(4 x0)
  rare   (5%)   x ~ Normal((0, 4), 0.7),    P(y = 1 | x) = sigmoid(-4 x0)   <- opposite rule
Labeling pools may also hold junk: a tight clump at (0, -2.5) whose labels are coin flips.
Junk is not part of the target population.
"""
from __future__ import annotations

import numpy as np

REAL_TOKENS, SYNTH_TOKENS = 300, 450     # mean record length; real lengths vary by +-100


def true_p(x):
    x = np.atleast_2d(x)
    p = 1 / (1 + np.exp(-4 * np.where(x[:, 1] > 2.2, -1, 1) * x[:, 0]))
    return np.where((x[:, 1] < -2.2) & (np.abs(x[:, 0]) < 0.3), 0.5, p)


def draw(rng, n: int, rare: float = 0.05, junk: float = 0.0):
    """(x, slice) for n items. slice is 0 common, 1 rare, 2 junk."""
    s = rng.choice(3, n, p=[1 - rare - junk, rare, junk])
    centre = np.array([[0, 0], [0, 4], [0, -2.5]], float)[s]
    return centre + rng.normal(size=(n, 2)) * np.array([1.0, 0.7, 0.05])[s][:, None], s


class Classifier:
    """Ridge logistic regression on radial features. Same settings everywhere, so a
    comparison between training sets is not also a comparison between models."""

    centres = np.array([[a, b] for a in np.linspace(-2.5, 2.5, 6) for b in np.linspace(-3, 5.5, 8)])

    def _phi(self, x):
        d = ((np.atleast_2d(x)[:, None] - self.centres[None]) ** 2).sum(2)
        return np.hstack([np.exp(-d / 2), np.atleast_2d(x), np.ones((len(d), 1))])

    def fit(self, x, y):
        f, y = self._phi(x), np.asarray(y, float)
        self.w = np.zeros(f.shape[1])
        for _ in range(12):
            p = 1 / (1 + np.exp(-np.clip(f @ self.w, -30, 30)))
            h = (f * (p * (1 - p) + 1e-6)[:, None]).T @ f + 0.3 * np.eye(len(self.w))
            step = np.linalg.solve(h, f.T @ (y - p) - 0.3 * self.w)
            self.w += step
            if np.abs(step).max() < 1e-6:
                break
        return self

    def proba(self, x):
        return 1 / (1 + np.exp(-np.clip(self._phi(x) @ self.w, -30, 30)))


# ---- synthetic data ----------------------------------------------------------
def real_records(rng, n: int, prefix: str = "real") -> list[dict]:
    x, s = draw(rng, n)
    y = rng.random(n) < true_p(x)
    tokens = rng.integers(REAL_TOKENS - 100, REAL_TOKENS + 101, n)
    return [{"id": f"{prefix}{i}", "origin": "real", "x": tuple(x[i]), "y": int(y[i]), "tokens": int(tokens[i])}
            for i in range(n)]


def generate(rng, seeds: list[dict], n: int, round_: int, revision: str = "gen-1") -> list[dict]:
    """The generator fits one Gaussian per class to `seeds` and samples from it, a little too
    narrow (spread x 0.9). It labels each sample with the class it was sampled from."""
    X, y = np.array([r["x"] for r in seeds]), np.array([r["y"] for r in seeds])
    out = []
    for i in range(n):
        c = int(rng.random() < y.mean())
        own = np.flatnonzero(y == c)
        mean, cov = X[own].mean(0), np.cov(X[own].T) * 0.81
        x = rng.multivariate_normal(mean, cov)
        parent = seeds[int(own[((X[own] - x) ** 2).sum(1).argmin()])]
        out.append({"id": f"syn{round_}-{i}", "origin": "synthetic", "x": tuple(x), "y": c, "tokens": SYNTH_TOKENS,
                    "parents": [parent["id"]], "generator": revision, "prompt": "class-conditional-v1",
                    "seed": int(i), "round": round_})
    return out


def judge(rng, records: list[dict], seeds: list[dict], kind: str) -> list[dict]:
    """Keep the records whose label the judge agrees with, and write the judge on each record.

    independent: a 95%-accurate audit against the true labeling rule.
    correlated:  the generator's own class model scores its own output.
    """
    x = np.array([r["x"] for r in records])
    if kind == "independent":
        label = (true_p(x) > 0.5) ^ (rng.random(len(x)) < 0.05)
    elif kind == "correlated":
        X, y = np.array([r["x"] for r in seeds]), np.array([r["y"] for r in seeds])
        score = []
        for c in (0, 1):
            m, cov = X[y == c].mean(0), np.cov(X[y == c].T)
            d = x - m
            score.append(np.log((y == c).mean()) - 0.5 * np.linalg.slogdet(cov)[1]
                         - 0.5 * np.einsum("ij,jk,ik->i", d, np.linalg.inv(cov), d))
        label = score[1] > score[0]
    else:
        raise ValueError(kind)
    return [{**r, "judge": kind, "decision": "accept"} for r, a in zip(records, label) if int(a) == r["y"]]


# ---- labeling ----------------------------------------------------------------
def ambiguity(x):
    """0 = obvious, 1 = a coin flip even for an expert."""
    return 1 - np.abs(2 * true_p(x) - 1)


def minutes(x):
    """Annotation minutes per item (all three raters together). Hard items take longer."""
    return 1.0 + 4.0 * ambiguity(x)


def votes(rng, x, label, error=(0.03, 0.03, 0.10)) -> list[list]:
    """Three votes per item: 0, 1, or None (abstain). Raters see the item's sampled label through
    noise. On ambiguous items they vote on their own reading, and abstain more often."""
    out = []
    for amb, y in zip(ambiguity(x), label):
        row = []
        for e in error:
            if rng.random() < 0.3 * amb:
                row.append(None)
            elif rng.random() < amb:
                row.append(int(rng.random() < 0.5))
            else:
                row.append(int(y) ^ int(rng.random() < e))
        out.append(row)
    return out
