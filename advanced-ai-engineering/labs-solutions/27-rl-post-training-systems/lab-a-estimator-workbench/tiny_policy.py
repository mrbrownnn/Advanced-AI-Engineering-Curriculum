"""Provided. A policy small enough to list every response it can produce.

Three tokens: 0, 1, and END. A response stops at END or after three tokens, so there
are 15 responses of length 1 to 3. The state is the prefix. Each of the 7 prefixes has
its own three logits: theta has shape [7, 3].
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

END, VOCAB, MAX_LEN = 2, 3, 3
PREFIXES = [(), (0,), (1,), (0, 0), (0, 1), (1, 0), (1, 1)]
STATE = {p: i for i, p in enumerate(PREFIXES)}


@dataclass(frozen=True)
class Response:
    tokens: tuple[int, ...]
    states: tuple[int, ...]     # state index before each token


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def all_responses() -> list[Response]:
    done, frontier = [], [()]
    while frontier:
        prefix = frontier.pop(0)
        for token in range(VOCAB):
            seq = prefix + (token,)
            if token == END or len(seq) == MAX_LEN:
                done.append(Response(seq, tuple(STATE[seq[:k]] for k in range(len(seq)))))
            else:
                frontier.append(seq)
    return done


def prob(theta, y: Response) -> float:
    pi = softmax(theta)
    return float(np.prod([pi[s, t] for s, t in zip(y.states, y.tokens)]))


def grad_logp(theta, y: Response) -> np.ndarray:
    """[len(y), 7, 3]: gradient of each token's log-probability with respect to theta."""
    pi = softmax(theta)
    out = np.zeros((len(y.tokens), *np.shape(theta)))
    for k, (s, t) in enumerate(zip(y.states, y.tokens)):
        out[k, s] = -pi[s]
        out[k, s, t] += 1.0
    return out


def objective(theta, reward: dict) -> float:
    """Exact expected reward. `reward` maps a token tuple to a number."""
    return sum(prob(theta, y) * reward[y.tokens] for y in all_responses())


def exact_values(theta, reward: dict) -> np.ndarray:
    """[7]: expected final reward from each state under theta. A perfect critic."""
    total, mass = np.zeros(len(PREFIXES)), np.zeros(len(PREFIXES))
    for y in all_responses():
        for s in y.states:
            total[s] += prob(theta, y) * reward[y.tokens]
            mass[s] += prob(theta, y)
    return total / mass
