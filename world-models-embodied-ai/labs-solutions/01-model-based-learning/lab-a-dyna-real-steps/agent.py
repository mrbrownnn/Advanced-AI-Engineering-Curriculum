"""Tabular Dyna-Q (Lessons WM1.1 and WM1.2). With n_planning = 0 it is Q-learning."""
from __future__ import annotations

import random


class TabularModel:
    """Learned P(s', r, done | s, a), stored as the observed outcomes of each pair.

    An outcome is the tuple (reward, next_state, done). `window` keeps only the most
    recent `window` outcomes of each pair; None keeps all of them.
    """

    def __init__(self, window: int | None = None):
        self.window = window
        self.outcomes: dict[tuple[int, int], list] = {}   # (state, action) -> outcomes, oldest first
        self.pairs: list[tuple[int, int]] = []            # observed pairs, each listed once

    def observe(self, state: int, action: int, reward: float, next_state: int, done: bool) -> None:
        """Record one real transition."""
        key = (state, action)
        if key not in self.outcomes:
            self.outcomes[key] = []
            self.pairs.append(key)
        seen = self.outcomes[key]
        seen.append((reward, next_state, done))
        if self.window is not None and len(seen) > self.window:
            del seen[0]

    def probability(self, state: int, action: int, next_state: int) -> float | None:
        """N(s, a, s') / N(s, a) over the stored outcomes. None if the pair was never observed."""
        seen = self.outcomes.get((state, action))
        if not seen:
            return None
        return sum(o[1] == next_state for o in seen) / len(seen)

    def sample(self, rng: random.Random) -> tuple[int, int, float, int, bool]:
        """One imagined transition (state, action, reward, next_state, done).

        The pair is uniform over observed pairs. Its outcome follows the empirical
        distribution of that pair.
        """
        key = rng.choice(self.pairs)
        return (*key, *rng.choice(self.outcomes[key]))


class DynaQ:
    def __init__(self, n_states: int, n_actions: int, n_planning: int, alpha: float = 0.1,
                 gamma: float = 0.95, epsilon: float = 0.1, window: int | None = None, seed: int = 0):
        self.Q = [[0.0] * n_actions for _ in range(n_states)]
        self.n_planning, self.alpha, self.gamma, self.epsilon = n_planning, alpha, gamma, epsilon
        self.model = TabularModel(window)
        self.rng = random.Random(seed)
        self.updates = 0          # value updates, direct and imagined

    def act(self, state: int) -> int:
        """Epsilon-greedy. Tied best actions are equally likely."""
        row = self.Q[state]
        if self.rng.random() < self.epsilon:
            return self.rng.randrange(len(row))
        best = max(row)
        return self.rng.choice([a for a, q in enumerate(row) if q == best])

    def update(self, state: int, action: int, reward: float, next_state: int, done: bool) -> None:
        """One Q-learning update of Q[state][action]. Adds 1 to self.updates."""
        target = reward if done else reward + self.gamma * max(self.Q[next_state])
        self.Q[state][action] += self.alpha * (target - self.Q[state][action])
        self.updates += 1

    def learn(self, state: int, action: int, reward: float, next_state: int, done: bool) -> None:
        """Use one REAL transition: direct update, model update, then n_planning imagined updates."""
        self.update(state, action, reward, next_state, done)
        if self.n_planning:
            self.model.observe(state, action, reward, next_state, done)
            for _ in range(self.n_planning):
                self.update(*self.model.sample(self.rng))
