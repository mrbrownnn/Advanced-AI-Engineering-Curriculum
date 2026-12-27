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
        raise NotImplementedError("HINT: a pair joins self.pairs once, however often it is visited. The window drops the oldest outcome.")

    def probability(self, state: int, action: int, next_state: int) -> float | None:
        """N(s, a, s') / N(s, a) over the stored outcomes. None if the pair was never observed."""
        raise NotImplementedError("HINT: a count divided by a count. What do you know about a pair with no visits?")

    def sample(self, rng: random.Random) -> tuple[int, int, float, int, bool]:
        """One imagined transition (state, action, reward, next_state, done).

        The pair is uniform over observed pairs. Its outcome follows the empirical
        distribution of that pair.
        """
        raise NotImplementedError("HINT: two random choices: which observed pair, then which of its outcomes.")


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
        raise NotImplementedError("HINT: nothing follows a terminal transition, whatever next_state says.")

    def learn(self, state: int, action: int, reward: float, next_state: int, done: bool) -> None:
        """Use one REAL transition: direct update, model update, then n_planning imagined updates."""
        raise NotImplementedError("HINT: one real transition is used twice: for direct RL and for model learning. Then plan.")
