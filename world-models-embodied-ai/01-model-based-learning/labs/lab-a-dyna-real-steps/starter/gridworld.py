"""Provided. A small gridworld with slip, a mid-run map change, and exact evaluation.

Maps are lists of strings: S start, # wall, . floor, G exit worth 1.0, g exit worth 0.3.
Every other move pays 0. Actions: 0 up, 1 right, 2 down, 3 left. A move into a wall or
off the map leaves the state unchanged.
"""
from __future__ import annotations

import random

import numpy as np

MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))
EXIT_REWARD = {"G": 1.0, "g": 0.3}

GAP_RIGHT = [".........",
             ".........",
             "........G",
             "########.",
             ".........",
             "...S....."]
# The same map with the opening moved three cells to the left. The shortest path keeps its length.
GAP_MOVED = [".........",
             ".........",
             "........G",
             "#####.###",
             ".........",
             "...S....."]


class Grid:
    """step() counts real steps. With `new_map`, the walls change before real step
    `change_at` (0-based) and the agent is not told."""

    def __init__(self, rows, slip: float = 0.0, new_map=None, change_at: int | None = None, seed: int = 0):
        self.rows, self.slip = rows, slip
        self.new_map, self.change_at = new_map, change_at
        self.height, self.width = len(rows), len(rows[0])
        self.n_states, self.n_actions = self.height * self.width, 4
        self.start = "".join(rows).index("S")
        self.rng = random.Random(seed)
        self.state, self.real_steps = self.start, 0

    def move(self, state: int, action: int) -> tuple[int, float, bool]:
        """Outcome of one intended direction, without slip: (cell reached, reward, done)."""
        r, c = divmod(state, self.width)
        dr, dc = MOVES[action]
        nr, nc = r + dr, c + dc
        if not (0 <= nr < self.height and 0 <= nc < self.width) or self.rows[nr][nc] == "#":
            nr, nc = r, c
        cell = self.rows[nr][nc]
        return nr * self.width + nc, EXIT_REWARD.get(cell, 0.0), cell in EXIT_REWARD

    def step(self, action: int) -> tuple[int, float, bool]:
        """One real step: (next_state, reward, done).

        With probability `slip` the move goes in one of the three other directions.
        The environment resets itself: when done is True, next_state is already the
        start state of the next episode.
        """
        if self.new_map is not None and self.real_steps == self.change_at:
            self.rows = self.new_map
            if self.rows[self.state // self.width][self.state % self.width] == "#":
                self.state = self.start
        if self.slip and self.rng.random() < self.slip:
            action = self.rng.choice([a for a in range(4) if a != action])
        cell, reward, done = self.move(self.state, action)
        self.state = self.start if done else cell
        self.real_steps += 1
        return self.state, reward, done

    # Exact evaluation. It reads the true map, so it costs no real steps and has no noise.

    def _tables(self):
        """P[s, a, s'] without the exits (probability 0 after done) and mean reward R[s, a]."""
        P = np.zeros((self.n_states, 4, self.n_states))
        R = np.zeros((self.n_states, 4))
        for s in range(self.n_states):
            for a in range(4):
                for b in range(4):
                    p = 1 - self.slip if a == b else self.slip / 3
                    cell, reward, done = self.move(s, b)
                    R[s, a] += p * reward
                    if not done:
                        P[s, a, cell] += p
        return P, R

    def greedy_return(self, Q, gamma: float) -> float:
        """Expected discounted return from the start of the policy that is greedy in Q.
        Tied actions are equally likely."""
        if getattr(self, "_cached_for", None) is not self.rows:
            self._cache, self._cached_for = self._tables(), self.rows
        P, R = self._cache
        Q = np.asarray(Q)
        pi = (Q == Q.max(1, keepdims=True)).astype(float)
        pi /= pi.sum(1, keepdims=True)
        A = np.eye(self.n_states) - gamma * np.einsum("sa,sat->st", pi, P)
        return float(np.linalg.solve(A, (pi * R).sum(1))[self.start])

    def best_return(self, gamma: float) -> float:
        """Optimal expected return from the start on the current map (value iteration)."""
        P, R = self._tables()
        V = np.zeros(self.n_states)
        for _ in range(1000):
            V = (R + gamma * P @ V).max(1)
        return float(V[self.start])
