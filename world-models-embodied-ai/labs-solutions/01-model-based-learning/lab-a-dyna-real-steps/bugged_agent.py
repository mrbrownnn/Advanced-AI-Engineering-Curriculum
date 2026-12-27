"""A compact Dyna-Q agent for deterministic grids.

The model lives in flat arrays, one slot per (state, action), and keeps the latest
outcome. Same interface as DynaQ, so runner.train() accepts it.
"""
from __future__ import annotations

import random


class ArrayDyna:
    def __init__(self, n_states: int, n_actions: int, n_planning: int, alpha: float = 0.1,
                 gamma: float = 0.95, epsilon: float = 0.1, seed: int = 0):
        self.Q = [[0.0] * n_actions for _ in range(n_states)]
        self.n_actions, self.n_planning = n_actions, n_planning
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon
        self.reward_of = [0.0] * (n_states * n_actions)
        self.next_of = [0] * (n_states * n_actions)
        self.done_of = [False] * (n_states * n_actions)
        self.seen: list[int] = []
        self._is_seen = [False] * (n_states * n_actions)
        self.rng = random.Random(seed)
        self.updates = 0

    def act(self, state: int) -> int:
        row = self.Q[state]
        if self.rng.random() < self.epsilon:
            return self.rng.randrange(self.n_actions)
        best = max(row)
        return self.rng.choice([a for a, q in enumerate(row) if q == best])

    def _backup(self, slot: int, reward: float, next_state: int, done: bool) -> None:
        row, action = self.Q[slot // self.n_actions], slot % self.n_actions
        future = 0.0 if done else self.gamma * max(self.Q[next_state])
        row[action] += self.alpha * (reward + future - row[action])
        self.updates += 1

    def learn(self, state: int, action: int, reward: float, next_state: int, done: bool) -> None:
        slot = state * self.n_actions + action
        self._backup(slot, reward, next_state, done)
        self.reward_of[slot], self.next_of[slot], self.done_of[slot] = reward, next_state, done
        if not self._is_seen[slot]:
            self._is_seen[slot] = True
            self.seen.append(slot)
        for slot in self.rng.choices(self.seen, k=self.n_planning):
            self._backup(slot, self.reward_of[slot], self.next_of[slot], self.done_of[slot])
