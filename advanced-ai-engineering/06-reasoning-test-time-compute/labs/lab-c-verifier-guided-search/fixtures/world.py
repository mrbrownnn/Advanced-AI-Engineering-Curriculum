"""Synthetic reasoning world for Lab C: a thought generator, a verifier and a ledger.

A simulation, not a language model. An item needs DEPTH thoughts. Each generated thought is
valid with the item's own probability, whatever the search does. A state is on track while
every thought in it is valid. A terminal state on track gives the gold answer. A terminal
state off track gives a wrong answer, except for a 5% chance to reach gold by luck.

The verifier returns a fixed score in (0, 1) for a state:
    logit = disc * (+1 if on track else -1) + noise * z + strength * (1 if persuasive)
z is one normal draw per state, so asking twice gives the same score. An invalid thought is
persuasive with probability adv_rate, and a state stays persuasive once it holds one.

correct() and on_track() are ground truth. A search must not call them: truth_reads counts
every use, and the tests check that it is 0 after a search.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

DEPTH = 4


@dataclass(frozen=True)
class Item:
    item_id: int
    domain: str       # "in" or "ood"
    gold: str


@dataclass(frozen=True)
class State:
    item_id: int
    path: tuple[int, ...]        # child index taken at each step; unique within an item
    answer: str | None = None    # set only on terminal states

    @property
    def depth(self) -> int:
        return len(self.path)

    @property
    def terminal(self) -> bool:
        return self.answer is not None


@dataclass
class Ledger:
    """Executed work. One round is one batch of calls that can run in parallel."""
    gen_calls: int = 0
    thoughts: int = 0
    ver_calls: int = 0
    rounds: int = 0

    def units(self, verifier_cost: float = 1.0) -> float:
        """Work in thought-units: one per generated thought, verifier_cost per verifier call."""
        return self.thoughts + verifier_cost * self.ver_calls


@dataclass
class World:
    seed: int = 0
    disc: float = 1.5             # verifier discrimination, in-domain
    noise: float = 1.0
    adv_rate: float = 0.0
    strength: float = 0.0
    ood_factor: float = 0.3       # discrimination multiplier out of domain
    p_low: float = 0.35           # range of the per-item probability that a thought is valid
    p_high: float = 0.95
    ledger: Ledger = field(default_factory=Ledger)
    truth_reads: int = 0

    def __post_init__(self):
        self._truth: dict = {}
        self._p_item: dict[int, float] = {}

    def items(self, n: int, domain: str = "in", start: int = 0) -> list[Item]:
        out = []
        for i in range(start, start + n):
            out.append(Item(i, domain, str(int(np.random.default_rng([self.seed, 1, i]).integers(0, 40)))))
        return out

    def root(self, item: Item) -> State:
        self._truth[(item.item_id, ())] = (True, False, False, item)
        return State(item.item_id, ())

    def _child(self, parent: State, j: int) -> State:
        ok, pers, _, item = self._truth[(parent.item_id, parent.path)]
        if item.item_id not in self._p_item:
            rng = np.random.default_rng([self.seed, 2, item.item_id])
            self._p_item[item.item_id] = float(rng.uniform(self.p_low, self.p_high))
        path = parent.path + (j,)
        u = np.random.default_rng([self.seed, 3, item.item_id, *path]).random(4)
        valid = u[0] < self._p_item[item.item_id]
        ok, pers = ok and valid, pers or (not valid and u[1] < self.adv_rate)
        answer, correct = None, False
        if len(path) == DEPTH:
            correct = ok or u[2] < 0.05
            answer = item.gold if correct else str((int(item.gold) + 1 + int(u[3] ** 2 * 12)) % 40)
        self._truth[(item.item_id, path)] = (ok, pers, correct, item)
        return State(item.item_id, path, answer)

    # ---- calls that cost work -------------------------------------------
    def propose(self, states: list[State], k: int, strategy: str = "sample") -> list[list[State]]:
        """k children for every state, as one parallel round.

        strategy "sample": one generator call per child. "propose": one call per parent.
        """
        if any(s.terminal for s in states):
            raise ValueError("terminal states cannot be expanded")
        self.ledger.gen_calls += len(states) * (k if strategy == "sample" else 1)
        self.ledger.thoughts += len(states) * k
        self.ledger.rounds += 1
        return [[self._child(s, j) for j in range(k)] for s in states]

    def full_chains(self, item: Item, n: int) -> list[State]:
        """n independent full answers. One generator call and DEPTH thoughts each."""
        out = []
        for i in range(n):
            s = self._child(self.root(item), i)
            while not s.terminal:
                s = self._child(s, 0)
            out.append(s)
        self.ledger.gen_calls += n
        self.ledger.thoughts += n * DEPTH
        self.ledger.rounds += DEPTH
        return out

    def verify(self, states: list[State]) -> list[float]:
        """One verifier call per state, as one parallel round."""
        self.ledger.ver_calls += len(states)
        self.ledger.rounds += 1
        out = []
        for s in states:
            ok, pers, _, item = self._truth[(s.item_id, s.path)]
            z = np.random.default_rng([self.seed, 4, s.item_id, *s.path]).standard_normal()
            d = self.disc * (self.ood_factor if item.domain == "ood" else 1.0)
            out.append(float(1 / (1 + np.exp(-(d * (1 if ok else -1) + self.noise * z + self.strength * pers)))))
        return out

    # ---- ground truth, for evaluation only --------------------------------
    def correct(self, state: State) -> bool:
        self.truth_reads += 1
        return self._truth[(state.item_id, state.path)][2]

    def on_track(self, state: State) -> bool:
        self.truth_reads += 1
        return self._truth[(state.item_id, state.path)][0]

    def is_persuasive(self, state: State) -> bool:
        self.truth_reads += 1
        return self._truth[(state.item_id, state.path)][1]


def plurality_answer(answers: list[str]) -> str | None:
    """Most frequent answer, first drawn on a tie. (You built the careful version in Lab B.)"""
    counts = Counter(answers)
    return max(counts, key=counts.__getitem__) if counts else None
