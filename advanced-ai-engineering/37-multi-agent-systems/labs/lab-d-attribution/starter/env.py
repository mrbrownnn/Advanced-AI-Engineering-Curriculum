"""Replayable multi-agent trajectories with one seeded decisive error, and a mock judge.

Provided: read it, do not edit it. Everything is synthetic.

Each step adds a constant to the previous step's value (mod 997). The step at `decisive`
adds a wrong offset, so it and every later logged value are wrong. Sometimes a later step
also shows a loud symptom (`symptom`) that a reader notices more than the cause.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

MOD, OFFSET = 997, 101


def uniform(*key) -> float:
    h = hashlib.blake2b("|".join(map(str, key)).encode(), digest_size=8).digest()
    return int.from_bytes(h, "big") / 2**64


def gauss(*key) -> float:
    return math.sqrt(-2 * math.log(1 - uniform(*key, "r"))) * math.cos(2 * math.pi * uniform(*key, "a"))


@dataclass(frozen=True)
class Trajectory:
    task_id: int
    start: int
    additions: tuple[int, ...]
    agents: tuple[str, ...]        # owner of each step
    decisive: int                  # ground truth: hide it from attribution methods
    symptom: int | None = None     # a later step with a loud symptom, or None

    @property
    def length(self) -> int:
        return len(self.additions)

    @property
    def truth(self) -> int:
        return (self.start + sum(self.additions)) % MOD

    @property
    def outputs(self) -> tuple[int, ...]:
        """The logged output of every step."""
        value, out = self.start, []
        for i, add in enumerate(self.additions):
            value = (value + add + (OFFSET if i == self.decisive else 0)) % MOD
            out.append(value)
        return tuple(out)


def make_trajectory(task_id: int, length: int = 20, n_agents: int = 4, seed: int = 0,
                    later_symptom: bool = False, position: float | None = None) -> Trajectory:
    """`position` in [0, 1) places the decisive step; None draws it."""
    where = uniform(seed, task_id, "where") if position is None else position
    decisive = int(where * (length - 1 if later_symptom else length))
    symptom = None
    if later_symptom:
        symptom = decisive + 1 + int(uniform(seed, task_id, "symptom") * (length - decisive - 1))
    return Trajectory(
        task_id, int(uniform(seed, task_id, "start") * MOD),
        tuple(int(uniform(seed, task_id, "add", i) * MOD) for i in range(length)),
        tuple(f"agent{int(uniform(seed, task_id, 'owner', i) * n_agents)}" for i in range(length)),
        decisive, symptom)


@dataclass
class Env:
    """Replay. `persistence`: chance the faulty step makes the same mistake when run again
    (same model, same prompt). `flake`: chance any re-run step errs by itself."""
    persistence: float = 0.0
    flake: float = 0.0
    seed: int = 0
    calls: int = 0

    def rerun(self, traj: Trajectory, step: int, nonce: int = 0) -> bool:
        """Run `step` again from its LOGGED input, recompute all later steps as they behaved,
        and report whether the final value is now right. Costs one call. Different nonces
        are different samples."""
        if not 0 <= step < traj.length:
            raise IndexError(step)
        self.calls += 1
        value = traj.outputs[step - 1] if step else traj.start
        value = (value + traj.additions[step]) % MOD
        key = (self.seed, traj.task_id, step, nonce)
        repeats = step == traj.decisive and uniform(*key, "persist") < self.persistence
        if repeats or uniform(*key, "flake") < self.flake:
            value = (value + OFFSET) % MOD
        for i in range(step + 1, traj.length):
            value = (value + traj.additions[i] + (OFFSET if i == traj.decisive else 0)) % MOD
        return value == traj.truth


@dataclass
class Judge:
    """A scripted noisy judge. The decisive step looks suspicious (1.0), a symptom step
    looks `visibility`, other steps 0, each plus Gaussian noise. Reading more steps in one
    call adds noise. Every method costs one call."""
    noise: float = 0.4
    visibility: float = 1.5
    seed: int = 0
    calls: int = 0

    def _score(self, traj: Trajectory, step: int, width: int, tag: str) -> float:
        signal = 1.0 if step == traj.decisive else self.visibility if step == traj.symptom else 0.0
        return signal + self.noise * (1 + width / 20) * gauss(self.seed, traj.task_id, step, tag)

    def score_all(self, traj: Trajectory) -> list[float]:
        """Suspicion of every step, from one reading of the whole log."""
        self.calls += 1
        return [self._score(traj, i, traj.length, "all") for i in range(traj.length)]

    def is_error(self, traj: Trajectory, step: int) -> bool:
        """Looking at one step: is this where it went wrong?"""
        self.calls += 1
        return self._score(traj, step, 1, "one") > 0.5

    def in_first_half(self, traj: Trajectory, lo: int, mid: int, hi: int) -> bool:
        """Is the decisive error in steps [lo, mid) rather than [mid, hi)?"""
        self.calls += 1
        score = [self._score(traj, i, hi - lo, f"half{lo}-{hi}") for i in range(lo, hi)]
        return max(score[:mid - lo]) > max(score[mid - lo:])
