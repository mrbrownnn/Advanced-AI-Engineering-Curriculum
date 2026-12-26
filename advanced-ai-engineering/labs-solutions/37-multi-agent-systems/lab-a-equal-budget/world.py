"""Scripted, seeded solver with explicit token costs. Provided: read it, do not edit it.

Everything here is a SIMULATION. No number it produces describes a real model.

A task has `m` subtasks. The task succeeds only if every subtask is right.

One attempt at one subtask is right with probability

    p = sigmoid(skill + THINK_GAIN * ln(thinking / 1000) - load_penalty * context / 10000)

`thinking` is the thinking tokens given to that subtask and `context` is the input tokens
of the call. So more thinking helps and a longer context hurts. `load_penalty=0` means a
long context costs nothing but money.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

THINK_GAIN = 0.8
QUESTION = 300        # tokens: the task statement
DOC = 2000            # tokens: source material for ONE subtask
ANSWER = 200          # tokens: the written result of ONE subtask
HANDOFF = 300         # tokens: summary a worker receives about earlier chain steps
PLAN_THINKING = 300   # thinking tokens for the lead's plan call
SYNTH_THINKING = 300  # thinking tokens for the lead's synthesis call
TOKENS_PER_SECOND = 100.0  # generation speed used for simulated wall time


@dataclass(frozen=True)
class Setup:
    skill: float = 0.5
    load_penalty: float = 0.5
    handoff_loss: float = 0.10     # chance a needed chain detail is dropped at one boundary
    shared_error: float = 0.5      # chance an attempt reuses the outcome common to all attempts
    thinking_cap: int | None = None  # the service silently never thinks longer than this per call


@dataclass(frozen=True)
class Task:
    task_id: int
    chain: bool        # True: step i needs the result of step i-1. False: independent subtasks.
    m: int = 5


@dataclass(frozen=True)
class Call:
    """Usage record the service returns. `thinking` is what was really spent."""
    agent: str
    input_tokens: int
    requested_thinking: int
    thinking: int
    output_tokens: int

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.thinking + self.output_tokens

    @property
    def seconds(self) -> float:
        return (self.thinking + self.output_tokens) / TOKENS_PER_SECOND


def uniform(*key) -> float:
    """A reproducible uniform [0, 1) number for a key. Same key, same number."""
    h = hashlib.blake2b("|".join(map(str, key)).encode(), digest_size=8).digest()
    return int.from_bytes(h, "big") / 2**64


@dataclass
class World:
    setup: Setup = field(default_factory=Setup)
    seed: int = 0

    def call(self, agent: str, input_tokens: int, thinking: int, output_tokens: int) -> Call:
        """Make one model call and get its usage record. Thinking above the cap is cut."""
        if thinking <= 0:
            raise ValueError("a call needs a positive thinking budget")
        cap = self.setup.thinking_cap
        used = thinking if cap is None else min(thinking, cap)
        return Call(agent, int(input_tokens), int(thinking), int(used), int(output_tokens))

    def p_correct(self, thinking: float, context: float) -> float:
        s = self.setup
        x = s.skill + THINK_GAIN * math.log(thinking / 1000.0) - s.load_penalty * context / 10000.0
        return 1.0 / (1.0 + math.exp(-x))

    def attempt(self, task: Task, subtask: int, sample: str, thinking: float, context: float) -> bool:
        """Is this attempt right? `sample` names the attempt; different names are new draws."""
        k = (self.seed, task.task_id, int(task.chain), subtask)
        common = uniform(*k, sample, "which") < self.setup.shared_error
        u = uniform(*k, "common") if common else uniform(*k, sample, "own")
        return u < self.p_correct(thinking, context)

    def dropped(self, task: Task, subtask: int) -> bool:
        """Chain tasks only: is the detail needed by `subtask` lost at the boundary before it?"""
        return uniform(self.seed, task.task_id, subtask, "drop") < self.setup.handoff_loss
