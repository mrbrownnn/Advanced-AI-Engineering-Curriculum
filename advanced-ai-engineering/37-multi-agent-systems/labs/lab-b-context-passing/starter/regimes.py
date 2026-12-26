"""The five context regimes. You write these.

A run has `m` workers that act once each. Each worker's trace (its messages) is given.
You decide what every call reads and what the final agent can see.

regime        who calls                          what a worker reads   what is appended to the state
forward_all   workers in a chain, then a writer  the whole state       the worker's whole trace
full_history  supervisor, worker, ... supervisor the whole state       whole trace + transfer_back(name)
last_message  same as full_history               the whole state       returned tail + transfer_back(name)
isolated      same as full_history               only its argument     returned tail only
summarized    workers in a chain, then a writer  task + one summary    a NEW summary replaces the old one

- The state starts as [task]. Worker j is named "worker{j}"; the others "supervisor"/"writer".
- A call's input tokens are the tokens of what it reads at that moment, before its own append.
- The supervisor calls once before each worker and once at the end.
- "returned tail": the worker's last message; the last TWO if the last one is a tool output.
- summarized: after worker j, summary = transcript.summarize(old summary + trace, facts,
  summary_tokens, seed). The writer reads [task, summary].
- final_view: everything the last call reads, in order.
"""
from __future__ import annotations

from dataclasses import dataclass

from transcript import Message, summarize, tokens_of, transfer_back  # noqa: F401

REGIMES = ("forward_all", "full_history", "last_message", "isolated", "summarized")


@dataclass(frozen=True)
class Run:
    calls: tuple[tuple[str, int], ...]      # (agent, input tokens), in call order
    final_view: tuple[Message, ...]

    @property
    def input_tokens(self) -> int:
        return sum(t for _, t in self.calls)


def returned_tail(trace: list[Message]) -> list[Message]:
    """The part of a worker's trace that comes back under the `last_message` rule."""
    raise NotImplementedError("HINT: what if the worker stopped right after a tool answered?")


def run_regime(regime: str, task: Message, traces, *, arg_tokens: int = 300,
               summary_tokens: int = 200, facts=(), seed: int = 0) -> Run:
    """Run one regime over the worker traces. ValueError for an unknown regime."""
    raise NotImplementedError("HINT: the module docstring is the table to implement")


def supervisor_input(s0: int, d: int, m: int) -> int:
    """N_s of Lesson 37.3: supervisor input tokens over m rounds that each append d."""
    raise NotImplementedError("HINT: how many times does the supervisor read the state?")


def worker_input(s0: int, d: int, m: int) -> int:
    """N_w of Lesson 37.3."""
    raise NotImplementedError("HINT: worker j reads the state before its own append")


def remove_all_tools(messages) -> list[Message]:
    """Drop every tool call and tool output; keep the rest in order."""
    raise NotImplementedError("HINT: filter on the message kind")


def recall(view, facts) -> float:
    """Share of `facts` that appear verbatim in the text of any message in `view`."""
    raise NotImplementedError("HINT: a fact counts only if its exact string survives")


def verifiability(view, cited) -> float:
    """Share of `cited` facts whose SOURCE (a tool output holding it) is in `view`.

    Raise ValueError when nothing was cited.
    """
    raise NotImplementedError("HINT: repeating a claim is different from being able to check it")
