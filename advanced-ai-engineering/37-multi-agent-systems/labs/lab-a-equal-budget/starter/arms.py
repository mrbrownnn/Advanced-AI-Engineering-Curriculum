"""The four arms. You write these. `world.py` is the scripted solver they call.

Common rules
- Every model call goes through `world.call(...)`. Read usage from the record it returns:
  `call.thinking` is what was spent, `call.requested_thinking` is what you asked for.
- A call that answers several subtasks splits its (measured) thinking evenly over them.
  Ask `world.attempt(task, i, sample, thinking_for_i, call.input_tokens)` whether subtask
  `i` is right. `sample` is a string naming the attempt; reuse of a name repeats a draw.
  Use "solo0", "solo1", ... for single-agent samples, "worker0", ... for workers and
  "debater{a}r{r}" for debater a in round r.
- A vote is a strict majority per subtask. A tie counts as wrong.
- A task succeeds only if every subtask is right.
"""
from __future__ import annotations

from dataclasses import dataclass

from world import (ANSWER, DOC, HANDOFF, PLAN_THINKING, QUESTION, SYNTH_THINKING, Call, Task,  # noqa: F401
                   World, uniform)


@dataclass(frozen=True)
class Outcome:
    task_id: int
    success: bool
    calls: tuple[Call, ...]
    wall_s: float            # simulated critical-path seconds

    @property
    def tokens(self) -> int:
        return sum(c.tokens for c in self.calls)


def sas_input(task: Task) -> int:
    """Input tokens of a single agent: the question plus the material of every subtask."""
    return QUESTION + task.m * DOC


def run_sas_native(world: World, task: Task, thinking: int = 1500) -> Outcome:
    """One call, default thinking. Output is ANSWER tokens per subtask."""
    raise NotImplementedError("HINT: one call reads everything and answers every subtask")


def run_sas_matched(world: World, task: Task, target_tokens: int) -> Outcome:
    """A single agent that SPENDS about `target_tokens`, measured.

    Same tools and same context as the native agent. It may think longer, and it may
    sample the whole task several times and vote. It must reach the target even when the
    service cuts long thinking without saying so. Extra samples are independent calls
    ("solo1", "solo2", ...); use an odd number of samples.
    Never spend less than 98% of the target. Every call re-reads the context and the vote
    needs an odd count, so you may overshoot, by less than the cost of two capped calls.
    Under a cap, give every sample the full cap. A starved sample still gets a vote.
    Raise ValueError if the target is below the cost of reading and answering once.
    """
    raise NotImplementedError("HINT: compare what you asked for with what the usage record says you got")


def run_orchestrator(world: World, task: Task, n_workers: int, budget: int) -> Outcome:
    """A lead plans, up to `n_workers` workers solve, the lead synthesizes. Total = `budget`.

    Calls, in this order, with these tokens (input / thinking / output):
      plan       QUESTION / PLAN_THINKING / ANSWER                      agent "lead"
      worker j   QUESTION + DOC*share (+ HANDOFF) / rest / ANSWER*share agent "worker{j}"
      synthesis  QUESTION + ANSWER*m / SYNTH_THINKING / ANSWER          agent "lead"

    - w = min(n_workers, m). Worker j gets subtasks floor(j*m/w) .. floor((j+1)*m/w)-1.
    - In a chain task every worker except the first also reads HANDOFF tokens, and the
      FIRST subtask of its share fails if `world.dropped(task, i)` is true.
    - Workers split what is left of `budget` evenly per subtask (integer division).
      Raise ValueError if nothing is left.
    - wall_s: independent workers run at the same time; chain workers run one by one.
    """
    raise NotImplementedError("HINT: subtract every token that is not worker thinking before you split")


def run_debate(world: World, task: Task, n_agents: int, budget: int, rounds: int = 1,
               conformity: float = 0.5) -> Outcome:
    """`n_agents` answer the whole task, then read all answers and revise for `rounds` rounds.

    - Round 0 input: sas_input(task). Later input: sas_input(task) + n_agents * m * ANSWER.
      Output is m * ANSWER. Every call gets the same thinking; the total is `budget`.
    - In a later round, each agent copies the previous round's vote on subtask i when
      `uniform(world.seed, task.task_id, i, a, r, "copy") < conformity`, and otherwise
      makes a new attempt.
    - The result is the vote over the last round. One agent means no revision rounds.
    - Calls of one round run at the same time. Raise ValueError if the budget is too small.
    """
    raise NotImplementedError("HINT: later rounds read every earlier answer, so they cost more")
