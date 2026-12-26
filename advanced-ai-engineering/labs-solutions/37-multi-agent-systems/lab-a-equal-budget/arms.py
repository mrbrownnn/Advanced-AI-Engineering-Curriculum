"""Reference: the four arms."""
from __future__ import annotations

import math
from dataclasses import dataclass

from world import (ANSWER, DOC, HANDOFF, PLAN_THINKING, QUESTION, SYNTH_THINKING, Call, Task,
                   World, uniform)


@dataclass(frozen=True)
class Outcome:
    task_id: int
    success: bool
    calls: tuple[Call, ...]
    wall_s: float

    @property
    def tokens(self) -> int:
        return sum(c.tokens for c in self.calls)


def sas_input(task: Task) -> int:
    return QUESTION + task.m * DOC


def _one_call_answer(world: World, task: Task, call: Call, sample: str) -> list[bool]:
    per = call.thinking / task.m
    return [world.attempt(task, i, sample, per, call.input_tokens) for i in range(task.m)]


def _vote(answers: list[list[bool]]) -> list[bool]:
    return [sum(col) * 2 > len(col) for col in zip(*answers)]


def _finish(task, ok, calls, wall=None) -> Outcome:
    calls = tuple(calls)
    return Outcome(task.task_id, all(ok), calls, sum(c.seconds for c in calls) if wall is None else wall)


def run_sas_native(world: World, task: Task, thinking: int = 1500) -> Outcome:
    call = world.call("solo", sas_input(task), thinking, task.m * ANSWER)
    return _finish(task, _one_call_answer(world, task, call, "solo0"), [call])


def run_sas_matched(world: World, task: Task, target_tokens: int) -> Outcome:
    fixed = sas_input(task) + task.m * ANSWER
    if target_tokens <= fixed:
        raise ValueError("target is below the cost of one call")
    first = world.call("solo", sas_input(task), target_tokens - fixed, task.m * ANSWER)
    calls = [first]
    if first.thinking < first.requested_thinking:
        cap = first.thinking
        k = math.ceil(target_tokens / (fixed + cap))
        k += 1 - k % 2  # odd, so a vote cannot tie
        # every sample thinks as long as the service allows: a starved sample would vote too
        calls += [world.call("solo", sas_input(task), cap, task.m * ANSWER) for _ in range(k - 1)]
    answers = [_one_call_answer(world, task, c, f"solo{j}") for j, c in enumerate(calls)]
    return _finish(task, _vote(answers), calls)


def run_orchestrator(world: World, task: Task, n_workers: int, budget: int) -> Outcome:
    w = min(n_workers, task.m)
    shares = [list(range(task.m))[i * task.m // w:(i + 1) * task.m // w] for i in range(w)]
    inputs = [QUESTION + len(s) * DOC + (HANDOFF if task.chain and s[0] > 0 else 0) for s in shares]
    lead_out = ANSWER
    synth_in = QUESTION + task.m * ANSWER
    fixed = (QUESTION + PLAN_THINKING + lead_out) + sum(inputs) + task.m * ANSWER + (
        synth_in + SYNTH_THINKING + lead_out)
    per = (budget - fixed) // task.m
    if per <= 0:
        raise ValueError("budget does not cover the coordination and reading cost")
    plan = world.call("lead", QUESTION, PLAN_THINKING, lead_out)
    workers, ok = [], []
    for j, share in enumerate(shares):
        call = world.call(f"worker{j}", inputs[j], per * len(share), len(share) * ANSWER)
        workers.append(call)
        each = call.thinking / len(share)
        for i in share:
            right = world.attempt(task, i, f"worker{j}", each, call.input_tokens)
            if task.chain and j > 0 and i == share[0] and world.dropped(task, i):
                right = False
            ok.append(right)
    synth = world.call("lead", synth_in, SYNTH_THINKING, lead_out)
    durations = [c.seconds for c in workers]
    middle = sum(durations) if task.chain else max(durations)
    return _finish(task, ok, [plan, *workers, synth], plan.seconds + middle + synth.seconds)


def run_debate(world: World, task: Task, n_agents: int, budget: int, rounds: int = 1,
               conformity: float = 0.5) -> Outcome:
    r_later = rounds if n_agents > 1 else 0
    out = task.m * ANSWER
    later_in = sas_input(task) + n_agents * out
    fixed = n_agents * (sas_input(task) + out) + n_agents * r_later * (later_in + out)
    per_call = (budget - fixed) // (n_agents * (r_later + 1))
    if per_call <= 0:
        raise ValueError("budget does not cover the reading cost")
    calls, previous, wall = [], None, 0.0
    for r in range(r_later + 1):
        answers, round_calls = [], []
        for a in range(n_agents):
            call = world.call(f"debater{a}", sas_input(task) if r == 0 else later_in, per_call, out)
            round_calls.append(call)
            fresh = _one_call_answer(world, task, call, f"debater{a}r{r}")
            if r:
                majority = _vote(previous)
                fresh = [majority[i] if uniform(world.seed, task.task_id, i, a, r, "copy") < conformity
                         else x for i, x in enumerate(fresh)]
            answers.append(fresh)
        previous = answers
        calls += round_calls
        wall += max(c.seconds for c in round_calls)
    return _finish(task, _vote(previous), calls, wall)
