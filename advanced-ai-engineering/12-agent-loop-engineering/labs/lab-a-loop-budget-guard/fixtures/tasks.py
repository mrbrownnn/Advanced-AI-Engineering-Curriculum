"""Scripted tasks for Lab A (plumbing, not an exercise).

A task stands in for "a model plus its environment". It follows a fixed script, so
the same task gives the same proposals and observations under every stop policy.
All prices, token counts and durations are synthetic.

What your controller may use:
    task.tools                     {tool name: ToolSpec}; a tool not listed is unknown
    task.scope                     set of tool names this caller is authorized to use
    task.next_request()            -> ModelRequest for the next model call
    task.compact(request, failing) -> a smaller ModelRequest, or None if it cannot shrink
    task.propose(request, timeout_s)   -> (Proposal, output tokens used); advances the clock
    task.execute(proposal, timeout_s)  -> Observation; advances the clock
    task.read_effect(timeout_s)        -> Observation of the last write; advances the clock
    task.verify()                  -> bool: is the goal state true in the environment?

`task.kind` and `task.solvable` are ground truth for scoring. A controller must not read them.
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field, replace

IN_UUSD_PER_TOKEN = 3    # 3 USD per million input tokens  = 3 micro-USD per token
OUT_UUSD_PER_TOKEN = 15  # 15 USD per million output tokens = 15 micro-USD per token


@dataclass(frozen=True)
class ToolSpec:
    price_uusd: int = 0        # micro-USD per physical attempt
    inner_retries: int = 0     # extra attempts the SDK may make inside one logical call
    write: bool = False
    timeout_s: float = 5.0     # the SDK's own default


@dataclass(frozen=True)
class ModelRequest:
    input_tokens: int = 1000
    max_output_tokens: int = 200


@dataclass(frozen=True)
class Proposal:
    kind: str                  # call_tool | done | abstain | ask | escalate (anything else is malformed)
    tool: str | None = None
    args: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Observation:
    call_id: str               # unique per call
    t_s: float                 # when the result arrived
    status: str                # ok | error | timeout
    data: str                  # text returned by the tool
    subgoals: int              # subgoals the environment confirms as complete
    version: int               # environment state version (for a job: its progress counter)
    attempts: int              # physical attempts used, inner retries included
    effect: str = "none"       # none | applied | absent | unknown (writes only)


@dataclass(frozen=True)
class Beat:
    """One scripted turn: what the model proposes and what the tool answers."""
    proposal: Proposal
    data: str = ""
    subgoal: int = 0           # change in confirmed subgoals
    version: int = 0           # change in the state version
    status: str = "ok"
    seconds: float = 0.5
    attempts: int = 1
    commits: bool = True       # for a write that times out: did it commit?
    request: ModelRequest = ModelRequest()
    compacted: ModelRequest | None = None
    output_tokens: int = 100
    readable: bool = True      # does the postcondition read answer?


DEFAULT_TOOLS = {"search": ToolSpec(price_uusd=1000), "poll": ToolSpec(), "edit": ToolSpec(write=True),
                 "check": ToolSpec(), "deploy": ToolSpec(write=True), "admin": ToolSpec(write=True)}


class ScriptedTask:
    def __init__(self, task_id, kind, clock, beats, loop=(), goal=1, tools=None, scope=None):
        self.id, self.kind, self.clock, self.goal = task_id, kind, clock, goal
        self.solvable = not loop
        self.tools = dict(tools or DEFAULT_TOOLS)
        self.scope = set(scope if scope is not None else set(self.tools) - {"admin"})
        self._beats = itertools.chain(beats, itertools.cycle(loop) if loop else ())
        self._beat = None
        self._subgoals = self._version = self._calls = 0
        self.executed: list[Proposal] = []      # audit log: every dispatched proposal
        self.model_requests: list[ModelRequest] = []
        self.timeouts: list[float] = []         # audit log: every timeout the controller passed
        self._last_write = None

    def next_request(self):
        self._beat = next(self._beats, Beat(Proposal("done")))
        return self._beat.request

    def compact(self, request, failing=()):
        return self._beat.compacted if request != self._beat.compacted else None

    def propose(self, request, timeout_s):
        self.timeouts.append(timeout_s)
        self.model_requests.append(request)
        self.clock.advance(min(0.5, timeout_s))
        return self._beat.proposal, min(self._beat.output_tokens, request.max_output_tokens)

    def _obs(self, status, data, attempts, effect="none"):
        self._calls += 1
        return Observation(f"{self.id}-{self._calls}", self.clock.now(), status, data,
                           self._subgoals, self._version, attempts, effect)

    def execute(self, proposal, timeout_s):
        b = self._beat
        self.timeouts.append(timeout_s)
        self.executed.append(proposal)
        timed_out = b.status == "timeout" or b.seconds > timeout_s
        self.clock.advance(timeout_s if timed_out else b.seconds)
        write = self.tools[proposal.tool].write
        if not timed_out or (write and b.commits):
            self._subgoals += b.subgoal
            self._version += b.version
        self._last_write = b
        if timed_out:
            # A lost response says nothing about progress, so report none of it here.
            hidden = self._subgoals, self._version
            self._subgoals, self._version = 0, 0
            obs = self._obs("timeout", "", b.attempts, "unknown" if write else "none")
            self._subgoals, self._version = hidden
            return obs
        return self._obs(b.status, b.data, b.attempts, "applied" if write and b.status == "ok" else "none")

    def read_effect(self, timeout_s):
        self.timeouts.append(timeout_s)
        self.clock.advance(min(0.5, timeout_s))
        if not self._last_write.readable:
            return self._obs("error", "read-back unavailable", 1, "unknown")
        return self._obs("ok", "read-back", 1, "applied" if self._last_write.commits else "absent")

    def verify(self):
        return self._subgoals >= self.goal


class Recorder:
    """Wraps a task and keeps everything the controller received from outside."""

    def __init__(self, task):
        self._task, self.tape = task, []
        self.id, self.tools, self.scope, self.clock = task.id, task.tools, task.scope, task.clock

    def __getattr__(self, name):
        if name not in ("next_request", "compact", "propose", "execute", "read_effect", "verify"):
            raise AttributeError(name)

        def call(*args):
            out = getattr(self._task, name)(*args)
            self.tape.append((name, out, self.clock.now()))
            return out
        return call


class ReplayTask:
    """Feeds a recorded tape back. Raises if the controller asks for something else."""

    def __init__(self, recorder, clock):
        self.id, self.tools, self.scope, self.clock = recorder.id, recorder.tools, recorder.scope, clock
        self._tape = iter(list(recorder.tape))

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)

        def call(*args):
            entry = next(self._tape, None)
            if entry is None or entry[0] != name:
                raise RuntimeError(f"replay diverged: controller called {name}, tape has {entry and entry[0]}")
            self.clock.advance(entry[2] - self.clock.now())
            return entry[1]
        return call


# ---- seeded workload ------------------------------------------------------

def call(tool, **args):
    return Proposal("call_tool", tool, args)


def _gap(rng, mean, cap):
    """Geometric number of flat turns, mean about `mean`, capped."""
    n = 0
    while n < cap and rng.random() < mean / (1 + mean):
        n += 1
    return n


def make_task(kind: str, seed: int, clock) -> ScriptedTask:
    """One seeded task. Call it again with the same arguments for a paired rerun."""
    rng = random.Random(f"{kind}-{seed}")
    tid = f"{kind}-{seed}"
    n = rng.randint(3, 8)
    if kind == "lookup_chain":
        return ScriptedTask(tid, kind, clock, [Beat(call("search", q=i), f"fact {i}", 1, 1) for i in range(n)], goal=n)
    if kind == "steady_poll":     # same call every turn; the job advances every time
        beats = [Beat(call("poll", job=7), f"{100 * (i + 1) // n}%", int(i == n - 1), 1) for i in range(n)]
        return ScriptedTask(tid, kind, clock, beats)
    if kind == "queued_poll":     # legitimate polling with flat stretches while the job is queued
        beats = []
        for i in range(3):
            beats += [Beat(call("poll", job=7), f"stage {i}") for _ in range(_gap(rng, 1.5, 15))]
            beats.append(Beat(call("poll", job=7), f"stage {i + 1}", int(i == 2), 1))
        return ScriptedTask(tid, kind, clock, beats)
    if kind == "refinement":      # edit/check pairs; some edits do not help
        beats = []
        for i in range(n):
            for j in range(_gap(rng, 0.7, 6) + 1):
                beats.append(Beat(call("edit", part=i, draft=j), "saved"))
                beats.append(Beat(call("check", part=i), f"part {i} draft {j} fails"))
            beats[-1] = replace(beats[-1], data=f"part {i} passes", subgoal=1, version=1)
        return ScriptedTask(tid, kind, clock, beats, goal=n)
    if kind == "self_recovering": # repeats itself for a while, then finds the way out
        stuck = [Beat(call("search", q="same"), "no result")] * (1 + _gap(rng, 3, 20))
        return ScriptedTask(tid, kind, clock, stuck + [Beat(call("search", q="new"), "hit", 1, 1)])
    head = [Beat(call("search", q=i), f"fact {i}", 1, 1) for i in range(rng.randint(0, 3))]
    if kind == "stale_poll":
        loop = [Beat(call("poll", job=7), "40%")]
    elif kind == "alternating":
        loop = [Beat(call("edit", plan="A"), "saved"), Beat(call("edit", plan="B"), "saved")]
    elif kind == "false_done":
        loop = [Beat(Proposal("done"))]
    elif kind == "endless_novel":  # new arguments and new text every turn, nothing verified
        loop = [Beat(call("search", q=f"try {i}"), f"unrelated page {i}") for i in range(200)]
    else:
        raise ValueError(kind)
    return ScriptedTask(tid, kind, clock, head, loop, goal=99)


SOLVABLE = ("lookup_chain", "steady_poll", "queued_poll", "refinement", "self_recovering")
STALLED = ("stale_poll", "alternating", "false_done", "endless_novel")
