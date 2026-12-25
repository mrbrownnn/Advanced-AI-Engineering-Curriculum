"""Agent episodes under load, on a simulated clock (plumbing, not an exercise).

simulate(...) returns one Episode per OFFERED episode, with every span. Episodes wait
for one of `slots` workers, and tool calls wait for one of `tool_servers`. The same seed
gives the same arrivals, tasks, latencies and faults under every recovery policy, so
policies can be compared in pairs. All rates, prices and latencies are assumptions.

Policies when a tool call fails:
    no_retry      hand the episode to a person at the first failure
    blind_retry   send the same call again, up to 4 attempts, whatever the failure was
    verify_first  a lost write: wait 15 s, read back, resend only if absent.
                  a "gone" tool: hand over at once. Anything else: retry like blind_retry.
"""
from __future__ import annotations

import heapq
import itertools
import random
from dataclasses import dataclass, field

FAULTS = ("none", "transient", "lost_applied", "lost_absent", "permanent", "wrong_content")
SLICE = {"none": "healthy", "transient": "transient", "lost_applied": "lost_write", "lost_absent": "lost_write",
         "permanent": "permanent", "wrong_content": "wrong_content"}
MODEL_UUSD, TOOL_UUSD, READ_BACK_S, CLIENT_TIMEOUT_S = 15_000, 1_000, 15.0, 10.0


@dataclass(frozen=True)
class Span:
    id: int
    kind: str                       # model | tool_queue | tool | backoff
    start_s: float
    end_s: float
    deps: tuple[int, ...] = ()      # spans that had to end before this one could start
    ok: bool = True                 # False for a failed attempt
    cost_uusd: int = 0
    tokens: int = 0


@dataclass
class Episode:
    id: int
    arrival_s: float
    slo_s: float
    fault: str = "none"
    slice: str = "healthy"
    size: str = "short"             # short | long
    intended_effects: int = 0       # 0 for a read-only task, 1 for a write task
    end_s: float | None = None      # None: still queued or running when the window closed
    terminal: str | None = None     # success | failed | abstained | escalated | rejected | None
    answer_correct: bool | None = None   # does the final text match the expected text? None: no answer
    effects: int = 0                # from the external audit log
    violations: int = 0             # policy violations found by the audit
    spans: list[Span] = field(default_factory=list)


class _Sim:
    """Tiny process scheduler. Processes are generators that yield
    ("delay", s), ("tool", s) or ("all", [generators])."""

    def __init__(self, tool_servers):
        self.now, self.free_tools, self.tool_queue = 0.0, tool_servers, []
        self.heap, self.seq = [], itertools.count()

    def at(self, t, fn):
        heapq.heappush(self.heap, (t, next(self.seq), fn))

    def run(self, gen, done=lambda value: None, send=None):
        try:
            op, arg = gen.send(send)
        except StopIteration as stop:
            return done(stop.value)
        if op == "delay":
            self.at(self.now + arg, lambda: self.run(gen, done))
        elif op == "tool":
            self.tool_queue.append((gen, done, arg))
            self._serve()
        else:
            left, results = [len(arg)], [None] * len(arg)

            def one(i):
                def finish(value):
                    results[i] = value
                    left[0] -= 1
                    if not left[0]:
                        self.run(gen, done, results)
                return finish
            for i, g in enumerate(arg):
                self.run(g, one(i))

    def _serve(self):
        while self.free_tools and self.tool_queue:
            gen, done, seconds = self.tool_queue.pop(0)
            self.free_tools -= 1
            started = self.now

            def finish(gen=gen, done=done, started=started):
                self.free_tools += 1
                self.run(gen, done, started)
                self._serve()
            self.at(self.now + seconds, finish)

    def until(self, t_end):
        while self.heap and self.heap[0][0] <= t_end:
            self.now, _, fn = heapq.heappop(self.heap)
            fn()
        self.now = t_end


def _episode(sim, ep, policy, rng):
    """One episode: steps of (model call, tool call). Step 0 fans out to three reads."""
    ids = itertools.count(1)
    n_steps = 2 if ep.size == "short" else 7
    fault_step = 0 if ep.fault in ("transient", "wrong_content") else n_steps - 1

    def log(kind, start, deps, ok=True, cost=0, tokens=0):
        s = Span(next(ids), kind, start, sim.now, tuple(deps), ok, cost, tokens)
        ep.spans.append(s)
        return s.id

    def tool(seconds, deps, ok=True):
        asked = sim.now
        started = yield ("tool", seconds)
        if started > asked:
            deps = [ep_span(asked, started, deps)]
        s = Span(next(ids), "tool", started, sim.now, tuple(deps), ok, TOOL_UUSD)
        ep.spans.append(s)
        return s.id

    def ep_span(start, end, deps):
        s = Span(next(ids), "tool_queue", start, end, tuple(deps))
        ep.spans.append(s)
        return s.id

    def pause(seconds, deps):
        start = sim.now
        yield ("delay", seconds)
        return log("backoff", start, deps)

    def step_call(latency, faulty, write, deps, extra):
        """One logical tool call with recovery. Returns (last span id, fine?)."""
        for attempt in range(1, 5):
            lost = faulty and ep.fault.startswith("lost") and attempt == 1
            bad = faulty and ((ep.fault == "transient" and attempt <= extra) or ep.fault == "permanent" or lost)
            last = yield from tool(CLIENT_TIMEOUT_S if lost else latency, deps, not bad)
            if write and (not bad or (lost and ep.fault == "lost_applied")):
                ep.effects += 1
            if not bad:
                return last, True
            if policy == "no_retry" or attempt == 4 or (policy == "verify_first" and ep.fault == "permanent"):
                return last, False
            if policy == "verify_first" and lost:
                last = yield from pause(READ_BACK_S, [last])
                last = yield from tool(0.3, [last])
                if ep.fault == "lost_applied":
                    return last, True
            else:
                last = yield from pause(2.0 ** (attempt - 1), [last])
            deps = [last]

    # Draw everything first, so that the draws do not depend on the policy.
    model_s = [rng.uniform(0.6, 1.4) for _ in range(n_steps + 1)]
    tool_s = [[min(rng.lognormvariate(0.0, 0.8), 9.0) for _ in range(3)] for _ in range(n_steps)]
    extra = rng.randint(1, 3)
    deps = []
    for i in range(n_steps + 1):
        start = sim.now
        yield ("delay", model_s[i])
        deps = [log("model", start, deps, cost=MODEL_UUSD, tokens=4200)]
        if i == n_steps:
            break
        write_step = i == n_steps - 1
        if i == 0:
            out = yield ("all", [step_call(tool_s[0][b], fault_step == 0 and b == 0 and ep.fault != "none",
                                           False, deps, extra) for b in range(3)])
        else:
            faulty = i == fault_step and ep.fault != "none"
            write = write_step and ep.intended_effects == 1
            out = [(yield from step_call(tool_s[i][0], faulty, write, deps, extra))]
        deps = [span for span, _ in out]
        if not all(fine for _, fine in out):
            return "escalated", None
    return "success", ep.fault != "wrong_content"


def simulate(policy: str, seed: int, *, rate_per_s: float, slots: int, window_s: float = 300.0,
             tool_servers: int = 8, queue_cap: int = 30, slo_s: float = 45.0) -> list[Episode]:
    """Offer episodes with Poisson arrivals until window_s and stop the clock there."""
    if policy not in ("no_retry", "blind_retry", "verify_first"):
        raise ValueError(policy)
    sim, rng, episodes = _Sim(tool_servers), random.Random(seed), []
    waiting, busy = [], [0]

    def start_next():
        while waiting and busy[0] < slots:
            ep = waiting.pop(0)
            busy[0] += 1

            def finish(value, ep=ep):
                ep.terminal, ep.answer_correct = value
                ep.end_s = sim.now
                busy[0] -= 1
                start_next()
            sim.run(_episode(sim, ep, policy, random.Random(f"{seed}-{ep.id}")), finish)

    def arrive(ep):
        if len(waiting) >= queue_cap:
            ep.terminal, ep.end_s = "rejected", sim.now
            return
        waiting.append(ep)
        start_next()

    t = 0.0
    while True:
        t += rng.expovariate(rate_per_s)
        if t >= window_s:
            break
        fault = rng.choices(FAULTS, weights=(50, 15, 10, 10, 10, 5))[0]
        write = fault.startswith("lost") or rng.random() < 0.4
        size = "long" if rng.random() < 0.3 else "short"
        ep = Episode(len(episodes), t, slo_s, fault, SLICE[fault], size, int(write and fault != "permanent"))
        episodes.append(ep)
        sim.at(t, lambda ep=ep: arrive(ep))
    sim.until(window_s)
    return episodes
