"""Deterministic test bench shared by the Module 14 labs. Not part of any exercise.

Everything here is a simulation in one process: a clock that only moves when told to,
an append-only history, a task queue, an external world, and crash injection.

A *boundary* is a call to `Injector.point(label)`. A sweep runs a scenario once to
count the boundaries, then once per boundary with a crash at exactly that place.
"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Any, Callable


class Crash(BaseException):
    """The process died here. BaseException, so `except Exception` cannot swallow it."""


class Injector:
    """Records every boundary reached and crashes at the chosen ones (by 0-based number)."""

    def __init__(self, *crash_at: int):
        self.crash_at = set(crash_at)
        self.trace: list[str] = []

    def point(self, label: str) -> None:
        self.trace.append(label)
        if len(self.trace) - 1 in self.crash_at:
            raise Crash(label)


class SimClock:
    def __init__(self, start: float = 0.0):
        self.t = float(start)

    def now(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += max(0.0, seconds)


class History:
    """Append-only, atomic appends. The return of `append` is the acknowledgement.

    A crash at `before:<Type>` leaves nothing behind. A crash at `after:<Type>` leaves
    the event committed although the caller never heard about it.
    Events are dicts with "type", "t" and the fields passed in. Positions are 1-based.
    """

    def __init__(self, workflow_id: str = "wf-42", clock: SimClock | None = None,
                 inj: Injector | None = None):
        self.workflow_id = workflow_id
        self.clock = clock or SimClock()
        self.inj = inj or Injector()
        self._events: list[dict] = []

    @classmethod
    def from_events(cls, events: list[dict], workflow_id: str = "wf-copy") -> "History":
        history = cls(workflow_id)
        history._events = copy.deepcopy(events)
        return history

    @property
    def events(self) -> list[dict]:
        return copy.deepcopy(self._events)

    def append(self, type: str, **data: Any) -> int:
        self.inj.point(f"before:{type}")
        self._events.append({"type": type, "t": self.clock.now(), **copy.deepcopy(data)})
        position = len(self._events)
        self.inj.point(f"after:{type}")
        return position


# --- commands a workflow can yield -------------------------------------------------

@dataclass(frozen=True)
class Step:
    """Run an activity (external I/O)."""
    name: str
    args: dict


@dataclass(frozen=True)
class Timer:
    seconds: float


@dataclass(frozen=True)
class Record:
    """Read a nondeterministic value once; `fn()` produces it, history keeps it."""
    kind: str
    fn: Callable[[], Any] = field(compare=False)


class Ctx:
    """What workflow code sees. `env` is the outside world: touching it directly
    from workflow code is exactly the hazard Lab A studies."""

    def __init__(self, env: "World | None"):
        self.env = env

    step = staticmethod(lambda name, args=None: Step(name, dict(args or {})))
    timer = staticmethod(lambda seconds: Timer(seconds))
    record = staticmethod(lambda kind, fn: Record(kind, fn))


class World:
    """Clock, randomness, mutable config, unordered listings and one activity service.

    The activity service keeps one effect per key (receiver-side deduplication is
    Lab B's subject; here it is given). `dispatches` counts every delivery.
    """

    CART = ("apple", "bread", "cheese", "dates")

    def __init__(self, clock: SimClock | None = None, inj: Injector | None = None,
                 seed: int = 0, config: dict | None = None, results: dict | None = None):
        self.clock = clock or SimClock()
        self.inj = inj or Injector()
        self.rng = random.Random(seed)
        self.config = dict(config or {"region": "eu"})
        self.results = dict(results or {})
        self.effects: dict[str, tuple] = {}
        self.dispatches: dict[str, int] = {}
        self.conflicts: list[str] = []

    def random_id(self) -> str:
        return f"{self.rng.getrandbits(32):08x}"

    def list_cart(self) -> list[str]:
        """An unordered listing: the order may differ on every call."""
        items = list(self.CART)
        self.rng.shuffle(items)
        return items

    def read_price(self) -> int:
        return self.rng.randint(50, 150)

    def call(self, name: str, args: dict, key: str) -> Any:
        self.inj.point(f"before:dispatch:{name}")
        self.dispatches[key] = self.dispatches.get(key, 0) + 1
        intent = (name, tuple(sorted(args.items())))
        if key not in self.effects:
            self.effects[key] = intent
        elif self.effects[key] != intent:
            self.conflicts.append(key)
        self.inj.point(f"after:commit:{name}")
        return self.results.get(name, f"ok:{name}")


class TaskQueue:
    """At-least-once delivery: a task leased but not acknowledged comes back."""

    VISIBILITY_S = 30.0

    def __init__(self, clock: SimClock, inj: Injector):
        self.clock, self.inj = clock, inj
        self.tasks: dict[str, float] = {}  # task -> visible from

    def put(self, task: str) -> None:
        self.tasks[task] = self.clock.now()

    def lease(self) -> str | None:
        if not self.tasks:
            return None
        task = min(self.tasks, key=self.tasks.get)
        self.clock.advance(self.tasks[task] - self.clock.now())
        self.inj.point("before:deliver")
        self.tasks[task] = self.clock.now() + self.VISIBILITY_S
        self.inj.point("after:deliver")
        return task

    def ack(self, task: str) -> None:
        self.inj.point("before:ack")
        del self.tasks[task]
        self.inj.point("after:ack")


RESTART_S = 1.0


def run_worker(handler: Callable[[], Any], clock: SimClock, inj: Injector,
               max_crashes: int = 10) -> int:
    """Deliver one task until it is acknowledged, restarting after each crash.

    Returns the number of crashes survived."""
    queue = TaskQueue(clock, inj)
    queue.put("task")
    crashes = 0
    while queue.tasks:
        try:
            task = queue.lease()
            handler()
            queue.ack(task)
        except Crash:
            clock.advance(RESTART_S)
            crashes += 1
            if crashes > max_crashes:
                raise
    return crashes


def all_schedules(build: Callable[[], tuple[list, Any]], limit: int = 20000):
    """Exhaustively interleave generator-based actors.

    `build()` returns (generators, world) fresh. Each `next()` runs one actor up to its
    next `yield`. Yields (schedule, return_values, world) for every possible ordering.
    """
    stack: list[list[int]] = [[]]
    seen = 0
    while stack:
        prefix = stack.pop()
        gens, world = build()
        done: dict[int, Any] = {}
        schedule: list[int] = []
        while len(done) < len(gens):
            alive = [i for i in range(len(gens)) if i not in done]
            if len(schedule) < len(prefix):
                who = prefix[len(schedule)]
            else:
                who = alive[0]
                for other in alive[1:]:
                    stack.append(schedule + [other])
            schedule.append(who)
            try:
                next(gens[who])
            except StopIteration as stop:
                done[who] = stop.value
        yield schedule, [done[i] for i in range(len(gens))], world
        seen += 1
        if seen >= limit:
            raise RuntimeError("too many schedules; reduce the number of yields")


# --- transactional store and broker ------------------------------------------------

class Tx:
    """Buffered view of the tables inside one transaction."""

    def __init__(self, tables: dict, inj: Injector, label: str):
        self._t, self._inj, self._label = tables, inj, label

    def get(self, table: str, key: str) -> Any:
        return copy.deepcopy(self._t.get(table, {}).get(key))

    def rows(self, table: str) -> dict:
        return copy.deepcopy(self._t.get(table, {}))

    def put(self, table: str, key: str, value: Any) -> None:
        self._inj.point(f"in:{self._label}:{table}")
        self._t.setdefault(table, {})[key] = copy.deepcopy(value)

    def delete(self, table: str, key: str) -> None:
        self._inj.point(f"in:{self._label}:{table}")
        self._t.get(table, {}).pop(key, None)


class TxStore:
    """A tiny durable database. `get`/`put`/`add` are single autocommitted operations.
    `transaction(fn)` runs `fn(tx)` as one atomic, serialised unit: a crash or an
    exception before the commit leaves no trace. `accesses` counts calls."""

    def __init__(self, inj: Injector | None = None):
        self.inj = inj or Injector()
        self._t: dict[str, dict] = {}
        self.accesses = 0

    def get(self, table: str, key: str) -> Any:
        self.accesses += 1
        return copy.deepcopy(self._t.get(table, {}).get(key))

    def rows(self, table: str) -> dict:
        self.accesses += 1
        return copy.deepcopy(self._t.get(table, {}))

    def put(self, table: str, key: str, value: Any) -> None:
        self.accesses += 1
        self.inj.point(f"before:put:{table}")
        self._t.setdefault(table, {})[key] = copy.deepcopy(value)
        self.inj.point(f"after:put:{table}")

    def add(self, table: str, key: str, field: str, delta: int) -> None:
        """Atomic relative update of one field, like `SET f = f + delta`."""
        self.accesses += 1
        self.inj.point(f"before:add:{table}")
        self._t[table][key][field] += delta
        self.inj.point(f"after:add:{table}")

    def transaction(self, fn: Callable[[Tx], Any], label: str = "tx") -> Any:
        self.accesses += 1
        self.inj.point(f"before:{label}:begin")
        work = copy.deepcopy(self._t)
        out = fn(Tx(work, self.inj, label))
        self.inj.point(f"before:{label}:commit")
        self._t = work
        self.inj.point(f"after:{label}:commit")
        return out


def drive(gen) -> Any:
    """Run a generator-based operation to completion with no interleaving."""
    while True:
        try:
            next(gen)
        except StopIteration as stop:
            return stop.value


class Broker:
    """A queue that keeps every published message (duplicates included)."""

    def __init__(self, inj: Injector):
        self.inj, self.messages = inj, []

    def publish(self, message: dict) -> None:
        self.inj.point("before:publish")
        self.messages.append(copy.deepcopy(message))
        self.inj.point("after:publish")
