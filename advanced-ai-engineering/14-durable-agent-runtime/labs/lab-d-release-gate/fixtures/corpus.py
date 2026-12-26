"""Deployed workflow versions, a proposed release and retained histories. Synthetic.

`fulfil_v1` and `fulfil_v2` are running in production. A history's version is in its
Started input. `v3_naive` is the proposed release: an audit step for every run.
The histories are written by your Lab A engine and stopped in chosen states.
"""
from engine import run_task, start
from sim import Crash, History, SimClock, World

HISTORY_LIMIT = 100  # toy per-run event limit


def _fulfil(ctx, inp, audit, fraud):
    if audit:
        yield ctx.step("audit")
    yield ctx.step("reserve")
    if fraud:
        yield ctx.step("fraud_check")
    yield ctx.step("charge")
    for item in range(inp["items"]):
        yield ctx.step("pack", {"item": item})
    yield ctx.step("await_approval")
    yield ctx.timer(86_400)
    shipped = yield ctx.step("ship")
    if shipped == "failed":
        yield ctx.step("refund")
        yield ctx.step("release")
    return shipped


def fulfil_v1(ctx, inp):
    return (yield from _fulfil(ctx, inp, audit=False, fraud=False))


def fulfil_v2(ctx, inp):
    return (yield from _fulfil(ctx, inp, audit=False, fraud=True))


def v3_naive(ctx, inp):
    return (yield from _fulfil(ctx, inp, audit=True, fraud=True))


DEPLOYED = {1: fulfil_v1, 2: fulfil_v2}


class _StopClock(SimClock):
    def advance(self, seconds):
        if seconds > 0:
            raise Crash("timer waiting")


class _StopWorld(World):
    def __init__(self, stop_at, **kw):
        super().__init__(**kw)
        self.stop_at = stop_at

    def call(self, name, args, key):
        if name == self.stop_at:
            raise Crash(f"pending {name}")
        return super().call(name, args, key)


# state -> (items, activity to stop at, stop at timer, activity results)
STATES = {
    "completed": (2, None, False, {}),
    "activity_pending": (2, "charge", False, {}),
    "approval_pending": (2, "await_approval", False, {}),
    "timer_waiting": (2, None, True, {}),
    "compensating": (2, "release", False, {"ship": "failed"}),
    "near_limit": (42, "await_approval", False, {}),
}


def record(version: int, state: str) -> History:
    items, stop_at, stop_timer, results = STATES[state]
    clock = _StopClock() if stop_timer else SimClock()
    history = History(f"wf-v{version}-{state}", clock)
    world = _StopWorld(stop_at, clock=clock, results=results)
    start(history, {"version": version, "items": items})
    try:
        run_task(DEPLOYED[version], history, world)
    except Crash:
        pass
    return history


def corpus() -> list[dict]:
    """Retained histories: {"id", "version", "state", "events"}."""
    return [{"id": f"v{v}-{s}", "version": v, "state": s, "events": record(v, s).events}
            for v in DEPLOYED for s in STATES]
