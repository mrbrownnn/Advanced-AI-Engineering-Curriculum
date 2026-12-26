"""A small order pipeline to test by crash injection. Synthetic system under test.

It charges a customer, waits on a timer, publishes a message through an outbox and
tries to ship. Shipping always fails here, so the charge must be refunded. History,
receiver, outbox and ledger are durable; anything else dies with the process.

`defects` switches on seeded recovery bugs, named only "D1".."D5". Treat the file as
closed until your report is written: the point is to find them by injection.

Time is simulated. `window` is the seconds that pass between two neighbouring durable
operations (a reply in flight); `RPC_S` is a remote call, `TIMER_S` the durable wait.
"""
from sim import Crash, SimClock

RPC_S, TIMER_S, RETENTION_S = 0.5, 60.0, 120.0
EXPECTED = {"charge": 1, "publish": 1, "refund": 1}
DEFECTS = ("D1", "D2", "D3", "D4", "D5")


class Process:
    """Crash hook. `index`: die at that boundary number. `at`: die at the first
    boundary reached at or after that simulated time. One crash per trial."""

    def __init__(self, clock, index=None, at=None):
        self.clock, self.index, self.at = clock, index, at
        self.trace, self.fired = [], None

    def point(self, label):
        self.trace.append(label)
        if self.fired is None and (self.index == len(self.trace) - 1
                                   or (self.at is not None and self.clock.now() >= self.at)):
            self.fired = label
            raise Crash(label)


class _Durable:
    def __init__(self):
        self.history, self.keys, self.ledger = {}, {}, {}
        self.outbox, self.published = {}, set()
        self.applied = {"charge": 0, "refund": 0}


def run_trial(defects=(), index=None, at=None, downtime=1.0, window=0.005):
    """Run with at most one crash, restart after `downtime` seconds.
    Returns {"observed", "finished", "label", "duration", "trace"}."""
    clock, db = SimClock(), _Durable()
    process = Process(clock, index, at)
    finished = False
    for _ in range(3):
        try:
            _work(db, clock, process, set(defects), window)
            finished = True
            break
        except Crash:
            clock.advance(downtime)
    observed = {**db.applied, "publish": len(db.published)}
    return {"observed": observed, "finished": finished, "label": process.fired,
            "duration": clock.now(), "trace": process.trace}


def _write(clock, process, label, window, change):
    process.point(f"before:{label}")
    change()
    process.point(f"after:{label}")
    clock.advance(window)


def _effect(db, clock, process, defects, window, name, memo):
    if db.history.get(name) == "done":
        return
    if "D1" in defects:
        _write(clock, process, f"{name}:completion", window, lambda: db.history.__setitem__(name, "done"))
    _write(clock, process, f"{name}:intent", window, lambda: db.history.setdefault(name, "intent"))
    attempt = memo.setdefault(name, 0) + 1
    if "D2" in defects:
        count = db.history.get(f"{name}:attempts", 0) + 1
        db.history[f"{name}:attempts"] = count
        key = f"{name}/{count}"
    else:
        key = name
    memo[name] = attempt
    process.point(f"before:{name}:dispatch")
    clock.advance(RPC_S)

    def commit():
        seen = db.keys.get(key)
        if seen is not None and "D5" in defects and clock.now() - seen > RETENTION_S:
            seen = None
        if seen is None and "D5" not in defects:
            seen = db.ledger.get(key)
        if seen is None:
            db.applied[name] += 1
            db.keys[key] = db.ledger[key] = clock.now()

    _write(clock, process, f"{name}:commit", window, commit)
    _write(clock, process, f"{name}:completion", window, lambda: db.history.__setitem__(name, "done"))


def _work(db, clock, process, defects, window):
    memo, undo = {}, []          # in memory: lost on restart
    if db.history.get("charge") != "done":
        _effect(db, clock, process, defects, window, "charge", memo)
        undo.append("refund")
    if db.history.get("timer") != "fired":
        _write(clock, process, "timer:start", window,
               lambda: db.history.setdefault("fire_at", clock.now() + TIMER_S))
        clock.advance(db.history["fire_at"] - clock.now())
        _write(clock, process, "timer:fired", window, lambda: db.history.__setitem__("timer", "fired"))
    _write(clock, process, "outbox:row", window, lambda: db.outbox.setdefault("order", "unsent"))
    if db.outbox["order"] == "unsent":
        mark = lambda: db.outbox.__setitem__("order", "sent")
        if "D3" in defects:
            _write(clock, process, "outbox:mark", window, mark)
        _write(clock, process, "outbox:publish", window, lambda: db.published.add("order"))
        _write(clock, process, "outbox:mark", window, mark)
    process.point("before:ship:dispatch")   # shipping fails permanently
    clock.advance(RPC_S)
    _write(clock, process, "ship:failed", window, lambda: db.history.__setitem__("ship", "failed"))
    if "D4" not in defects:
        undo = ["refund"] if db.history.get("charge") == "done" else []
    if "refund" in undo:
        _effect(db, clock, process, defects, window, "refund", memo)
    _write(clock, process, "saga:closed", window, lambda: db.history.__setitem__("closed", "yes"))
