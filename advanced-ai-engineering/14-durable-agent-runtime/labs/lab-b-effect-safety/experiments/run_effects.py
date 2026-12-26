"""Lab B experiment: duplicate/loss matrix, exhaustive interleavings and crash sweeps.

Uses your receiver and recovery code.
    python experiments/run_effects.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from receiver import AtomicReceiver, CheckThenActReceiver, Request, intent_hash  # noqa: E402
from recovery import recover  # noqa: E402
from sim import Crash, History, Injector, SimClock, TxStore, all_schedules, drive  # noqa: E402

KINDS = {"atomic": AtomicReceiver, "check_then_act": CheckThenActReceiver}
REQ = Request("tenant-1/charge", "wf-42/charge/1", "A", 30, epoch=7)


def build(kind, **kw):
    receiver = KINDS[kind](TxStore(), SimClock(), **kw)
    history = History()
    history.append("Started", input={})
    history.append("ActivityScheduled", key=REQ.key, hash=intent_hash(REQ.intent))
    return receiver, history


def row(case, kind, receiver, history, result):
    idem = receiver.lookup("idem", REQ)
    return {"case": case, "receiver": kind,
            "durable_prefix": [e["type"] for e in history.events],
            "receiver_key_row": bool(idem), "result": list(result) if result else None,
            "balance": receiver.balance(), "duplicate": receiver.balance() < 70}


def crash_in_delivery(receiver, label):
    """Run one delivery and kill it at the first boundary called `label`."""
    probe = type(receiver)(TxStore(), SimClock())
    probe.store.inj = Injector()
    drive(probe.deliver(REQ))
    receiver.store.inj = Injector(probe.store.inj.trace.index(label))
    try:
        drive(receiver.deliver(REQ))
    except Crash:
        pass


matrix = []
for kind in KINDS:
    for case in ("W1", "W2", "W3", "W4", "C1", "C2", "C3", "R1"):
        receiver, history = build(kind, retention_s=60)
        before, result = None, None
        if case == "W2":
            crash_in_delivery(receiver, "before:tx:commit" if kind == "atomic" else "before:add:account")
        elif case in ("W3", "W4", "R1"):
            first = drive(receiver.deliver(REQ))
            if case == "W4":
                history.append("ActivityCompleted", key=REQ.key, receipt=first.receipt)
            if case == "R1":
                receiver.clock.advance(61)
                receiver.purge()
        if case == "C1":
            a, b = receiver.deliver(REQ), receiver.deliver(REQ)
            out, live = {}, [("a", a), ("b", b)]
            while live:  # strict alternation; the full enumeration is below
                for name, gen in list(live):
                    try:
                        next(gen)
                    except StopIteration as stop:
                        out[name] = stop.value.status
                        live.remove((name, gen))
            result = (out["a"], out["b"])
        elif case == "C2":
            drive(receiver.deliver(REQ))
            result = (drive(receiver.deliver(Request(REQ.scope, REQ.key, "A", 50, 7))).status,)
        elif case == "C3":
            drive(receiver.deliver(Request(REQ.scope, "newer-owner", "A", 0, 8)))
            result = (drive(receiver.deliver(REQ)).status,)
        else:
            result = recover(history, receiver, REQ)
        matrix.append(row(case, kind, receiver, history, result))
    # R1 with no second guard at all
    receiver, history = build(kind, retention_s=60)
    drive(receiver.deliver(REQ))
    receiver.clock.advance(61)
    receiver.purge()
    status = drive(receiver.deliver(REQ)).status
    matrix.append(row("R1_blind_retry", kind, receiver, history, (status,)))

interleavings = []
for kind in KINDS:
    for n in (2, 3) if kind == "atomic" else (2,):  # 3 naive deliveries: billions of orders
        def make(kind=kind, n=n):
            receiver, _ = build(kind)
            return [receiver.deliver(REQ) for _ in range(n)], receiver
        outcomes = [receiver.balance() for _, _, receiver in all_schedules(make, limit=200_000)]
        interleavings.append({"receiver": kind, "concurrent": n, "schedules": len(outcomes),
                              "with_duplicate": sum(b < 70 for b in outcomes)})

sweeps = []
for kind in KINDS:
    probe, _ = build(kind)
    probe.store.inj = Injector()
    drive(probe.deliver(REQ))
    wrong = []
    for i, label in enumerate(probe.store.inj.trace):
        receiver, _ = build(kind)
        receiver.store.inj = Injector(i)
        try:
            drive(receiver.deliver(REQ))
        except Crash:
            pass
        drive(receiver.deliver(REQ))
        if receiver.balance() != 70:
            wrong.append({"label": label, "balance": receiver.balance()})
    sweeps.append({"receiver": kind, "opportunities": len(probe.store.inj.trace), "wrong": wrong})

for r in matrix:
    print(r["receiver"], r["case"], r["result"], r["balance"])
for r in interleavings + sweeps:
    print(r)
path = labkit.write_run(LAB, "effects", matrix + interleavings + sweeps, {
    "question": "Which receiver design applies a debit twice, and under which cases?",
    "workload": {"balance": 100, "debit": 30, "retention_s": 60},
    "aggregated_metrics": {"interleavings": interleavings, "crash_sweeps": sweeps},
    "known_limitations": ["toy store; atomic transactions are atomic by assumption",
                          "interleaving counts are not probabilities of any real system"],
})
print(f"wrote {path}")
