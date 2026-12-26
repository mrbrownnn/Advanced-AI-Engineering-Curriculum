"""Lab C experiment: join table, takeover windows, approval audit, history growth.

    python experiments/run_coordination.py
"""
import json
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from approval import ApprovalGate, Decision  # noqa: E402
from capacity import Shape, estimate  # noqa: E402
from fencing import FencedResource, take_over  # noqa: E402
from five_child import ATTEMPTS, CHILDREN, DEADLINE, MESSAGES  # noqa: E402
from join import Coordinator, Policy, attempted_work  # noqa: E402
from parties import Executor, LeaseService, signature  # noqa: E402
from sim import Crash, History, Injector, SimClock, TxStore  # noqa: E402

rows = []

# 1. joins, with a restart at every boundary
for policy in (Policy("any"), Policy("quorum", 3), Policy("quorum", 4), Policy("all"), Policy("partial", 3)):
    def run(*crash, policy=policy):
        inj = Injector(*crash)
        journal, i = History(inj=inj), 0
        while True:
            try:
                node = Coordinator(journal, policy)
                node.start(CHILDREN, DEADLINE)
                while i < len(MESSAGES):
                    node.deliver(*MESSAGES[i])
                    i += 1
                node.tick(DEADLINE)
                return node.view(), inj
            except Crash:
                pass

    view, inj = run()
    rows.append({"part": "join", "policy": f"{policy.kind}{policy.k or ''}", "status": view.status,
                 "decided_at": view.decided_at, "counted": len(view.counted),
                 "work_cancel": attempted_work(ATTEMPTS, view.decided_at),
                 "work_no_cancel": attempted_work(ATTEMPTS, view.decided_at, False),
                 "crash_points": len(inj.trace),
                 "changed_by_crash": sum(run(i)[0] != view for i in range(len(inj.trace)))})

# 2. where can the resumed stale writer still land?
for enforce in (True, False):
    for barrier in (True, False):
        for position in ("before_takeover", "before_first_write", "after_first_write"):
            clock, store = SimClock(), TxStore()
            lease, resource = LeaseService(clock), FencedResource(store, enforce=enforce)
            old = lease.grant("W1")
            resource.write(old, "a")
            clock.advance(11)
            answer = resource.write(old, "c") if position == "before_takeover" else None
            new = take_over(lease, "W2", [resource], barrier)
            if position == "before_first_write":
                answer = resource.write(old, "c")
            resource.write(new, "b")
            if position == "after_first_write":
                answer = resource.write(old, "c")
            rows.append({"part": "fencing", "enforced": enforce, "barrier": barrier,
                         "stale_write_at": position, "stale_write": answer, "values": resource.values})

# 3. approval audit
clock, journal, executor = SimClock(), History(), Executor()
journal.clock = clock
gate = ApprovalGate(journal, clock, executor)
gate.request("ap-9", "p3", "pay", 100)
for at, did, preview, who in ((10, "d0", "p3", "eve"), (20, "d2", "p2", "ana"), (40, "d1", "p3", "ana"),
                              (41, "d1", "p3", "ana"), (120, "d3", "p3", "bo")):
    clock.advance(at - clock.now())
    result = gate.decide(Decision(did, "ap-9", preview, "approve", who,
                                  signature(who, did, "ap-9", preview, "approve")))
    rows.append({"part": "approval", "t": at, "decision_id": did, "preview": preview,
                 "approver": who, "result": result, "executed_now": gate.run_pending()})

# 4. history growth: what your journal actually records, next to the lesson's formula
for children in (5, 50, 500):
    for payload_bytes, label in ((6144, "embedded"), (205, "reference")):
        journal = History()
        node = Coordinator(journal, Policy("all"))
        names = [f"c{i}" for i in range(children)]
        node.start(names, 1e9)
        for name in names:
            node.deliver(name, 1, "completed", 1.0)
        events = journal.events
        measured = sum(len(json.dumps(e)) for e in events) + children * payload_bytes
        synthetic = estimate(Shape(children, 1, 1.0, p=payload_bytes / 1024))
        rows.append({"part": "growth", "children": children, "payload": label,
                     "payload_bytes": payload_bytes, "toy_events": len(events),
                     "toy_events_per_attempt": round(len(events) / children, 3),
                     "toy_measured_bytes": measured, "synthetic_events": synthetic["events"],
                     "synthetic_kib": round(synthetic["kib"], 1),
                     "retention_days": "not modelled"})

for row in rows:
    print(row)
path = labkit.write_run(LAB, "coordination", rows, {
    "question": "Where do epochs, durable membership and approval binding hold or fail?",
    "workload": {"fixture": "Lesson 14.4 five children; Lesson 14.3 lease trace"},
    "aggregated_metrics": {"joins": [r for r in rows if r["part"] == "join"]},
    "known_limitations": ["toy journal: its events per attempt are not any runtime's",
                          "payload sizes are chosen, not measured", "no latency is measured"],
})
print(f"wrote {path}")
