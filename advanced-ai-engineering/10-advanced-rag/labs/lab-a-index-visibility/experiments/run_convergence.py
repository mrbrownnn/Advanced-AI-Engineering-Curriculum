"""Lab A experiment 1: which apply rule converges under reorder, duplication, races and early GC?

Unit of analysis: one randomly generated document history. The expected final state is the
source's highest version, computed here without your code. Synthetic events.
    python experiments/run_convergence.py
"""
import pathlib
import random
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from ledger import apply_event, collect_tombstones, decide  # noqa: E402
from substrate import KV, Event, check_then_write, last_writer_wins  # noqa: E402

N, SEED, MAX_DELAY_S = 1000, 10, 60.0
RULES = {
    "atomic rule": apply_event,
    "check-then-write": lambda kv, e, now: check_then_write(kv, e, now, decide),
    "last-writer-wins": last_writer_wins,
}


def history(rng):
    """Six source changes 10 s apart, each delivered 1-3 times with a random delay."""
    events, arrivals = [], []
    for v in range(1, 7):
        op = "delete" if rng.random() < 0.3 else "upsert"
        e = Event(v, op, "d", v, None if op == "delete" else f"h{v}")
        events.append(e)
        for _ in range(rng.choice([1, 1, 2, 3])):
            arrivals.append((v * 10.0 + rng.uniform(0, MAX_DELAY_S), e))
    return events[-1], sorted(arrivals, key=lambda a: a[0])


def replay(rule, arrivals, race_window_s, retention_s):
    """Arrivals closer than race_window_s overlap: the second runs inside the first's gap."""
    kv, regressions, high, i = KV(), 0, 0, 0
    while i < len(arrivals):
        now, e = arrivals[i]
        if retention_s is not None:
            collect_tombstones({"only": kv}, now, retention_s)
        done = 1
        if i + 1 < len(arrivals) and arrivals[i + 1][0] - now < race_window_s:
            t2, e2 = arrivals[i + 1]
            ran = []

            def other_worker():
                rule(kv, e2, t2)
                ran.append(kv.read("d")[0].version)   # briefly the served version

            kv.interleave(other_worker)
            rule(kv, e, now)
            kv.interleave(None)
            high = max([high, *ran])
            if not ran:
                rule(kv, e2, t2)
            done = 2
        else:
            rule(kv, e, now)
        r, _ = kv.read("d")
        if r and r.version < high:
            regressions += 1
        high = max(high, r.version if r else 0)
        i += done
    return kv.read("d")[0], regressions


rows, table = [], []
for race in (0.0, 2.0):
    for retention in (None, 5.0, 20.0, 40.0, 60.0):
        for name, rule in RULES.items():
            rng = random.Random(SEED)          # same histories for every rule
            bad = resurrected = regress = 0
            for i in range(N):
                last, arrivals = history(rng)
                final, reg = replay(rule, arrivals, race, retention)
                want_live = last.op != "delete"
                got = (final.state == "live", final.version) if final else (False, None)
                ok = got == (True, last.version) if want_live else not got[0]
                bad += not ok
                resurrected += (not want_live) and got[0]
                regress += reg > 0
                if not ok or reg:      # keep raw output small: clean histories appear only in the totals
                    rows.append({"race_window_s": race, "retention_s": retention, "rule": name, "history": i,
                                 "converged": ok, "regressions": reg})
            s = {"race_window_s": race, "retention_s": retention or "forever", "rule": name, "n": N,
                 "wrong_final": bad, "resurrected": resurrected, "histories_with_regression": regress}
            table.append(s)
            print(f"race<{race:.0f}s retention={str(s['retention_s']):8} {name:17} wrong final {bad:4}/{N}  "
                  f"resurrected {resurrected:3}  version went backwards {regress:4}")

path = labkit.write_run(LAB, "convergence", rows, {
    "question": "Which apply rule reaches the source's final state under every injected order?",
    "workload": {"histories": N, "seed": SEED, "max_delay_s": MAX_DELAY_S},
    "aggregated_metrics": {"cells": table},
    "known_limitations": ["raw.jsonl lists only histories with a wrong end state or a regression",
                          "synthetic delays; races are forced by an arrival window, not real threads"],
})
print(f"wrote {len(rows)} rows to {path}")
