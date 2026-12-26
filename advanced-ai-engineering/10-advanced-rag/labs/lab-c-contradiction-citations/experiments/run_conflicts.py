"""Lab C experiment 1: four conflict policies against a hidden truth.

The truth comes from the generator's history, not from the policy, so your policy can lose.
record_rate is how often the owner documents what a new global rule means for a regional one.
    python experiments/run_conflicts.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from conflict import resolve  # noqa: E402
from sources import lesson_table, majority_wins, make_cases, newest_wins  # noqa: E402

N, SEED = 2000, 21


def ours(strict):
    def policy(sources, scope, at):
        r = resolve(list(sources), scope, at, strict)
        return r.values[0] if r.state == "resolved" else None
    return policy


POLICIES = {"newest": newest_wins, "majority": majority_wins, "rules": ours(False), "rules, strict": ours(True)}

for at in ("2026-03-15", "2026-04-15"):
    for strict in (False, True):
        r = resolve(lesson_table(), "EU", at, strict)
        print(f"Lesson 10.4 table at {at}, strict={strict}: {r.state} {r.values}")

rows, table = [], []
for rate in (0.0, 0.5, 0.9, 1.0):
    cases = make_cases(N, SEED, record_rate=rate)
    for name, policy in POLICIES.items():
        tally = {"right": 0, "wrong": 0, "needless_abstain": 0}
        by_kind = {}
        for c in cases:
            got = policy(c.sources, c.scope, c.at)
            result = "right" if got == c.truth else "needless_abstain" if got is None else "wrong"
            tally[result] += 1
            k = by_kind.setdefault(c.kind, {"n": 0, "wrong": 0, "needless_abstain": 0})
            k["n"] += 1
            if result != "right":
                k[result] += 1
            if result != "right":      # keep raw output small: the totals cover every case
                rows.append({"record_rate": rate, "policy": name, "case": c.case_id, "kind": c.kind, "result": result})
        table.append({"record_rate": rate, "policy": name, **{k: round(v / N, 3) for k, v in tally.items()},
                      "by_kind": by_kind})
        print(f"record_rate={rate:.1f} {name:14}", {k: round(v / N, 3) for k, v in tally.items()})
        if rate == 0.5:
            print("    wrong / needless abstentions by kind:",
                  {k: f"{v['wrong']}/{v['needless_abstain']} of {v['n']}" for k, v in sorted(by_kind.items())})

path = labkit.write_run(LAB, "conflicts", rows, {
    "question": "When do count, recency and rule-based policies give the wrong value, and when should one abstain?",
    "workload": {"cases": N, "seed": SEED, "scenario_mix": "uniform over five kinds; an input"},
    "aggregated_metrics": {"cells": table},
    "known_limitations": ["raw.jsonl lists only the cases a policy got wrong or refused",
                          "synthetic histories; error rates depend on the assumed scenario mix"],
})
print(f"wrote {len(rows)} rows to {path}")
