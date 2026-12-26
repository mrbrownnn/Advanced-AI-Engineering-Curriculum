"""Lab C experiment: differential matrix, mock vs faithful, and the kill matrix.

Writes results/<stamp>-adequacy/{raw.jsonl,result.yaml}.
    python experiments/run_adequacy.py
    LAB_IMPL=solution python experiments/run_adequacy.py
"""
import pathlib
import sys
import time
from collections import Counter

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import adequacy as ad  # noqa: E402
import f16_suite as f16  # noqa: E402
import mutants as mu  # noqa: E402
from oracle_toolloop import differential, violations  # noqa: E402
from toolloop import BASELINE_SUITE, CORRECT, H1, H2, all_scenarios, run  # noqa: E402

rows, summary = [], {}
scenarios = all_scenarios()
targets = {f"{h}-{m}-{b}": (hv, m, b) for h, hv in (("h1", H1), ("h2", H2))
           for m in ("m1", "m2") for b in ("b1", "b2")}

# 1. Differential on the eight targets, faithful dependency vs shared mock.
for label, mock in (("faithful", False), ("mock", True)):
    start = time.perf_counter()
    out = differential(scenarios, targets, mock=mock)
    clauses = Counter()
    for r in out:
        found = {name: sorted(violations(r["scenario"], run(r["scenario"], *targets[name], mock=mock)))
                 for name in r["violators"]}
        clauses.update({c for v in found.values() for c in v})
        rows.append({"part": "differential", "dependency": label, "scenario": repr(r["scenario"]),
                     "disagreement": r["disagreement"], "common_mode": r["common_mode"], "violators": found})
    summary[label] = {
        "scenarios": len(out), "disagreements": sum(r["disagreement"] for r in out),
        "scenarios_with_a_violator": sum(bool(r["violators"]) for r in out),
        "common_mode_misses": sum(r["common_mode"] for r in out),
        "violated_clauses_by_scenario": dict(sorted(clauses.items())),
        "seconds": round(time.perf_counter() - start, 3)}

# 2. Mutation on the refund agent: before and after promotion.
mutants = {name: h for name, (_, h) in mu.REGISTRY.items()}
equivalent = {n for n, h in mutants.items() if ad.behaviourally_equal(CORRECT, h, scenarios, run)}


def tests(suite):
    return {name: (lambda h, s=s: not violations(s, run(s, h))) for name, s in suite}


for label, suite in (("baseline", BASELINE_SUITE), ("promoted", BASELINE_SUITE + mu.PROMOTED)):
    start = time.perf_counter()
    matrix = ad.kill_matrix(mutants, tests(suite))
    t = ad.triage(matrix, equivalent)
    summary[f"mutation_{label}"] = {**t, "tests": len(suite), "seconds": round(time.perf_counter() - start, 3)}
    for name, row in matrix.items():
        rows.append({"part": "kill_matrix", "suite": label, "mutant": name,
                     "operator": mu.REGISTRY[name][0], **row,
                     "violating_scenarios_in_domain": sum(bool(violations(s, run(s, mutants[name]))) for s in scenarios)})

# 3. Which mutants would differential testing against the correct harness have shown?
summary["method_overlap"] = {
    name: {"differential_scenarios": sum(run(s, h) != run(s, CORRECT) for s in scenarios),
           "killed_by_suite": bool(ad.kill_matrix({name: h}, tests(BASELINE_SUITE + mu.PROMOTED))[name]["killers"])}
    for name, h in mutants.items()}

# 4. The Lesson 16.4 table.
for label, chosen in (("without_T3", {k: v for k, v in f16.TESTS.items() if k != "T3"}), ("with_T3", f16.TESTS)):
    matrix = ad.kill_matrix(f16.MUTANTS, chosen)
    summary[f"f16_{label}"] = ad.triage(matrix, {"M5"})
    rows.extend({"part": "f16", "suite": label, "mutant": n, **r} for n, r in matrix.items())

for key, value in summary.items():
    print(key, value)
path = labkit.write_run(LAB, "adequacy", rows, {
    "question": "What do mutation and differential testing each miss on the same seeded faults?",
    "workload": {"configuration": f"toy refund agent, {len(scenarios)} enumerated scenarios, 8 targets; synthetic"},
    "aggregated_metrics": summary,
    "known_limitations": ["toy rule-based models, not language models",
                          "equivalence is judged on the enumerated scenarios only",
                          "hand-written mutants, not an operator distribution"],
})
print(f"wrote {len(rows)} rows to {path}")
