"""Lab A experiment: generator support, shrink outcomes, and a flaky fault.

Writes results/<stamp>-search/{raw.jsonl,result.yaml}.
    python experiments/run_search.py
    LAB_IMPL=solution python experiments/run_search.py
"""
import pathlib
import sys
import time
from dataclasses import replace

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import numpy as np  # noqa: E402

from generators import gen_constructive, in_domain, support_report  # noqa: E402
from machine import find_duplicate_effect  # noqa: E402
from oracle import signature, violations  # noqa: E402
from payments import BUGGY, run, show  # noqa: E402
from shrink import replay, shrink, shrink_any_failure  # noqa: E402
from traces import F16_ORIGINAL  # noqa: E402
from unconstrained import gen_unconstrained  # noqa: E402

DRAWS, SEEDS, SHRINKS = 1000, range(5), 40
rows, summary = [], {}


def flaky_execute(p, tries, rng, target):
    """A lost acknowledgement that only happens with probability p; retry up to `tries` times."""
    def execute(trace, config):
        out = None
        for _ in range(tries):
            drawn = tuple(
                replace(s, faults=tuple("none" if f == "ack_lost" and rng.random() > p else f for f in s.faults))
                if s.kind == "transfer" else s for s in trace)
            out = run(drawn, config)
            if target in violations(out):
                break
        return out
    return execute


# 1. Same raw-draw budget for both generators.
for name, gen in (("filtered", gen_unconstrained), ("constructive", gen_constructive)):
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        start = time.perf_counter()
        rep = support_report([gen(rng) for _ in range(DRAWS)])
        rows.append({"part": "support", "generator": name, "seed": seed,
                     "seconds": round(time.perf_counter() - start, 3), **rep})
    part = [r for r in rows if r["part"] == "support" and r["generator"] == name]
    summary[name] = {k: round(float(np.mean([r[k] for r in part])), 4)
                     for k in ("rejection_rate", "boundary_reach", "failure_yield", "transitions")}
    summary[name]["boundary_hits_per_seed"] = {
        c: round(float(np.mean([r["boundary_hits"][c] for r in part])), 1) for c in part[0]["boundary_hits"]}

    # 2. Minimise the first SHRINKS failing valid draws: two shrinkers, two orders.
    rng = np.random.default_rng(100)
    failing = []
    for _ in range(20000):
        t = gen(rng)
        if in_domain(t) and signature(run(t)):
            failing.append(t)
        if len(failing) == SHRINKS:
            break
    for label, order in (("delete_first", ("delete", "fault", "cancel", "amount")),
                         ("fault_first", ("fault", "cancel", "amount", "delete"))):
        stats = []
        for t in failing:
            target = signature(run(t))
            good = shrink(t, target, order=order)
            naive = shrink_any_failure(t, order=order)
            stats.append({
                "ratio": len(good.trace) / len(t), "calls": good.predicate_calls,
                "replay": replay(good.trace, target), "valid": in_domain(good.trace),
                "naive_left_domain": not in_domain(naive.trace),
                "naive_lost_signature": target not in violations(run(naive.trace)),
            })
            rows.append({"part": "shrink", "generator": name, "order": label,
                         "signature": list(target), **stats[-1]})
        summary[name][f"shrink_{label}"] = {
            "n": len(stats), **{k: round(float(np.mean([s[k] for s in stats])), 3) for k in stats[0]}}

# 3. Nondeterminism.
target = signature(run(F16_ORIGINAL))
for tries in (1, 3, 10):
    lengths, rates = [], []
    for seed in range(30):
        try:
            r = shrink(F16_ORIGINAL, target, BUGGY,
                       execute=flaky_execute(0.6, tries, np.random.default_rng(seed), target))
        except ValueError:
            rows.append({"part": "flaky", "tries": tries, "seed": seed, "start_reproduced": False})
            continue
        rate = replay(r.trace, target, n=50,
                      execute=flaky_execute(0.6, 1, np.random.default_rng(1000 + seed), target)) / 50
        lengths.append(len(r.trace))
        rates.append(rate)
        rows.append({"part": "flaky", "tries": tries, "seed": seed, "start_reproduced": True,
                     "length": len(r.trace), "replay_rate": rate})
    summary[f"flaky_tries_{tries}"] = {
        "runs_that_started": len(lengths),
        "share_reaching_2_steps": round(float(np.mean([n == 2 for n in lengths])), 3),
        "mean_final_length": round(float(np.mean(lengths)), 3),
        "mean_replay_rate": round(float(np.mean(rates)), 3)}

# 4. The state machine's original trace and its minimized form.
original = find_duplicate_effect(seed=16)
target = signature(run(original))
minimized = shrink(original, target)
summary["state_machine"] = {"original": show(original).splitlines(), "minimized": show(minimized.trace).splitlines(),
                            "replays": replay(minimized.trace, target),
                            "predicate_calls": minimized.predicate_calls}
rows.extend({"part": "machine_shrink_log", "op": e["op"], "verdict": e["verdict"]} for e in minimized.log)

for key, value in summary.items():
    print(key, value)
path = labkit.write_run(LAB, "search", rows, {
    "question": "What do constructive generation and signature-aware shrinking change, at equal raw-draw budget?",
    "workload": {"configuration": f"F-16 toy payment service; {DRAWS} draws x {len(SEEDS)} seeds; synthetic"},
    "aggregated_metrics": summary,
    "known_limitations": ["toy model, not a production system",
                          "the constructive generator is learner-written, so reach depends on that design"],
})
print(f"wrote {len(rows)} rows to {path}")
