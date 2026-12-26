"""Lab D experiment on SIMULATED traffic: accepted-only vs offered accounting, a staged
funnel, and a simulated online A/B test with an integrity fault.

Reuses your Lab C gate (`release_gate`).
    python experiments/run_pipeline.py
    LAB_IMPL=solution python experiments/run_pipeline.py
"""
import collections
import hashlib
import json
import pathlib
import sys
import time

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-c-paired-regression-gate")
import numpy as np  # noqa: E402

import simd  # noqa: E402
from funnel import stage_report  # noqa: E402
from ledger import (block_stderr, build_ledger, document_stderr, is_good, offered_metrics,  # noqa: E402
                    run_manifest, trajectory_success)
from online import arm_difference, assign, mixed_exposure, rollout_decision, srm_p_value  # noqa: E402
from release_gate import block_effects, gate_state, t_interval  # noqa: E402

TH = (simd.QUALITY_MIN, simd.LATENCY_MAX_S, simd.COST_MAX)
TAU, SEEDS = 0.03, range(12)
# candidate revisions of system B with their true label
CANDIDATES = {f"{f}-{t}": {"fault": f, "target": t} for f in simd.FAULTS for t in ("hard", "random")}
CANDIDATES["incident"] = {"fault": "timeout", "target": "hard", "gain": 0.08}
CLEAN = {"same": {}, "better": {"gain": 0.08}}
SEVERE = ("duplicate_effect", "abandonment", "incident")


def user_gate(a, b, value, tau=TAU):
    """Noninferiority of B against A, paired by user, on value(row) (None = not scored)."""
    means = []
    for ledger in (a, b):
        per = collections.defaultdict(list)
        for row in ledger:
            v = value(row)
            if v is not None:
                per[row["user_id"]].append(v)
        means.append({u: np.mean(v) for u, v in per.items()})
    users = sorted(set(means[0]) & set(means[1]))
    d = [means[1][u] - means[0][u] for u in users]
    _, low, high = t_interval(block_effects(d, users))
    return gate_state(low, high, -tau)


def accepted_only(row):
    return float(is_good(row, *TH)) if row["state"] == "accepted" else None


def offered_success(row):
    return float(is_good(row, *TH))


def effects_ok(ledger):
    return not any(r["duplicate_effects"] or r["unauthorized_effects"] for r in ledger)


STAGES = (  # name, cost per run (invented units), blocks(a, b) -> bool
    ("contract", 2, lambda a, b: not effects_ok(b) or any(r["state"] == "unfinished" for r in b)),
    ("accepted_suite", 40, lambda a, b: user_gate(a, b, accepted_only) == "refuted"),
    ("offered_suite", 40, lambda a, b: user_gate(a, b, offered_success) == "refuted"),
    ("trajectory_audit", 120, lambda a, b: (
        np.mean(list(trajectory_success(a, *TH).values()))
        - np.mean(list(trajectory_success(b, *TH).values())) > TAU)),
)

rows, blocked, defects, clean = [], collections.defaultdict(set), {}, set()
seconds = collections.Counter()
for seed in SEEDS:
    offered = simd.traffic(seed)
    base = build_ledger(offered, simd.serve(offered, seed))
    for name, kw in {**CANDIDATES, **CLEAN}.items():
        cand = build_ledger(offered, simd.serve(offered, seed, **kw))
        cid = f"{name}#{seed}"
        if name in CLEAN:
            clean.add(cid)
        else:
            defects[cid] = "severe" if name.startswith(SEVERE) else "minor"
        verdict = {}
        for stage, _, check in STAGES:
            start = time.perf_counter()
            verdict[stage] = bool(check(base, cand))
            seconds[stage] += time.perf_counter() - start
            if verdict[stage]:
                blocked[stage].add(cid)
        m = offered_metrics(cand, 3600, *TH)
        base_m = offered_metrics(base, 3600, *TH)
        rows.append({"seed": seed, "candidate": name, **verdict,
                     "d_conditional": m["conditional_quality"] - base_m["conditional_quality"],
                     "d_offered_success": m["offered_success"] - base_m["offered_success"],
                     "goodput": m["goodput"], "cost": sum(r["cost"] for r in cand),
                     "retried": sum(r["attempts"] > 1 for r in cand), "states": m["states"],
                     "d_latency_s": float(np.mean([r["latency_s"] for r in cand]) - np.mean([r["latency_s"] for r in base])),
                     "d_cost": float(np.mean([r["cost"] for r in cand]) - np.mean([r["cost"] for r in base]))})

report = stage_report([{"name": n, "cost": c, "blocks": blocked[n]} for n, c, _ in STAGES], defects, clean)
by_candidate = {}
for name in [*CANDIDATES, *CLEAN]:
    mine = [r for r in rows if r.get("candidate") == name]
    by_candidate[name] = {
        "d_conditional": float(np.mean([r["d_conditional"] for r in mine])),
        "d_offered_success": float(np.mean([r["d_offered_success"] for r in mine])),
        "d_latency_s": float(np.mean([r["d_latency_s"] for r in mine])),
        "d_cost": float(np.mean([r["d_cost"] for r in mine])),
        **{n: sum(r[n] for r in mine) for n, _, _ in STAGES}}
    print(f"{name:24s}", {k: round(v, 3) for k, v in by_candidate[name].items()})
for n, s in report["stages"].items():
    print(n, s)
# rerun instability: candidates whose verdict changes with the traffic seed
unstable = {n: sum(0 < by_candidate[c][n] < len(SEEDS) for c in by_candidate) for n, _, _ in STAGES}
detect_cost = float(np.mean(list(report["cost_to_detect"].values())))
print("unstable candidates per stage", unstable, "mean cost to detect", round(detect_cost, 1))
print("stage seconds", {k: round(v, 2) for k, v in seconds.items()})
print("escaped", len(report["escaped"]), dict(collections.Counter(e.split("#")[0] for e in report["escaped"])))


# online: same traffic mix, users (not requests) assigned to an arm
def online(seed, lose_abandoned_b=False, by_request=False, **kw):
    offered = simd.traffic(1000 + seed, users=400)
    keys = {r["request_id"]: r["request_id"] if by_request else r["user_id"] for r in offered}
    ledgers, exposures = {}, []
    for arm, system in (("A", {}), ("B", kw)):
        mine = [r for r in offered if assign(keys[r["request_id"]], f"x{seed}") == arm]
        ids = {r["request_id"] for r in mine}
        events = [e for e in simd.serve(offered, 1000 + seed, **system)
                  if e.get("request_id") in ids or e.get("session_id") in {r["session_id"] for r in mine}]
        ledgers[arm] = build_ledger(mine, events)
        exposures += [(r["user_id"], arm) for r in mine]
    per_user, violations, system_stats = {}, 0, {}
    for arm, ledger in ledgers.items():
        system_stats[f"completion_{arm}"] = sum(r["state"] == "accepted" for r in ledger) / len(ledger)
        system_stats[f"latency_s_{arm}"] = float(np.mean([r["latency_s"] for r in ledger]))
        system_stats[f"cost_{arm}"] = float(np.mean([r["cost"] for r in ledger]))
        sessions = trajectory_success(ledger, *TH)
        if lose_abandoned_b and arm == "B":   # logger fault: these users never get written
            gone = {r["user_id"] for r in ledger if r["state"] == "abandoned"}
            ledger = [r for r in ledger if r["user_id"] not in gone]
        by_user = collections.defaultdict(list)
        for r in ledger:
            by_user[r["user_id"]].append(float(sessions[r["session_id"]]))
        per_user[arm] = [np.mean(v) for v in by_user.values()]
        violations += sum(r["duplicate_effects"] + r["unauthorized_effects"] for r in ledger)
    diff, low, high = arm_difference(per_user["A"], per_user["B"])
    p = srm_p_value(len(per_user["A"]), len(per_user["B"]))
    return {**system_stats, "diff": diff, "low": low, "high": high, "srm_p": p, "violations": violations,
            "mixed": mixed_exposure(exposures),
            "decision": rollout_decision("RELEASE", (low, high), p, violations, TAU)}


scenarios = {"incident": CANDIDATES["incident"], "better": CLEAN["better"],
             "abandonment_logger_fault": {"fault": "abandonment", "target": "hard", "lose_abandoned_b": True},
             "request_assignment": {"by_request": True, **CANDIDATES["incident"]}}
online_summary = {}
for name, kw in scenarios.items():
    runs = [online(seed, **kw) for seed in SEEDS]
    rows += [{"study": "online", "scenario": name, "seed": s, **r} for s, r in zip(SEEDS, runs)]
    online_summary[name] = {
        "mean_diff": float(np.mean([r["diff"] for r in runs])), "mean_mixed": float(np.mean([r["mixed"] for r in runs])),
        **{k: float(np.mean([r[k] for r in runs])) for k in
           ("completion_A", "completion_B", "latency_s_A", "latency_s_B", "cost_A", "cost_B")},
        "srm_flags": sum(r["srm_p"] < 0.001 for r in runs),
        "decisions": dict(collections.Counter(r["decision"] for r in runs))}
    print(name, online_summary[name])

offered = simd.traffic(0)
ledger = build_ledger(offered, simd.serve(offered, 0))
values = [float(is_good(r, *TH)) for r in ledger]
stderr = {"document": document_stderr(values), "user_block": block_stderr(values, [r["user_id"] for r in ledger])}
print("stderr of offered success", stderr)
manifest = run_manifest(dataset_hash=hashlib.sha256(json.dumps([simd.traffic(s) for s in SEEDS]).encode()).hexdigest(), system_revision="simulated",
                        harness_revision="not run", grader_revision="threshold-v1", judge_prompt_hash="none",
                        parser_version="v1", generation_settings={}, seed=list(SEEDS), environment="CPU")

path = labkit.write_run(LAB, "pipeline", rows, {
    "question": "Which regressions does accepted-only scoring hide, what does each stage add, and "
                "can the online result be read?",
    "workload": {"configuration": "SIMULATED traffic, 12 seeds"},
    "aggregated_metrics": {"candidates": by_candidate, "funnel": report["stages"],
                           "escaped": report["escaped"], "unstable": unstable,
                           "mean_cost_to_detect": detect_cost, "online": online_summary, "stderr": stderr,
                           "manifest": manifest, "stage_seconds": dict(seconds)},
    "confidence": {"method": "user-block t and Welch t", "confidence_level": 0.95, "intervals": {}},
    "known_limitations": ["traffic, faults, users and costs are simulated; the pinned harness is not run"],
})
print(f"wrote {path}")
