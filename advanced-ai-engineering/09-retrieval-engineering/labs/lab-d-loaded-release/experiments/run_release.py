"""Lab D experiment: three candidate releases, offline and then under load.

    python experiments/run_release.py
Rankings and service costs come from fixtures/releases.json. Latency is SIMULATED.
"""
import json
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-a-lexical-vs-dense")
from evaluate import evaluate_run, paired_bootstrap, summarize  # noqa: E402
from gate import decide  # noqa: E402
from load_report import load_report  # noqa: E402
from queuesim import poisson_arrivals, simulate  # noqa: E402

LIMITS = {"min_gain": 0.0, "max_slice_loss": 0.05, "max_p99_ms": 200.0, "min_within_slo": 0.98}
SLO_MS, TIMEOUT_MS, REPLICAS, N = 200.0, 300.0, 3, 6000
SLICES = ("identifier", "semantic", "rare_tenant", "fresh")
MIX = {"normal": {s: 1 for s in (*SLICES, "no_relevant")},
       "fresh-heavy": {"identifier": 1, "semantic": 1, "rare_tenant": 1, "fresh": 6, "no_relevant": 1}}
SCENARIOS = [("quiet", 60, "normal", {}), ("busy", 110, "normal", {}),
             ("bursts", 60, "normal", {"burst_every": 50, "burst_size": 40}),   # 60/s plus bursts: about 110/s
             ("overload", 160, "normal", {}), ("fresh-heavy mix", 60, "fresh-heavy", {})]

fix = json.loads((LAB / "fixtures" / "releases.json").read_text())
K, QS = fix["k"], {q["id"]: q for q in fix["queries"]}
grades = {m: {i: {int(d): g for d, g in q[f"{m}_grades"].items()} for i, q in QS.items()} for m in ("offline", "served")}
rows, agg = [], {}


def ndcg(release, setting):
    """query id -> nDCG for one release in setting offline / served / stale."""
    run = {i: q["runs"][release].get(setting, q["runs"][release]["served"]) for i, q in QS.items()}
    per_q = evaluate_run(run, grades["offline" if setting == "offline" else "served"], K)
    rows.extend({"part": setting, "release": release, "query": i, "slice": QS[i]["slice"], **v} for i, v in per_q.items())
    return per_q


def only(per_q, s=None):
    return {i: v["ndcg"] for i, v in per_q.items() if s is None or QS[i]["slice"] == s}


def show(b):
    return "undefined" if b["mean"] is None else f"{b['mean']:+.3f} [{b['lo']:+.3f}, {b['hi']:+.3f}] n={b['n']}"


scores = {r: {m: ndcg(r, m) for m in ("offline", "served", "stale")} for r in fix["releases"]}
print("1. Offline: exact dense search, no tenant filter, every article visible")
agg["offline"] = {}
for r in scores:
    s = summarize(scores[r]["offline"])
    diff = paired_bootstrap(only(scores["current"]["offline"]), only(scores[r]["offline"]))
    agg["offline"][r] = {**s, "vs_current": diff}
    print(f"   {r:12s} nDCG@{K} {s['ndcg']:.3f}  MRR {s['mrr']:.3f}  scored {s['scored']}/{s['queries']}  vs current {show(diff)}")


def replica_mean(release):
    """Expected served nDCG per query when each replica answers a third of the traffic."""
    lag = fix["releases"][release]["stale_replicas"] / REPLICAS
    a, b = only(scores[release]["served"]), only(scores[release]["stale"])
    return {i: None if a[i] is None else (1 - lag) * a[i] + lag * b[i] for i in a}


print("\n2. Served: tenant filter, each release's own filtering, lagging replicas. Difference to current")
agg["served"] = {}
for r in scores:
    base, cand = replica_mean("current"), replica_mean(r)
    res = {"all": paired_bootstrap(base, cand)}
    for s in SLICES:
        ids = [i for i in QS if QS[i]["slice"] == s]
        res[s] = paired_bootstrap({i: base[i] for i in ids}, {i: cand[i] for i in ids})
    rec = [q["runs"][r]["ann_recall"] for q in QS.values() if q["runs"][r]["ann_recall"] is not None]
    agg["served"][r] = {**res, "ann_recall": float(np.mean(rec))}
    print(f"   {r:12s} ANN recall@50 {np.mean(rec):.2f}  " + "  ".join(f"{s}: {show(b)}" for s, b in res.items()))


def load_run(release, rate, mix, burst):
    rng = np.random.default_rng(5)
    ids = sorted(QS)
    p = np.array([MIX[mix][QS[i]["slice"]] for i in ids], float)
    picks = [ids[j] for j in rng.choice(len(ids), N, p=p / p.sum())]
    cancel = [float(rng.uniform(20, 300)) if rng.random() < 0.01 else None for _ in picks]
    arr = poisson_arrivals(rate, N, seed=6, **burst)
    recs, quality = [], []
    for rep in range(REPLICAS):                       # round robin; one server per replica
        mine = range(rep, N, REPLICAS)
        setting = "stale" if rep < fix["releases"][release]["stale_replicas"] else "served"
        recs += simulate([arr[i] for i in mine], [QS[picks[i]]["runs"][release]["ms"] for i in mine],
                         servers=1, timeout_ms=TIMEOUT_MS, cancel_ms=[cancel[i] for i in mine])
        quality += [scores[release][setting][picks[i]]["ndcg"] for i in mine]
    return load_report(recs, quality, SLO_MS)


print(f"\n3. Open-loop load, simulated: {REPLICAS} replicas, timeout {TIMEOUT_MS:.0f} ms, SLO {SLO_MS:.0f} ms, 1% of clients cancel")
agg["load"], agg["gate"] = [], []
for name, rate, mix, burst in SCENARIOS:
    for r in scores:
        rep = load_run(r, rate, mix, burst)
        row = {"scenario": name, "base_rate_per_s": rate, "burst": burst, "release": r, **rep}
        agg["load"].append(row)
        rows.append({"part": "load", **row})
        gate = decide(agg["served"][r]["all"], {s: agg["served"][r][s] for s in SLICES}, rep, LIMITS)
        agg["gate"].append({"scenario": name, "release": r, **gate})
        verdict = "(baseline)" if r == "current" else f"{gate['decision']} {gate['violations'] or ''}"
        print(f"   {name:16s}{r:12s} p50 {rep['p50_ms']:6.1f}  p99 {rep['p99_ms']:6.1f}  timeouts {rep['timeout']:5d}  "
              f"in SLO {rep['within_slo']:.3f}  goodput {rep['goodput_per_s']:6.1f}/s  delivered nDCG {rep['delivered_ndcg']:.3f}  {verdict}")

path = labkit.write_run(LAB, "release", rows, {
    "question": "Which offline winner survives filters, stale replicas and load?",
    "workload": {"configuration": "fixtures/releases.json, 150 queries", "requests": N, "limits": LIMITS},
    "aggregated_metrics": json.loads(json.dumps(agg).replace("Infinity", '"inf"')),
    "confidence": {"method": "paired percentile bootstrap over queries", "confidence_level": 0.95, "intervals": "see vs_current and served"},
    "known_limitations": ["synthetic queries and grades", "service times are assumed costs, replayed", "30 queries per slice"]})
print(f"wrote {len(rows)} rows to {path}")
