"""Lab D experiment 1: the Lesson 7.5 filter, its required test, and what breaks it.

    python experiments/run_conformal.py

One calibration set is frozen, then applied to in-distribution and shifted test
sets. The claim filter and the all-or-nothing gate use the same splits.
"""
import pathlib
import sys
from fractions import Fraction

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB.parent / "_shared"), str(LAB / "fixtures")]
import labkit  # noqa: E402
import make_outputs  # noqa: E402

labkit.use_impl(LAB)
import conformal as cf  # noqa: E402

ALPHA, N_CAL, N_TEST = "0.2", 499, 2000


def gate_report(outputs, threshold):
    """Same fields as coverage_report for the gate: deliver everything or nothing."""
    sent = [min(s for s, _ in o) > threshold for o in outputs]
    hits = sum(not d or all(ok for _, ok in o) for d, o in zip(sent, outputs))
    return {"n": len(outputs), "hits": hits, "coverage": hits / len(outputs), "ci": cf.binomial_ci(hits, len(outputs)),
            "abstention_rate": 1 - sum(sent) / len(sent),
            "retained_fraction": sum(len(o) for d, o in zip(sent, outputs) if d) / sum(map(len, outputs))}


rows = []

print("required test (iii): fresh calibration set in every trial, scores rounded to 0.1")
sims = []
for n, alpha in ((9, "0.2"), (10, "0.2"), (49, "0.1")):
    trials = 4000
    for world in ("in_dist", "domain_shift"):
        cal = [o["claims"] for o in make_outputs.make(trials * n, "in_dist", 7, digits=1)]
        test = [o["claims"] for o in make_outputs.make(trials, world, 8, digits=1)]
        hits = sum(cf.nonconformity(test[t]) <= cf.conformal_threshold(
            [cf.nonconformity(c) for c in cal[t * n:(t + 1) * n]], alpha) for t in range(trials))
        sims.append({"n": n, "alpha": alpha, "test_world": world, "trials": trials, "coverage": round(hits / trials, 4),
                     "meets_target": cf.meets_target(hits, trials, alpha)})
        print("  ", sims[-1])

cal = make_outputs.make(N_CAL, "in_dist", 1)
policies = {}
for label in ("claims", "judge_v2"):
    for name, score, report in (("filter", cf.nonconformity, cf.coverage_report), ("gate", cf.gate_nonconformity, gate_report)):
        r = [score(o[label]) for o in cal]
        policies[f"{name}/{'adjudicated' if label == 'claims' else 'judge_v2'}"] = (cf.conformal_threshold(r, ALPHA), report)
        if name == "filter":
            rows += [{"part": "calibration", "labels": label, "id": o["id"], "lang": o["lang"],
                      "r": x if x != float("-inf") else "-inf"} for o, x in zip(cal, r)]
record = {"n": N_CAL, "alpha": ALPHA, "k": cf.conformal_rank(N_CAL, ALPHA), "q_hat": {k: v[0] for k, v in policies.items()}}
print("\nfrozen record", record)

tests = {"in_dist": make_outputs.make(N_TEST, "in_dist", 2), "time_shift": make_outputs.make(N_TEST, "time_shift", 2),
         "domain_shift": make_outputs.make(N_TEST, "domain_shift", 2),
         "retrieval_outage": make_outputs.make(N_TEST, "in_dist", 2, outage=True)}
table = []
print(f"\nrequired test (iv): realized coverage on {N_TEST} held-out outputs, target {1 - float(ALPHA)}")
print("  test set          policy              slice  coverage  95% interval      abstain  retained")
for tname, outs in tests.items():
    for pname, (q, report) in policies.items():
        for lang in ("all", "en", "vi"):
            sel = [o["claims"] for o in outs if lang in ("all", o["lang"])]
            rep = report(sel, q)
            table.append({"part": "coverage", "test": tname, "policy": pname, "slice": lang, **rep, "ci": list(rep["ci"])})
            print("  {:<17} {:<19} {:<5}  {:.3f}     [{:.3f}, {:.3f}]   {:.3f}    {:.3f}".format(
                tname, pname, lang, rep["coverage"], *rep["ci"], rep["abstention_rate"], rep["retained_fraction"]))
rows += table

print("\none calibration set is one draw: true coverage of 200 frozen filters on the same large test set")
big = [cf.nonconformity(o["claims"]) for o in make_outputs.make(5000, "in_dist", 3)]
spread = []
for n in (49, 499):
    cov = []
    for s in range(200):
        q = cf.conformal_threshold([cf.nonconformity(o["claims"]) for o in make_outputs.make(n, "in_dist", 1000 + s)], ALPHA)
        cov.append(sum(r <= q for r in big) / len(big))
    cov.sort()
    spread.append({"n_cal": n, "mean": round(sum(cov) / 200, 3), "p5": round(cov[10], 3), "p95": round(cov[189], 3),
                   "share_below_target": round(sum(c < float(1 - Fraction(ALPHA)) for c in cov) / 200, 3)})
    print("  ", spread[-1])

path = labkit.write_run(LAB, "conformal", rows, {
    "question": "Where does the split-conformal guarantee hold, and what does it cost?",
    "workload": {"configuration": f"synthetic outputs, {N_CAL} calibration, {N_TEST} test per set", "record": record},
    "aggregated_metrics": {"simulation": sims, "calibration_draw_spread": spread},
    "confidence": {"method": "exact binomial per test set, threshold held fixed", "confidence_level": 0.95,
                   "intervals": {f"{t['test']}/{t['policy']}": t["ci"] for t in table if t["slice"] == "all"}},
    "known_limitations": ["simulation: shift sizes are chosen in make_outputs.py",
                          "this module's conformal claim filter, not a reproduction of conformal factuality"],
})
print(f"wrote {len(rows)} rows to {path}")
