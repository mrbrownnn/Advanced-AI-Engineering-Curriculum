"""Lab A experiment: estimator error by stratum, margin policies near the limit, trimming safety.

Calibrates on one seed and evaluates on another, for each tokenizer revision, and also applies
margins fitted on toy-v1 to toy-v2 traffic. All content is synthetic.
    python experiments/run_admission.py
"""
import pathlib
import random
import sys
import time

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import corpus  # noqa: E402
import toytok  # noqa: E402
from admission import Category, Limits, Unit, admit, atomic_groups, protocol_violations  # noqa: E402
from bugged_margin import MarginModel  # noqa: E402
from counting import approx_message_tokens, calibrate_margin, error_summary, margin_tokens  # noqa: E402

CAL_SEED, EVAL_SEED, N = 11, 12, 60


def measure(seed, rev):
    base = toytok.server_usage({"input": ""}, rev=rev)
    return [{"stratum": s, "exact": toytok.server_usage({"history": [m], "input": ""}, rev=rev) - base,
             "heuristic": approx_message_tokens(m)} for s, m in corpus.messages(N, seed)]


rows, summary = [], {"error": {}, "policies": [], "trimming": {}}
cal = {rev: measure(CAL_SEED, rev) for rev in toytok.REVISIONS}
for rev in toytok.REVISIONS:
    summary["error"][rev] = error_summary(cal[rev])
    print(f"\n{rev}: heuristic error by stratum (negative = under-count)")
    for s, e in summary["error"][rev].items():
        print(f"  {s:12s} mean {e['mean_signed']:+.2f}  abs {e['mean_abs']:.2f}  worst {e['worst_under']:+.2f}")

print("\nmargin policies on held-out messages, limit drawn at 0.7-1.3x the exact size")
for fit_rev, use_rev in (("toy-v1", "toy-v1"), ("toy-v2", "toy-v2"), ("toy-v1", "toy-v2")):
    rates = calibrate_margin(cal[fit_rev])
    pooled = calibrate_margin([{**s, "stratum": "all"} for s in cal[fit_rev]])
    mean_rate = sum(max(0, s["exact"] - s["heuristic"]) / s["heuristic"] for s in cal[fit_rev]) / len(cal[fit_rev])
    team = MarginModel().fit(cal[fit_rev])
    policies = {
        "none": lambda s, h: h,
        "one_mean_rate": lambda s, h: h + round(mean_rate * h),
        "one_worst_rate": lambda s, h: h + margin_tokens("all", h, pooled),
        "per_stratum": lambda s, h: h + margin_tokens(s, h, rates),
        "team_margin": lambda s, h: team.reserve(s, h),
    }
    for name, reserve_for in policies.items():
        rng = random.Random(5)      # same limits for every policy: paired comparison
        unsafe = false_reject = unused = fits = 0
        for i, s in enumerate(measure(EVAL_SEED, use_rev)):
            limit = round(s["exact"] * rng.uniform(0.7, 1.3))
            need = reserve_for(s["stratum"], s["heuristic"])
            admitted, ok = need <= limit, s["exact"] <= limit
            fits += ok
            unsafe += admitted and not ok
            false_reject += ok and not admitted
            unused += max(0, need - s["exact"])
            rows.append({"part": "policy", "fit": fit_rev, "use": use_rev, "policy": name, "i": i, **s,
                         "limit": limit, "reserved": need, "admitted": admitted, "fits": ok})
        n = i + 1
        out = {"fit": fit_rev, "use": use_rev, "policy": name, "n": n, "unsafe_admits": unsafe, "over_limit": n - fits,
               "false_rejects": false_reject, "fitting": fits, "mean_unused_margin": round(unused / n, 1)}
        summary["policies"].append(out)
        print(f"  fit {fit_rev} use {use_rev} {name:15s} unsafe {unsafe:3d}/{n - fits}  "
              f"false rejects {false_reject:3d}/{fits}  unused {out['mean_unused_margin']:.1f} tok")

rng = random.Random(7)
bad = {"message": 0, "group": 0}
TRIALS = 300


def size(m):
    return toytok.server_usage({"history": [m], "input": ""}) - toytok.server_usage({"input": ""})


for t in range(TRIALS):
    h = corpus.history(rng)
    budget = round(sum(map(size, h)) * rng.uniform(0.2, 0.95))
    groups = atomic_groups(h)
    d = admit([Category("history", 3, [Unit(str(i), sum(map(size, g))) for i, g in enumerate(groups)], drop_from="first")],
              Limits(input=budget), 0)
    kept = [m for i in d.placed_ids["history"] for m in groups[int(i)]]
    v = {"message": protocol_violations(corpus.trim_by_message(h, budget, size)), "group": protocol_violations(kept)}
    for k in bad:
        bad[k] += bool(v[k])
    rows.append({"part": "trim", "trial": t, "budget": budget, "violations": v})
summary["trimming"] = {"trials": TRIALS, "invalid_by_message": bad["message"], "invalid_by_group": bad["group"]}
print("\ntrimming:", summary["trimming"])

texts = [m["content"] for _, m in corpus.messages(200, 99)]
t0 = time.perf_counter()
for x in texts:
    toytok._encode.__wrapped__(x, "toy-v1")     # bypass the cache
t1 = time.perf_counter()
for x in texts:
    approx_message_tokens({"role": "user", "content": x})
t2 = time.perf_counter()
summary["counting_us_per_message"] = {"exact": round((t1 - t0) / len(texts) * 1e6, 2), "heuristic": round((t2 - t1) / len(texts) * 1e6, 2)}
print("count time, this machine, toy tokenizer (us/message):", summary["counting_us_per_message"])

print("wrote", labkit.write_run(LAB, "admission", rows, {
    "question": "Does heuristic count error vary enough by content that one universal margin is not adequate?",
    "workload": {"configuration": f"synthetic messages, {N} per stratum, calibration seed {CAL_SEED}, held-out seed {EVAL_SEED}"},
    "aggregated_metrics": summary,
    "known_limitations": ["toy tokenizer and protocol", "synthetic text", "count time is for the toy tokenizer only"]}))
