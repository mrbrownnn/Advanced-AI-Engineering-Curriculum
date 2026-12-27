"""Lab D: two pipeline versions, traced, swapped part by part, and scored four ways.

    python experiments/run_scoring_matrix.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from bugged_long_file import score_long_file  # noqa: E402
from pipekit import COMPONENTS, V1, V2, meeting, run, swap  # noqa: E402
from scoring import best_mapping, jer, score  # noqa: E402

SECONDS, UEM = 300.0, [(0.0, 300.0)]
MEETINGS = [(seed, n) for n in (2, 3, 4, 6) for seed in range(3)]
SETTINGS = {"collar 0, overlap scored": {}, "collar 0, overlap skipped": {"skip_overlap": True},
            "collar 0.5, overlap scored": {"collar": 0.5}, "collar 0.5, overlap skipped": {"collar": 0.5, "skip_overlap": True}}
PARTS = ("miss", "fa", "confusion")
SYSTEMS = {"v1": V1, "v2": V2, **{f"v1 + v2 {c}": swap(V1, V2, c) for c in COMPONENTS}}
refs = {m: meeting(*m, SECONDS) for m in MEETINGS}
outputs, rows, trace = {}, [], {}
for name, version in SYSTEMS.items():
    for m in MEETINGS:
        def hook(stage, value, ms):
            t = trace.setdefault(name, {}).setdefault(stage, {"ms": 0.0, "first_shape": list(value.shape)})
            t["ms"] += ms
        outputs[name, m] = run(refs[m], version, SECONDS, m[0] * 10 + m[1], hook)
print("stage trace, shapes of the first meeting, mean ms per 5-minute meeting (simulated stages: times say nothing about real models)")
for name in ("v1", "v2"):
    print(f"  {name}: " + "; ".join(f"{s} {tuple(t['first_shape'])} {t['ms'] / len(MEETINGS):.0f} ms" for s, t in trace[name].items()))


def quiet_miss(ref, hyp):
    """Share of the quietest speaker's time that does not carry their name."""
    talk = {}
    for a, b, n in ref:
        talk[n] = talk.get(n, 0) + b - a
    quiet = min(talk, key=talk.get)
    owner = {r: h for h, r in best_mapping(ref, hyp, UEM).items()}.get(quiet)
    mine = [(a, b, "q") for a, b, n in ref if n == quiet]
    s = score(mine, [(a, b, "q") for a, b, n in hyp if n == owner], UEM)
    return s["miss"] / s["total"]


def pooled(name, options, pick=MEETINGS):
    parts = [score(refs[m], outputs[name, m], UEM, **options) for m in pick]
    total = sum(p["total"] for p in parts)
    out = {k: sum(p[k] for p in parts) / total for k in PARTS}
    return {**out, "der": sum(out.values())}


matrix = {}
for label, options in SETTINGS.items():
    for name in SYSTEMS:
        matrix.setdefault(label, {})[name] = pooled(name, options)
        rows += [{"setting": label, "system": name, "meeting": list(m), **score(refs[m], outputs[name, m], UEM, **options)} for m in MEETINGS]
    print(f"\n{label} (exact scorer, pyannote collar semantics, whole-file UEM)")
    for name, s in matrix[label].items():
        print(f"  {name:22s} DER {s['der']:.3f}  miss {s['miss']:.3f}  FA {s['fa']:.3f}  confusion {s['confusion']:.3f}")
identity = {}
print("\nJER, share of the quietest speaker lost, and system speaker count minus true count")
for name in SYSTEMS:
    identity[name] = {"jer": float(np.mean([jer(refs[m], outputs[name, m], UEM) for m in MEETINGS])),
                      "quiet_miss": float(np.mean([quiet_miss(refs[m], outputs[name, m]) for m in MEETINGS])),
                      "count_error": float(np.mean([len({s[2] for s in outputs[name, m]}) - m[1] for m in MEETINGS]))}
    print(f"  {name:22s} JER {identity[name]['jer']:.3f}  quiet speaker lost {identity[name]['quiet_miss']:.2f}  count error {identity[name]['count_error']:+.1f}")

pairs, names = {}, list(SYSTEMS)
for i, a in enumerate(names):
    for b in names[i + 1:]:
        d = [matrix[s][b]["der"] - matrix[s][a]["der"] for s in SETTINGS]
        c = [matrix[s][b]["confusion"] - matrix[s][a]["confusion"] for s in SETTINGS]
        pairs[f"{b} minus {a}"] = {"der": d, "confusion": c, "sign_change": min(d) < 0 < max(d),
                                   "confusion_opposes_der": any(x * y < 0 for x, y in zip(d, c))}
print("\nDER difference under the four settings")
for k, p in pairs.items():
    print(f"  {k:38s} " + " ".join(f"{x:+.3f}" for x in p["der"]) + f"  sign change: {p['sign_change']}  confusion opposes: {p['confusion_opposes_der']}")
rng, vals = np.random.default_rng(0), []
for _ in range(300):
    pick = rng.integers(0, len(MEETINGS), len(MEETINGS))
    r = [[x for x in rows if x["setting"] == "collar 0, overlap scored" and x["system"] == n] for n in ("v1", "v2")]
    vals.append(np.subtract(*[sum(sum(q[i][k] for k in PARTS) for i in pick) / sum(q[i]["total"] for i in pick) for q in (r[1], r[0])]))
ci = [float(q) for q in np.quantile(vals, [0.025, 0.975])]
print(f"v2 minus v1, collar 0, overlap scored: 95% interval over meetings [{ci[0]:+.3f}, {ci[1]:+.3f}]")

boundaries = sum(2 * len(r) for r in refs.values())
gap = max(abs(score(refs[m], outputs["v1", m], UEM, collar=0.5)["der"]
              - score(refs[m], outputs["v1", m], UEM, collar=0.25, semantics="md-eval")["der"]) for m in MEETINGS)
same_number = [float(np.mean([score(refs[m], outputs["v1", m], UEM, collar=0.25, semantics=s)["der"] for m in MEETINGS]))
               for s in ("pyannote", "md-eval")]
print(f"\n{boundaries} reference boundaries. pyannote 0.5 against md-eval 0.25: largest DER gap {gap:.1e}")
print(f"the same printed collar, 0.25: pyannote {same_number[0]:.3f}, md-eval {same_number[1]:.3f}")
long_file = {}
print("\nblock scorer, collar 0, overlap scored; compare with the first table")
for name in SYSTEMS:
    parts = [score_long_file(refs[m], outputs[name, m], UEM) for m in MEETINGS]
    total = sum(p["total"] for p in parts)
    long_file[name] = {k: sum(p[k] for p in parts) / total for k in PARTS}
    print(f"  {name:22s} DER {sum(long_file[name].values()):.3f}  " + "  ".join(f"{k} {v:.3f}" for k, v in long_file[name].items()))
path = labkit.write_run(LAB, "scoring-matrix", rows, {
    "question": "Does the ranking of two versions survive a change of scoring convention, and which part moved?",
    "workload": {"configuration": f"{len(MEETINGS)} simulated meetings of {SECONDS:.0f} s with 2-6 speakers"},
    "aggregated_metrics": {"matrix": matrix, "identity": identity, "pairs": pairs, "v2_minus_v1_ci95": ci, "trace": trace,
                           "boundaries": boundaries, "same_collar_number": same_number, "block_scorer": long_file},
    "confidence": {"method": "bootstrap over meetings, v2 minus v1 only", "confidence_level": 0.95, "intervals": "v2_minus_v1_ci95"},
    "known_limitations": ["simulated pipeline with invented version settings", "stage times are those of the simulator"]})
print(f"wrote {len(rows)} rows to {path}")
