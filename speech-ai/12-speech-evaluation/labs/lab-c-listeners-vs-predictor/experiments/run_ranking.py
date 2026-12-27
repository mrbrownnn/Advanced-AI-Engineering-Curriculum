"""Lab C experiment 2: does the toy predictor reproduce the listener ranking?

Five systems. "wide" spreads their defects over the scale, "close" puts them near each other. In the
out-of-domain cells ONE random system gets a defect that the predictor never saw, with the same
severity, so the listeners' opinion of it does not change. TOY predictor, SIMULATED listeners.

    python experiments/run_ranking.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from agreement import largest_gaps, predicted_mos, srcc, system_means  # noqa: E402
from listening import all_separated, panel_bootstrap  # noqa: E402
from panel import acr_panel  # noqa: E402
from toy_predictor import JUDGE_ID, ToyPredictor, clip, frames, quality, to_model_rate  # noqa: E402

REPEATS, LISTENERS, ITEMS, THRESHOLD = 20, 24, 12, 0.8
SEVERITY = {"wide": [0.05, 0.28, 0.5, 0.72, 0.95], "close": [0.42, 0.46, 0.5, 0.54, 0.58]}
OTHER_JUDGES = [j for j in (0, 7, 14, 21, 35, 42, 49, 56) if j != JUDGE_ID]
model = ToyPredictor(seed=0)


def listen(audio, resample):
    """The predictor's features of every clip, [system][item]."""
    return [[frames(to_model_rate(x, resample)) for x in s] for s in audio]


def predict(features, judge=JUDGE_ID):
    return np.array([[predicted_mos(model.frame_outputs(f, judge)) for f in s] for s in features])


rows, cells, example = [], {}, None
for spread, sev in SEVERITY.items():
    for domain in ("in", "out"):
        r = []
        for k in range(REPEATS):
            odd = int(np.random.default_rng((8, k)).integers(5)) if domain == "out" else None
            audio = [[clip("dropout" if s == odd else "noise", v, (11, k, s, i)) for i in range(ITEMS)]
                     for s, v in enumerate(sev)]
            heard = acr_panel([quality(v) for v in sev], LISTENERS, ITEMS, seed=(12, k))
            mos, heard_by_model = system_means(heard), listen(audio, "polyphase")
            pred = predict(heard_by_model)
            row = {"spread": spread, "domain": domain, "set": k, "odd_system": odd,
                   "separated": all_separated([panel_bootstrap(h, 200, k) for h in heard]),
                   "mos": mos.tolist(), "predicted": pred.mean(1).tolist(), "srcc": srcc(mos, pred.mean(1))}
            for method in ("linear", "skipped"):
                other = predict(listen(audio, method)).mean(1)
                row |= {f"srcc_{method}": srcc(mos, other), f"mean_{method}": float(other.mean())}
            swaps = [predict(heard_by_model, j).mean(1) for j in OTHER_JUDGES]
            row["judge_swaps_that_change_the_ranking"] = sum(
                np.argsort(s).tolist() != np.argsort(pred.mean(1)).tolist() for s in swaps)
            row["judge_swap_mean_range"] = [float(min(s.mean() for s in swaps)), float(max(s.mean() for s in swaps))]
            if domain == "out":
                row["odd_gap"] = float(pred[odd].mean() - mos[odd])
                row["largest_gaps_on_odd_system"] = sum(s == odd for s, _, _ in largest_gaps(pred, heard.mean(1), 5))
            r.append(row)
        rows += r
        c = {"passes": float(np.mean([x["srcc"] >= THRESHOLD for x in r])), "median_srcc": float(np.median([x["srcc"] for x in r])),
             "separated": float(np.mean([x["separated"] for x in r])),
             "passes_linear": float(np.mean([x["srcc_linear"] >= THRESHOLD for x in r])),
             "passes_skipped": float(np.mean([x["srcc_skipped"] >= THRESHOLD for x in r])),
             "predicted_mean": float(np.mean([x["predicted"] for x in r])),
             "predicted_mean_skipped": float(np.mean([x["mean_skipped"] for x in r])),
             "judge_swaps_changing_rank": float(np.mean([x["judge_swaps_that_change_the_ranking"] for x in r]) / len(OTHER_JUDGES))}
        if domain == "out":
            c["odd_system_predicted_minus_listener"] = float(np.mean([x["odd_gap"] for x in r]))
            c["top5_gaps_on_odd_system"] = float(np.mean([x["largest_gaps_on_odd_system"] for x in r]))
        cells[f"{spread} / {domain}-domain"] = c
        print(f"{spread:5s} {domain}-domain: " + "  ".join(f"{k} {v:.2f}" for k, v in c.items()))
for name, test in (("intervals separated and in domain", lambda x: x["separated"] and x["domain"] == "in"),
                   ("everything else", lambda x: not (x["separated"] and x["domain"] == "in"))):
    s = [x["srcc"] >= THRESHOLD for x in rows if test(x)]
    cells[name] = {"sets": len(s), "passes": sum(s)}
    print(f"{name}: SRCC >= {THRESHOLD} in {sum(s)} of {len(s)} sets")
path = labkit.write_run(LAB, "ranking", rows, {
    "question": "Does predicted MOS reproduce the listener ranking only with separated intervals and in-domain systems?",
    "workload": {"configuration": f"5 systems, {ITEMS} synthetic clips each, {LISTENERS} simulated listeners, {REPEATS} sets per cell"},
    "aggregated_metrics": cells,
    "confidence": {"method": "listener-and-item bootstrap inside each set", "confidence_level": 0.95, "intervals": {}},
    "known_limitations": ["toy predictor, not UTMOS", "listener opinion is an assumed function of defect severity",
                          "one trained predictor"]})
print(f"wrote {len(rows)} rows to {path}")
