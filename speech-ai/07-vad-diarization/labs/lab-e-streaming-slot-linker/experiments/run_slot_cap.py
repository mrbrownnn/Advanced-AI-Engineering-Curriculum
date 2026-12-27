"""Lab E: DER below and above a 4-slot cap, with and without a relabel-only linker.

    python experiments/run_slot_cap.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from breakdown import PARTS, error_floor, increase_shares, pooled, split_at_cap  # noqa: E402
from linker import activity_unchanged, link, relabel  # noqa: E402
from slotkit import SLOTS, components, conversation, stream  # noqa: E402

COUNTS, PER_COUNT, MIN_NEW = (2, 3, 4, 5, 6, 8, 10), 10, 15


def data(first_seed, short):
    for n in COUNTS:
        for seed in range(first_seed, first_seed + PER_COUNT):
            turns, total = conversation(seed, n, 240.0, short)
            yield n, seed, stream(turns, total, seed)


def oracle(ref, runs):
    """Every run gets the true speaker who talks most inside it. Two active runs may then share a name."""
    return [int(ref[r.start:r.end].sum(0).argmax()) for r in runs]


# The threshold comes from development sessions with ordinary turns, never from the test seeds.
dev = list(data(1000, False))
tuning = {}
for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
    tuning[t] = pooled([components(ref, relabel(runs, link(runs, t, MIN_NEW), len(ref))) for _, _, (ref, _, runs) in dev])["der"]
threshold = min(tuning, key=tuning.get)
print("development DER by threshold: " + "  ".join(f"{t}: {d:.3f}" for t, d in tuning.items()) + f"  -> {threshold}")

rows, summary = [], {}
for turns_kind, short in (("ordinary turns", False), ("short turns", True)):
    results = {}
    for n, seed, (ref, active, runs) in data(0, short):
        arms = {"slots as names": active,
                "linker": relabel(runs, link(runs, threshold, MIN_NEW), len(ref)),
                "linker, min_new 0": relabel(runs, link(runs, threshold, 0), len(ref)),
                "linker, no cannot-link": relabel(runs, link(runs, threshold, MIN_NEW, cannot_link=False), len(ref)),
                "true speaker per run": relabel(runs, oracle(ref, runs), len(ref))}
        for arm, hyp in arms.items():
            row = {"turns": turns_kind, "arm": arm, "speakers": n, "seed": seed, "names": int(hyp.any(0).sum()),
                   "activity_unchanged": activity_unchanged(active, hyp), "floor": error_floor(ref.sum(0), SLOTS), **components(ref, hyp)}
            rows.append(row)
            results.setdefault(arm, []).append(row)
    print(f"\n{turns_kind}\n{'arm':24s} {'side':6s} {'DER':>6s} {'miss':>6s} {'FA':>6s} {'conf':>6s}   activity unchanged in")
    summary[turns_kind] = {}
    for arm, sessions in results.items():
        below, above = split_at_cap(sessions, SLOTS)
        same = sum(s["activity_unchanged"] for s in sessions)
        summary[turns_kind][arm] = {"below": below, "above": above, "sessions_with_unchanged_activity": same,
                                    "by_count": {n: pooled([s for s in sessions if s["speakers"] == n])["der"] for n in COUNTS},
                                    "names_minus_truth_above": float(np.mean([s["names"] - s["speakers"] for s in sessions if s["speakers"] > SLOTS]))}
        for side, p in (("<= cap", below), ("> cap", above)):
            print(f"{arm:24s} {side:6s} {p['der']:6.3f} {p['miss']:6.3f} {p['fa']:6.3f} {p['confusion']:6.3f}   {same}/{len(sessions)}")
    raw = results["slots as names"]
    shares = increase_shares(*split_at_cap(raw, SLOTS))
    floor = float(np.average([s["floor"] for s in raw if s["speakers"] > SLOTS], weights=[s["total"] for s in raw if s["speakers"] > SLOTS]))
    a, b = ([s for s in results[k] if s["speakers"] > SLOTS] for k in ("slots as names", "linker"))
    rng, diffs = np.random.default_rng(0), []
    for _ in range(1000):
        pick = rng.integers(0, len(a), len(a))
        diffs.append(pooled([b[i] for i in pick])["der"] - pooled([a[i] for i in pick])["der"])
    ci = [float(q) for q in np.quantile(diffs, [0.025, 0.975])]
    summary[turns_kind] |= {"increase_shares": shares, "naming_floor_above": floor, "linker_minus_raw_above_ci95": ci}
    print("share of the DER increase above the cap: " + ", ".join(f"{k} {shares[k]:+.2f}" for k in PARTS)
          + f"; naming floor {floor:.3f}; linker minus raw above the cap, 95% interval [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    print("DER by true count: " + "; ".join(f"{arm}: " + " ".join(f"{n}:{d:.2f}" for n, d in summary[turns_kind][arm]["by_count"].items())
                                             for arm in ("slots as names", "linker")))
    print(f"linker names minus true count above the cap: {summary[turns_kind]['linker']['names_minus_truth_above']:+.1f}")
path = labkit.write_run(LAB, "slot-cap", rows, {
    "question": "Is the error above the cap confusion, and does relabeling recover it without touching miss and FA?",
    "workload": {"configuration": f"{len(COUNTS) * PER_COUNT} simulated sessions of 240 s per turn style, {SLOTS} slots"},
    "aggregated_metrics": {"threshold": threshold, "development_der": tuning, **summary},
    "confidence": {"method": "paired bootstrap over sessions above the cap", "confidence_level": 0.95, "intervals": "inside aggregated_metrics"},
    "known_limitations": ["the slot reuse rule is an assumption of the simulator", "random voices, no similar speakers", "one vector per run"]})
print(f"wrote {len(rows)} rows to {path}")
