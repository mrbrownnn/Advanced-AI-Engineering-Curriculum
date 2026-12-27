"""Lab A experiment: tokenizer audit, then contract mismatches on replayed trajectories.

All data are synthetic (dataset.py), so every number is a result about those assumptions.

    python experiments/run_audit.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from bugged_adapter import Adapter  # noqa: E402
from dataset import DIMS, RECIPES, load, stack  # noqa: E402
from replay import commands, gain_offset, integrate  # noqa: E402
from tokenizer import audit, decode, encode, fit_bounds  # noqa: E402

BINS = (64, 128, 256, 1024)
data = {name: load(name) for name in RECIPES}
own = data["arm_a"]
held = stack(own.held_out)
bounds = {(name, m): fit_bounds(stack(d.train), m) for name, d in data.items() for m in ("minmax", "percentile")}
rows, table = [], {}

print("AUDIT on held-out arm_a (dx in mm, dyaw in mrad)")
for method in ("minmax", "percentile"):
    for bins in BINS:
        got = audit(held, *bounds["arm_a", method], bins)
        for d, dim in enumerate(DIMS):
            rows.append({"part": "audit", "method": method, "bins": bins, "dim": dim,
                         **{k: float(v[d]) for k, v in got.items()}})
        table[f"{method} / B={bins}"] = {DIMS[d]: {k: float(v[d]) for k, v in got.items()} for d in range(7)}
        print(f"  {method:10s} B={bins:4d}  dx mean {got['mean_abs'][0] * 1e3:6.3f} max {got['max_abs'][0] * 1e3:6.2f}"
              f"  dyaw mean {got['mean_abs'][5] * 1e3:6.3f} max {got['max_abs'][5] * 1e3:6.2f}"
              f"  clipped {got['clip_rate'][:6].mean():.2%}")

print("TAILS: mean error on dx in mm, minmax against percentile, as the recorded jumps grow")
tails = {}
for size in (0.0, 1.0, 3.0, 10.0):
    d = load("arm_a", jump_size=size)
    train, test = stack(d.train), stack(d.held_out)
    for bins in BINS:
        pair = [float(audit(test, *fit_bounds(train, m), bins)["mean_abs"][0]) * 1e3 for m in ("minmax", "percentile")]
        tails[f"jump x{size:g} / B={bins}"] = pair
        rows.append({"part": "tails", "jump_size": size, "bins": bins, "minmax_mm": pair[0], "percentile_mm": pair[1]})
    print(f"  jump x{size:<4g}" + "".join(
        "  B={} {:.3f} / {:.3f}".format(b, *tails[f"jump x{size:g} / B={b}"]) for b in BINS))


def tokenized(encode_with, decode_with, bins):
    return lambda a: decode(encode(a, *encode_with, bins), *decode_with, bins)


def adapter_path():
    lo, hi = bounds["arm_a", "percentile"]
    adapter = Adapter({"arm_a": {"q01": lo, "q99": hi, "mask": np.array([True] * 6 + [False])}})
    return lambda a: adapter.to_actions(adapter.to_ids(a, "arm_a"), "arm_a")


pct, mm = bounds["arm_a", "percentile"], bounds["arm_a", "minmax"]
CASES = {  # name: (how actions change, frame assumed by the robot)
    "percentile, B=256": (tokenized(pct, pct, 256), "base"),
    "percentile, B=128 (half)": (tokenized(pct, pct, 128), "base"),
    "minmax, B=256": (tokenized(mm, mm, 256), "base"),
    "minmax, B=128 (half)": (tokenized(mm, mm, 128), "base"),
    "statistics of arm_a_second_site": (tokenized(pct, bounds["arm_a_second_site", "percentile"], 256), "base"),
    "statistics of arm_b": (tokenized(pct, bounds["arm_b", "percentile"], 256), "base"),
    "controller at 3x the rate": (lambda a: commands(a, own.hz, 3 * own.hz), "base"),
    "3x the rate, speed kept": (lambda a: commands(a, own.hz, 3 * own.hz, keep_speed=True), "base"),
    "base deltas read as hand deltas": (lambda a: a, "hand"),
    "deployment adapter": (adapter_path(), "base"),
}
print(f"REPLAY end-point error over {len(own.held_out)} held-out episodes")
errors = {}
for name, (change, frame) in CASES.items():
    for i, e in enumerate(own.held_out):
        want, want_r = integrate(e.actions, e.start_rotation, "base")
        got, got_r = integrate(change(e.actions), e.start_rotation, frame)
        angle = np.degrees(np.arccos(np.clip((np.trace(got_r.T @ want_r) - 1) / 2, -1, 1)))
        errors.setdefault(name, []).append((np.linalg.norm(got[-1] - want[-1]) * 1e3, angle))
        rows.append({"part": "replay", "case": name, "episode": i, "steps": len(e.actions),
                     "end_mm": float(errors[name][-1][0]), "end_deg": float(angle)})
replay = {}
for name, e in errors.items():
    mm_, deg = np.array(e).T
    replay[name] = {"median_mm": float(np.median(mm_)), "max_mm": float(mm_.max()), "median_deg": float(np.median(deg))}
    print(f"  {name:34s} median {np.median(mm_):7.1f} mm  max {mm_.max():7.1f} mm  turn {np.median(deg):6.2f} deg")

half = np.array(errors["percentile, B=128 (half)"])[:, 0]
wins = {name: int((np.array(errors[name])[:, 0] > half).sum()) for name in CASES if name.startswith("statistics")}
print(f"episodes where wrong statistics hurt more than half the bins (same bounds): {wins}")
print("GAIN and OFFSET after decoding (1 and 0 are right)")
for name in ("statistics of arm_a_second_site", "statistics of arm_b"):
    gain, offset = gain_offset(np.clip(held, *pct)[:, :6], CASES[name][0](held)[:, :6])
    replay[name].update(gain=gain.tolist(), offset=offset.tolist())
    print(f"  {name:34s} gain dx dy dz {np.round(gain[:3], 2)}  "
          f"offset dx {offset[0] * 1e3:.2f} mm, dpitch {np.degrees(offset[4]):.2f} deg per step")

path = labkit.write_run(LAB, "audit", rows, {
    "question": "Which costs more: coarser bins, clipping, or a broken action contract?",
    "workload": {"configuration": "synthetic arm_a, 60 training and 30 held-out episodes, 10 Hz"},
    "aggregated_metrics": {"audit": table, "tails_dx_mm": tails, "replay": replay, "episodes_worse_than_half_bins": wins},
    "known_limitations": ["synthetic reaches with assumed speed and jump distributions",
                          "open-loop integration: no controller, no policy, no visual correction"]})
print(f"wrote {len(rows)} rows to {path}")
