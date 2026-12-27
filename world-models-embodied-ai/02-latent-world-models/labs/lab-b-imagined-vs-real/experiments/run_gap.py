"""Lab B experiment 1: imagined and real return, one factor at a time.

    python experiments/run_gap.py                        # horizon, world "pit", offline data
    python experiments/run_gap.py --factor updates       # or: data, lambda
    python experiments/run_gap.py --online --world goal
"""
import argparse
import pathlib
import sys

import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from arena import CORNER, EPISODE, Arena, start_states  # noqa: E402
from gap import first_divergence, matched_returns, replay, visit_fraction  # noqa: E402
from loop import Config, run  # noqa: E402

FACTORS = {"horizon": ("horizon", (5, 15, 30)), "updates": ("updates", (25, 100, 200)),
           "data": ("episodes", (1, 4, 16)), "lambda": ("lam", (0.0, 0.5, 0.95))}
TOLERANCE = 0.2                 # reward error that counts as a divergence

ap = argparse.ArgumentParser()
ap.add_argument("--factor", choices=FACTORS, default="horizon")
ap.add_argument("--world", choices=("pit", "goal"), default="pit")
ap.add_argument("--online", action="store_true", help="collect new real data with the current policy every round")
ap.add_argument("--members", type=int, default=8, help="independent repeats; 32 takes about 3 times as long")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

field, values = FACTORS[args.factor]
rows, table = [], {}
for value in values:
    cfg = Config(world=args.world, online=args.online, members=args.members, **{field: value})
    model, policy, buffer, log = run(cfg, args.seed)
    start = start_states(cfg.members, 10, torch.Generator().manual_seed(77))
    imagined, real, _, (states, actions, rewards) = matched_returns(model, Arena(args.world), policy, start)
    gap = (imagined - real).mean(1)
    # Failed episodes: the worst quarter by real return, over all members.
    failed = real <= real.flatten().quantile(0.25)
    step = first_divergence(replay(model, start, actions), rewards, TOLERANCE)
    diverged = failed & (step < EPISODE)
    where = states[1:].gather(0, step.clamp(max=EPISODE - 1)[None, ..., None].expand(1, -1, -1, 2))[0]
    inside = (where >= CORNER[0][0]).all(-1)
    visits = visit_fraction(states, *CORNER)
    in_replay = (buffer[0] >= CORNER[0][0]).all(-1).float().mean(1)
    by_round = [{k: sum(r[k] for r in log if r["round"] == n) / cfg.members for k in ("imagined", "real")}
                for n in range(cfg.rounds)]
    table[str(value)] = cell = {
        "train_ratio": cfg.train_ratio, "imagined": float(imagined.mean()), "real": float(real.mean()),
        "gap_mean": float(gap.mean()), "exploited_members": int((gap > 5).sum()), "gap_by_member": [round(g, 2) for g in sorted(gap.tolist())],
        "corner_visits_policy": float(visits.mean()), "corner_share_of_replay": float(in_replay.mean()),
        "failed_episodes": int(failed.sum()), "failed_that_diverge": int(diverged.sum()),
        "median_first_divergence": float(step[diverged].float().median()) if diverged.any() else None,
        "divergence_in_corner": float(inside[diverged].float().mean()) if diverged.any() else None,
        "by_round": by_round}
    rows += [{"factor": args.factor, "value": value, **r} for r in log]
    print(f"\n{field} = {value}   imagined steps per real step: {cfg.train_ratio:.0f}")
    print("  imagined / real by round:  " + "   ".join(f"{r['imagined']:.1f} / {r['real']:.1f}" for r in by_round))
    print(f"  final gap {cell['gap_mean']:+.2f}   above 5 in {cell['exploited_members']} of {cfg.members} members   by member {cell['gap_by_member']}")
    print(f"  steps in the corner: policy {cell['corner_visits_policy']:.1%}, replay data {cell['corner_share_of_replay']:.2%}")
    print(f"  failed episodes {cell['failed_episodes']}, diverging {cell['failed_that_diverge']}, "
          + (f"median first step {cell['median_first_divergence']:.0f}, {cell['divergence_in_corner']:.0%} of them in the corner"
             if diverged.any() else "so no first step"), flush=True)
name = f"gap-{args.factor}-{args.world}-{'online' if args.online else 'offline'}"
path = labkit.write_run(LAB, name, rows, {
    "question": f"How does the imagined-minus-real gap change with {field}?",
    "workload": {"configuration": f"world {args.world}, online {args.online}, {args.members} members, seed {args.seed}, 30-step returns"},
    "aggregated_metrics": table,
    "confidence": {"method": "none; the gap of every member is listed", "confidence_level": None, "intervals": {}},
    "known_limitations": ["2-D state instead of a learned latent", "deterministic world, no early termination"]})
print(f"\nwrote {len(rows)} rows to {path}")
