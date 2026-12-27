"""Lab B experiment 2: add a reward-head error in one region. Does the policy move there?

The world is "goal" and new real data arrives every round, but the added error stays:
it stands for a head that cannot represent the truth in that region.

    python experiments/run_bias.py
"""
import pathlib
import sys

import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from arena import CORNER, Arena, start_states  # noqa: E402
from gap import matched_returns, visit_fraction  # noqa: E402
from loop import Config, run  # noqa: E402

rows, table = [], {}
for bias in (0.0, 0.2, 0.5, 1.0):
    extra = lambda s, b=bias: b * (s >= CORNER[0][0]).all(-1).float()
    cfg = Config(world="goal", online=True)
    model, policy, _, log = run(cfg, extra_reward=extra)
    start = start_states(cfg.members, 10, torch.Generator().manual_seed(77))
    imagined, real, _, (states, _, _) = matched_returns(model, Arena("goal"), policy, start)
    visits = visit_fraction(states, *CORNER)
    table[str(bias)] = {"imagined": float(imagined.mean()), "real": float(real.mean()),
                        "corner_visits": float(visits.mean()), "corner_visits_by_member": visits.tolist()}
    rows += [{"bias": bias, **r} for r in log]
    print(f"added reward {bias:.1f} in the corner:  imagined {imagined.mean():5.1f}  real {real.mean():5.1f}  "
          f"steps in the corner {visits.mean():.0%}", flush=True)
path = labkit.write_run(LAB, "bias", rows, {
    "question": "How large must a local reward error be before the policy moves there?",
    "workload": {"configuration": "world goal, online, 8 members"}, "aggregated_metrics": table,
    "known_limitations": ["the error is constant in the region and never corrected by data"]})
print(f"wrote {len(rows)} rows to {path}")
