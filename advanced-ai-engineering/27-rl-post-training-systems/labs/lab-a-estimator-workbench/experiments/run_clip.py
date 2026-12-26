"""Lab A experiment 3: when does the clip act, and does a higher upper clip delay entropy collapse?

Run it once with the trainer as shipped and once after the repair.

    python experiments/run_clip.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from bandit import crossing_step, entropy  # noqa: E402
from bugged_trainer import TrainConfig, Trainer  # noqa: E402

K, STEPS, SEEDS, THRESHOLD = 50, 100, 20, 1.5      # THRESHOLD in nats; ln 50 = 3.91


def train(seed, kind="random rewards", **cfg):
    rng = np.random.default_rng([11, seed])
    logits, reward = rng.normal(0, 1, K), rng.random(K)
    if kind == "rare actions pay":
        reward = (np.argsort(np.argsort(logits)) < 10).astype(float)
    t = Trainer(logits, reward, TrainConfig(**cfg), seed)
    curve = [entropy(t.logits)]
    for _ in range(STEPS):
        t.train_step()
        curve.append(entropy(t.logits))
    return t, curve


rows, clip, crossing = [], {}, {}
for minibatches in (1, 4):
    logs = [l for seed in range(SEEDS) for l in train(seed, minibatches=minibatches)[0].logs if l.step < 20]
    for m in range(minibatches):
        sel = [l for l in logs if l.minibatch == m]
        clip[f"{minibatches} per batch, minibatch {m}"] = {
            "upper": float(np.mean([l.clip_upper for l in sel])), "lower": float(np.mean([l.clip_lower for l in sel])),
            "largest_ratio": max(l.ratio_max for l in sel)}
for key, c in clip.items():
    print(f"{key:28s} clipped above {c['upper']:.3f}  below {c['lower']:.3f}  largest ratio {c['largest_ratio']:.2f}")

def mean_reward(t):
    p = np.exp(t.logits - t.logits.max())
    return float(p @ t.reward / p.sum())


for kind, lr in (("random rewards", 0.5), ("random rewards", 2.0), ("rare actions pay", 0.5), ("rare actions pay", 2.0)):
    steps, final = {}, {}
    for eps_h in (0.2, 0.28, 10.0):
        steps[eps_h], final[eps_h] = [], []
        for seed in range(SEEDS):
            t, curve = train(seed, kind, lr=lr, eps_h=eps_h)
            steps[eps_h].append(crossing_step(curve, THRESHOLD))
            final[eps_h].append(mean_reward(t))
            rows.append({"reward": kind, "lr": lr, "eps_h": eps_h, "seed": seed, "crossing_step": steps[eps_h][-1],
                         "final_entropy": curve[-1], "final_expected_reward": final[eps_h][-1],
                         "entropy_every_5": [round(h, 4) for h in curve[::5]]})
    for eps_h in (0.28, 10.0):
        both = [(a, b) for a, b in zip(steps[0.2], steps[eps_h]) if a is not None and b is not None]
        diff = [b - a for a, b in both]
        boot = np.random.default_rng(0).choice(diff, (2000, len(diff))).mean(axis=1) if diff else [np.nan]
        lo, hi = np.quantile(boot, [0.025, 0.975])
        crossing[f"{kind}, lr {lr}: eps_h {eps_h} minus 0.2"] = {
            "mean_delay_steps": float(np.mean(diff)) if diff else None, "ci95": [float(lo), float(hi)],
            "pairs": len(diff), "censored": SEEDS - len(diff),
            "mean_crossing_at_0.2": float(np.mean([a for a, _ in both])) if both else None,
            "final_reward": {str(e): float(np.mean(final[e])) for e in (0.2, eps_h)}}
for key, c in crossing.items():
    print(f"{key:48s} delay {c['mean_delay_steps']} steps, 95% {c['ci95']}, {c['pairs']} pairs, "
          f"crossing at 0.2: {c['mean_crossing_at_0.2']}, final reward {c['final_reward']}")
path = labkit.write_run(LAB, "clip", rows, {
    "question": "On which minibatch does the clip act, and does eps_h = 0.28 delay the entropy threshold?",
    "workload": {"configuration": f"{K} actions, random or rare-action rewards, {STEPS} steps, batch 64, {SEEDS} seeds"},
    "aggregated_metrics": {"clip_fraction_first_20_steps": clip, "crossing": crossing},
    "confidence": {"method": "paired bootstrap over seeds", "confidence_level": 0.95, "intervals": "inside crossing"},
    "known_limitations": ["one state, tabular policy, plain SGD", "seeds that never cross are counted as censored"]})
print(f"wrote {len(rows)} rows to {path}")
