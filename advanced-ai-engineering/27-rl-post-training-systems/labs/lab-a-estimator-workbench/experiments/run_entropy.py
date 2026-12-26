"""Lab A experiment 2: does -eta Cov(log pi, pi A) predict the entropy change?

Exact steps use the expected gradient. Sampled steps use the trainer, one minibatch per batch.
Run it after the trainer is repaired.

    python experiments/run_entropy.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from bandit import entropy, exact_step, predicted_dH  # noqa: E402
from bugged_trainer import TrainConfig, Trainer  # noqa: E402
from tiny_policy import softmax  # noqa: E402

K, STEPS, SEEDS = 50, 150, 5
THRESHOLD = 0.9     # declared before the run: the hypothesis fails below this correlation


def rewards(kind, logits, rng):
    order = np.argsort(-logits)
    r = np.zeros(K)
    if kind == "likely actions pay":
        r[order[:10]] = 1
    elif kind == "rare actions pay":
        r[order[-10:]] = 1
    else:
        r = rng.random(K)
    return r


def population_advantage(logits, r):
    pi = softmax(logits)
    mean = pi @ r
    return (r - mean) / max((pi @ (r - mean) ** 2) ** 0.5, 1e-6)


rows, summary = [], {}
for kind in ("likely actions pay", "rare actions pay", "random rewards"):
    for eta in (0.05, 0.5, 5.0):
        for mode in ("exact", "sampled"):
            corr, first, last = [], [], []
            for seed in range(SEEDS):
                rng = np.random.default_rng([7, seed])
                logits = rng.normal(0, 1.5, K)
                r = rewards(kind, logits, rng)
                trainer = Trainer(logits, r, TrainConfig(minibatches=1, lr=eta), seed)
                pairs = []
                for step in range(STEPS):
                    z = trainer.logits
                    adv = population_advantage(z, r)
                    pred = predicted_dH(z, adv, eta)
                    if mode == "exact":
                        trainer.logits = exact_step(z, adv, eta)
                    else:
                        trainer.train_step()
                    pairs.append((pred, entropy(trainer.logits) - entropy(z)))
                    if step % 5 == 0:
                        rows.append({"reward": kind, "eta": eta, "mode": mode, "seed": seed, "step": step,
                                     "entropy": entropy(z), "predicted_dH": pred, "measured_dH": pairs[-1][1]})
                corr.append(float(np.corrcoef(np.array(pairs).T)[0, 1]))
                first.append(pairs[0][1])
                last.append(entropy(trainer.logits) - entropy(logits))
            key = f"{kind} / eta {eta} / {mode}"
            summary[key] = {"correlation_median": float(np.median(corr)), "correlation_min": min(corr),
                            "first_step_dH": float(np.mean(first)), "total_dH": float(np.mean(last)),
                            "holds": min(corr) >= THRESHOLD}
            print(f"{key:44s} corr median {np.median(corr):6.3f} min {min(corr):6.3f}  "
                  f"first dH {np.mean(first):+.4f}  total dH {np.mean(last):+.3f}")
path = labkit.write_run(LAB, "entropy", rows, {
    "question": "Does the first-order covariance predict the entropy change per step?",
    "workload": {"configuration": f"{K} actions, {STEPS} steps, {SEEDS} seeds, batch 64 when sampled"},
    "aggregated_metrics": summary,
    "confidence": {"method": "minimum over seeds", "confidence_level": None, "intervals": {}},
    "known_limitations": ["one state and a tabular policy", "raw data keeps every fifth step"]})
print(f"wrote {len(rows)} rows to {path}")
