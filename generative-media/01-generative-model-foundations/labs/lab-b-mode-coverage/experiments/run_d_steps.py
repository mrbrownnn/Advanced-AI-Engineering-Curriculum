"""Lab B experiment 3: five discriminator steps per generator step.

    python experiments/run_d_steps.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-a-vae-rate-distortion")
import torch  # noqa: E402

from bugged_evaluator import Evaluator  # noqa: E402
from gan import train_gan  # noqa: E402

torch.set_num_threads(1)
ev, rows, final = Evaluator(), [], {}
for seed in range(3):
    def record(step, sampler):
        r = {"d_steps": 5, "seed": seed, "step": step, **ev.score(sampler)}
        rows.append(r)
        print(f"d_steps=5 seed {seed} step {step:5}  {r['covered']}/8  off {r['off_manifold']:.3f}  FID {r['fid']:7.3f}  "
              f"precision {r['precision']:.3f}  recall {r['recall']:.3f}", flush=True)
    train_gan(seed, d_steps=5, steps=2000, on_checkpoint=record)
    final[f"seed {seed}"] = rows[-1]
path = labkit.write_run(LAB, "d-steps", rows, {
    "question": "Does a stronger discriminator improve coverage at the same number of generator steps?",
    "workload": {"configuration": "8-mode ring, 2000 generator steps, 10000 discriminator steps, learning rate 1e-3"},
    "aggregated_metrics": final,
    "confidence": {"method": "3 training seeds, all listed; no interval", "confidence_level": None, "intervals": {}},
    "known_limitations": ["compare with step 2000 of the GAN arm in run_families.py",
                          "equal generator steps, so five times the discriminator work"]})
print(f"wrote {len(rows)} rows to {path}")
