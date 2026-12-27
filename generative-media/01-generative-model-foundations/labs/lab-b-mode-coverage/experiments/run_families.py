"""Lab B experiment 1: GAN against VAE on the ring, three seeds, one fixed evaluation.

    python experiments/run_families.py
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
from ring import from_noise  # noqa: E402
from ring_vae import train_vae  # noqa: E402

torch.set_num_threads(1)
ev, rows, final = Evaluator(), [], {}
floor = ev.score(from_noise)
print("model seed  step  covered  off-manifold     FID  precision  recall")
print(f"exact sampler       {floor['covered']}/8        {floor['off_manifold']:.3f}  {floor['fid']:6.3f}      "
      f"{floor['precision']:.3f}   {floor['recall']:.3f}")
for name, train in (("vae", train_vae), ("gan", train_gan)):
    for seed in range(3):
        def record(step, sampler):
            r = {"model": name, "seed": seed, "step": step, **ev.score(sampler)}
            rows.append(r)
            print(f"{name:5s} {seed:4} {step:5}      {r['covered']}/8        {r['off_manifold']:.3f}  {r['fid']:6.3f}"
                  f"      {r['precision']:.3f}   {r['recall']:.3f}", flush=True)
        train(seed, on_checkpoint=record)
        final[f"{name} seed {seed}"] = rows[-1]
path = labkit.write_run(LAB, "families", rows, {
    "question": "Which family misses modes, and which puts mass where there is no data?",
    "workload": {"configuration": "8-mode ring, 3000 steps, learning rate 1e-3, 2000 evaluation samples"},
    "aggregated_metrics": {"exact_sampler": floor, "final": final},
    "confidence": {"method": "3 training seeds per model, all listed; no interval",
                   "confidence_level": None, "intervals": {}},
    "known_limitations": ["2-D toy data", "FID formula on raw coordinates, not on Inception features",
                          "one architecture and one training length per family"]})
print(f"wrote {len(rows)} rows to {path}")
