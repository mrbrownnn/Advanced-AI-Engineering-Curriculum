"""Lab B experiment 2: a 10x generator learning rate, and samplers that FID cannot judge.

    python experiments/run_fid_break.py
"""
import math
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-a-vae-rate-distortion")
import torch  # noqa: E402

from bugged_evaluator import Evaluator  # noqa: E402
from gan import train_gan  # noqa: E402
from ring import CENTERS, RADIUS, STD, from_noise  # noqa: E402

torch.set_num_threads(1)
ev, rows = Evaluator(), []
spread = math.sqrt(RADIUS**2 / 2 + STD**2)      # standard deviation of the ring data along each axis


def uneven(z):
    """All 8 modes, but modes 0-3 get 70% of the samples."""
    side = 0.5 * (1 + torch.erf(z[:, 3] / math.sqrt(2))) < 0.7
    return torch.where(side[:, None], from_noise(z, range(4)), from_noise(z, range(4, 8)))


def add(name, sampler, step=None):
    r = {"sampler": name, "step": step, **ev.score(sampler)}
    rows.append(r)
    print(f"{name:36s} {str(step or ''):>5} {r['covered']}/8  off {r['off_manifold']:.3f}  FID {r['fid']:7.3f}  "
          f"precision {r['precision']:.3f}  recall {r['recall']:.3f}", flush=True)


print("constructed samplers")
add("exact", from_noise)
add("every second mode only", lambda z: from_noise(z, range(0, 8, 2)))
add("one mode only", lambda z: CENTERS[0] + STD * z[:, :2])
add("one wide Gaussian", lambda z: spread * z[:, :2])
add("all modes, uneven 70/30", uneven)
print("trained GANs, generator learning rate 10x")
for seed in range(3):
    train_gan(seed, lr_g=1e-2, on_checkpoint=lambda step, g: add(f"gan lr_g=1e-2 lr_d=1e-3 seed {seed}", g, step))
last = {r["sampler"]: r for r in rows}
path = labkit.write_run(LAB, "fid-break", rows, {
    "question": "When does FID rank a sampler with missing modes above one that covers them?",
    "workload": {"configuration": "8-mode ring; 5 constructed samplers and 3 GAN seeds at 3000 steps"},
    "aggregated_metrics": last,
    "confidence": {"method": "3 training seeds, all listed; no interval", "confidence_level": None, "intervals": {}},
    "known_limitations": ["the constructed samplers were designed to expose the metric",
                          "FID formula on raw coordinates, not on Inception features"]})
print(f"wrote {len(rows)} rows to {path}")
