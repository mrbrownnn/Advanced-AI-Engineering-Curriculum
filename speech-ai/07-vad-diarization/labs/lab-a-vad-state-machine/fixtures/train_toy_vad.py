"""Provided. How toy_vad.npz was made: 400 steps on synthetic recordings (well under a minute).

    python fixtures/train_toy_vad.py [output.npz]

You do not need to run it. The weights are in the package.
"""
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "_shared"))
from vadkit import NATIVE, NOISES, WEIGHTS, ToyVAD, features, frame_labels, recording  # noqa: E402

torch.manual_seed(0)
rng = np.random.default_rng(1)
feats, labels = [], []
for i in range(240):                                    # seeds 10000+ are never used for evaluation
    x, mask = recording(10000 + i, NOISES[i % 3], rng.uniform(-5, 20), 8.0, rng.uniform(0.3, 0.7))
    n = len(x) // NATIVE
    feats.append(features(x[: n * NATIVE].reshape(n, NATIVE)))
    labels.append(torch.tensor(frame_labels(mask, NATIVE), dtype=torch.float32))
feats, labels = torch.stack(feats), torch.stack(labels)
model = ToyVAD()
opt = torch.optim.Adam(model.parameters(), 5e-3)
start = time.monotonic()
for step in range(400):
    pick = torch.randint(len(feats), (24,))
    loss = torch.nn.functional.binary_cross_entropy_with_logits(model(feats[pick]), labels[pick])
    opt.zero_grad()
    loss.backward()
    opt.step()
    if time.monotonic() - start > 100:
        break
print(f"step {step}, loss {loss.item():.3f}")
out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else WEIGHTS
np.savez(out, **{k: v.numpy() for k, v in model.state_dict().items()})
