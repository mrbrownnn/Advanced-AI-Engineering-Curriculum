"""Train the three toy recognizers of this lab and save them here. You do not need to run it.

    python fixtures/make_checkpoints.py      # overwrites the three .npz files

Training uses clips of equal length, so no checkpoint has ever seen padding or a mask.
"""
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "starter"), str(HERE.parents[1] / "_shared")]
from toy_asr import CHECKPOINTS, ToyASR, frame_labels, make_clip  # noqa: E402

STEPS, BATCH = 400, 12


def main():
    torch.set_num_threads(1)
    for name, (norm, do_normalize) in CHECKPOINTS.items():
        rng, model = np.random.default_rng(0), ToyASR(norm)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
        for step in range(STEPS):
            waves, labels = map(torch.stack, zip(*[make_clip(rng) for _ in range(BATCH)]))
            if do_normalize:
                waves = (waves - waves.mean(1, keepdim=True)) / (waves.var(1, unbiased=False, keepdim=True) + 1e-7).sqrt()
            _, logits = model(waves)
            loss = F.cross_entropy(logits.flatten(0, 1), frame_labels(labels, logits.shape[1]).flatten())
            for group in optimizer.param_groups:
                group["lr"] = 5e-3 * (1 - step / STEPS)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        np.savez_compressed(HERE / f"{name}.npz", **{k: v.numpy() for k, v in model.state_dict().items()})
        print(f"{name}: last frame loss {float(loss.detach()):.3f}", flush=True)


if __name__ == "__main__":
    main()
