"""Train the four Lab E models and write aligners.npz. The file is already in this folder.

Per frame rate: 600 shared steps, then 400 more steps with plain CTC or with label priors.

Stops by itself after one to two minutes.

    python fixtures/make_aligners.py
"""
import copy
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "_shared"))
from align_toy import MODELS, TOKENIZER, new_model, utterances  # noqa: E402
from ctc_model import train_ctc  # noqa: E402

train = utterances(1500, 1)
targets = [TOKENIZER.encode(u.words) for u in train]
out = {}
for k in (4, 8):
    torch.manual_seed(0)
    base = new_model(f"plain {k}x")
    train_ctc(base, train, targets, k, steps=600, batch=24, lr=5e-3)
    for name in (f"plain {k}x", f"prior {k}x"):              # the same extra training, with and without priors
        model = copy.deepcopy(base)
        losses = train_ctc(model, train, targets, k, steps=400, batch=24, lr=2e-3, seed=1, prior_weight=MODELS[name][1])
        print(name, "last losses", round(float(np.mean(losses[-20:])), 3), flush=True)
        out |= {f"{name}/{key}": v.numpy().astype(np.float16) for key, v in model.state_dict().items()}
np.savez_compressed(HERE / "aligners.npz", **out)
