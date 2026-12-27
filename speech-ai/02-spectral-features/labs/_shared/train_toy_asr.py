"""Provided. How the recognizers in fixtures/ were trained. You do not need to run it.

It uses the reference features of Labs A-C: whole-file peak, Slaney filters, reflect
padding, last frame dropped. The clips cover quiet to loud levels and quiet to noisy rooms.
None of them has a click. It stops after a fixed number of steps (about 10 s on one core).

    LAB_IMPL=solution python train_toy_asr.py
"""
import pathlib
import sys

import numpy as np
import torch
from torch import nn

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import labkit  # noqa: E402
from signals import utterance  # noqa: E402
from toy_asr import FIXTURES, build  # noqa: E402

labkit.use_impl(HERE.parent / "lab-a-frame-conformance", "lab-b-filter-banks", "lab-c-log-floor-chunking")
from banks import filter_bank  # noqa: E402
from framing import power_spectrogram, window  # noqa: E402
from logfloor import log_energy, scale  # noqa: E402

CLIPS, FRAMES, STEPS = 500, 150, 900
torch.set_num_threads(1)
powers, labels = [], []
rng = np.random.default_rng(1)
for seed in range(CLIPS):
    amp = float(np.exp(rng.uniform(np.log(0.005), np.log(0.3))))
    x, spans = utterance(10_000 + seed, amp=amp, noise_amp=amp * 10 ** rng.uniform(-4.5, -0.7))
    p = power_spectrogram(x, window(400, "hann_periodic"), 160)[:, :-1]
    y = np.zeros(p.shape[1], dtype=np.int64)
    for word, a, b in spans:
        y[int(np.ceil(a / 160)):int(np.ceil(b / 160))] = word
    powers.append(p)
    labels.append(y)
for n_mels in (80, 128):
    torch.manual_seed(0)
    bank = filter_bank(n_mels, 400)
    feats = [scale(log_energy(bank @ p)).astype(np.float32) for p in powers]
    net = build(n_mels)
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    for step in range(STEPS):
        for g in opt.param_groups:
            g["lr"] = 3e-3 * (1 - step / STEPS)
        ids = rng.integers(0, CLIPS, 16)
        starts = [int(rng.integers(0, len(labels[i]) - FRAMES)) for i in ids]
        x = torch.from_numpy(np.stack([feats[i][:, s:s + FRAMES] for i, s in zip(ids, starts)]))
        y = torch.from_numpy(np.stack([labels[i][s:s + FRAMES] for i, s in zip(ids, starts)]))
        loss = nn.functional.cross_entropy(net(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"n_mels {n_mels}: final training loss {loss.item():.3f}")
    FIXTURES.mkdir(exist_ok=True)
    np.savez_compressed(FIXTURES / f"toy_asr_{n_mels}.npz", **{k: v.numpy() for k, v in net.state_dict().items()})
