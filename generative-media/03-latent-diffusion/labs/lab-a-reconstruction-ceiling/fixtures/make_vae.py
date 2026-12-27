"""Regenerate family_a.npz and family_b.npz. Took 66 s on one CPU thread; stops itself at 120 s.

    python fixtures/make_vae.py

The two families differ in the seed and in the unit of the raw latent. Loss: mean squared
error plus a very small KL term, no perceptual or adversarial loss. You do not need to run this.
"""
import math
import pathlib
import sys
import time

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "starter"))
from toy_vae import C, KINDS, ToyVAE, images  # noqa: E402

STEPS, BATCH, KL, LR = 1000, 16, 1e-8, 2e-3
LIMIT_S = 120
start = time.perf_counter()
data = torch.cat([images(k, 256, seed=1000)[0] for k in KINDS])   # evaluation uses other seeds
for name, seed, scale_factor in (("family_a", 0, 0.18215), ("family_b", 1, 0.13025)):
    torch.manual_seed(seed)
    vae = ToyVAE()
    head = vae.encoder[-1]
    with torch.no_grad():                    # start with little latent noise, which speeds up training
        head.weight[C:] *= 0.1
        head.bias[C:] = -6
    opt = torch.optim.Adam(vae.parameters(), lr=LR)
    for step in range(STEPS):
        for group in opt.param_groups:
            group["lr"] = LR * min(1, 10 * (step + 1) / STEPS) * (0.5 + 0.5 * math.cos(math.pi * step / STEPS))
        x = data[torch.randint(len(data), (BATCH,))]
        mean, logvar = vae.encoder(x).split(C, 1)
        logvar = logvar.clamp(-20, 5)
        recon = vae.decode(mean + torch.randn_like(mean) * (0.5 * logvar).exp())
        kl = 0.5 * (mean ** 2 + logvar.exp() - 1 - logvar).sum((1, 2, 3)).mean()
        loss = ((recon - x) ** 2).mean() + KL * kl
        opt.zero_grad(), loss.backward(), opt.step()
        if time.perf_counter() - start > LIMIT_S:
            sys.exit(f"stopped after {LIMIT_S} s at {name} step {step}; fixtures not complete")
    with torch.no_grad():                    # change the unit of the latent; encode-decode stays the same
        k = 1 / (scale_factor * float(vae.encode(data).std()))
        head.weight[:C] *= k
        head.bias[:C] *= k
        vae.decoder[0].weight /= k
        mse = float(((vae.decode(vae.encode(data)) - data) ** 2).mean())
    np.savez_compressed(HERE / f"{name}.npz", **{k: v.numpy().astype(np.float16) for k, v in vae.state_dict().items()})
    print(f"{name}: training-set mse {mse:.5f}, raw std rescaled by {k:.2f}, {time.perf_counter() - start:.0f} s", flush=True)
