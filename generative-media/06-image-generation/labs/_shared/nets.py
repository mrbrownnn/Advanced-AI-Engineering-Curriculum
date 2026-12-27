"""Provided. The toy networks: a small U-Net noise predictor and a joint image/prompt encoder."""
from __future__ import annotations

import math
import pathlib

import torch
from torch import nn
import torch.nn.functional as F

from shapes import NULL

FIXTURES = pathlib.Path(__file__).resolve().parent / "fixtures"
WIDTH = 16
T = 1000
# The "scaled linear" schedule used by Stable Diffusion. ABAR[-1] is small but not zero.
ABAR = torch.cumprod(1 - torch.linspace(0.00085**0.5, 0.012**0.5, T, dtype=torch.float64) ** 2, 0).float()


class Block(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(c_in, c_out, 3, stride, 1), nn.Conv2d(c_out, c_out, 3, 1, 1)
        self.n1, self.n2 = nn.GroupNorm(4, c_out), nn.GroupNorm(4, c_out)
        self.film = nn.Linear(64, 2 * c_out)

    def forward(self, x, emb):
        scale, shift = self.film(emb)[:, :, None, None].chunk(2, 1)
        h = F.silu(self.n1(self.c1(x)) * (1 + scale) + shift)
        return F.silu(self.n2(self.c2(h))) + (h if h.shape == x.shape else 0)


class Encoder(nn.Module):
    """Down path. forward returns three feature maps, listed in CHANNELS."""
    CHANNELS = (WIDTH, 2 * WIDTH, 2 * WIDTH)

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(1, WIDTH, 3, 1, 1)
        self.b1, self.b2 = Block(WIDTH, WIDTH), Block(WIDTH, 2 * WIDTH, 2)
        self.b3 = Block(2 * WIDTH, 2 * WIDTH, 2)

    def forward(self, x, emb, stem_add=0):
        """stem_add is added to the stem output (used by a control branch)."""
        h1 = self.b1(self.stem(x) + stem_add, emb)
        h2 = self.b2(h1, emb)
        return [h1, h2, self.b3(h2, emb)]


class Denoiser(nn.Module):
    """Predicts the noise in x at timestep t for a prompt index (NULL = empty prompt)."""

    def __init__(self):
        super().__init__()
        self.prompt_emb = nn.Embedding(NULL + 1, 64)
        self.time = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 64))
        self.encoder = Encoder()
        self.mid = Block(2 * WIDTH, 2 * WIDTH)
        self.u2, self.u1 = Block(4 * WIDTH, 2 * WIDTH), Block(3 * WIDTH, WIDTH)
        self.out = nn.Conv2d(WIDTH, 1, 3, 1, 1)
        self.to(memory_format=torch.channels_last)      # faster on CPU, same results

    def embed(self, t, prompt):
        f = torch.exp(-math.log(1000.0) * torch.arange(16) / 16)
        a = t.float()[:, None] * f[None]
        return F.silu(self.time(torch.cat([a.sin(), a.cos()], 1)) + self.prompt_emb(prompt))

    def forward(self, x, t, prompt, residuals=None):
        """residuals: optional list of three tensors added to the encoder's feature maps."""
        emb = self.embed(t, prompt)
        h = self.encoder(x, emb)
        if residuals is not None:
            h = [a + b for a, b in zip(h, residuals, strict=True)]
        y = self.mid(h[2], emb)
        y = self.u2(torch.cat([F.interpolate(y, scale_factor=2), h[1]], 1), emb)
        y = self.u1(torch.cat([F.interpolate(y, scale_factor=2), h[0]], 1), emb)
        return self.out(y)


class JointEncoder(nn.Module):
    """Toy stand-in for CLIP and Inception: image embedding, prompt embedding, 16-d features."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 16, 3, 2, 1), nn.SiLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.SiLU(),
                                 nn.Flatten(), nn.Linear(512, 16), nn.SiLU())
        self.image_head = nn.Linear(16, 16)
        self.prompt_head = nn.Embedding(NULL, 16)

    def features(self, images):
        return self.net(images)

    def embed_images(self, images):
        return self.image_head(self.net(images))

    def embed_prompts(self, prompt):
        return self.prompt_head(prompt)


def load(module: nn.Module, name: str) -> nn.Module:
    """Load fixtures/<name>.pt (stored in half precision) and switch to eval mode."""
    state = torch.load(FIXTURES / f"{name}.pt", weights_only=True)
    module.load_state_dict({k: v.float() for k, v in state.items()})
    return module.eval()


def save(module: nn.Module, name: str) -> None:
    torch.save({k: v.half() for k, v in module.state_dict().items()}, FIXTURES / f"{name}.pt")


def load_control(controlled: nn.Module) -> nn.Module:
    """Load the trained control branch into Lab A's ControlledDenoiser. The base is left as it is."""
    state = torch.load(FIXTURES / "control.pt", weights_only=True)
    missing, unexpected = controlled.load_state_dict({k: v.float() for k, v in state.items()}, strict=False)
    wrong = [k for k in missing if not k.startswith("base.")] + list(unexpected)
    if wrong:
        raise RuntimeError(f"control branch names do not follow the contract in control.py: {wrong}")
    return controlled.eval()


class CallLog:
    """Forward hook: `with CallLog(model) as log:` then log.batches lists the batch size of every call."""

    def __init__(self, model: nn.Module):
        self.model, self.batches = model, []

    def __enter__(self):
        self.handle = self.model.register_forward_pre_hook(lambda m, args: self.batches.append(len(args[0])))
        return self

    def __exit__(self, *exc):
        self.handle.remove()
