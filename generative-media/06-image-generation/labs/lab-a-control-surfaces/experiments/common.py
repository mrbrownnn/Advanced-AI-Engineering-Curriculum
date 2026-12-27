"""Provided. Models, the fixed evaluation grid, and one function that scores a set of images."""
import pathlib
import sys

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from metrics import clip_score, diversity  # noqa: E402
from nets import Denoiser, JointEncoder, load  # noqa: E402
from shapes import PROMPTS, SIZE  # noqa: E402

torch.set_num_threads(1)
SEEDS, STEPS = 5, 30
# Every setting uses the same grid: 4 prompts x 5 seeds, and the same noise for the same cell.
PROMPT = torch.arange(len(PROMPTS)).repeat_interleave(SEEDS)
NOISE = torch.randn(len(PROMPT), 1, SIZE, SIZE, generator=torch.Generator().manual_seed(0))
encoder = load(JointEncoder(), "encoder").requires_grad_(False)


def scores(images, prompt=PROMPT):
    """Per-image alignment and saturation, and diversity per prompt. Images are not yet clamped."""
    x = images.clamp(-1, 1)
    align = clip_score(encoder.embed_images(x), encoder.embed_prompts(prompt))
    names = encoder.embed_prompts(torch.arange(len(PROMPTS)))
    nearest = torch.stack([clip_score(encoder.embed_images(x), names[k].expand(len(x), -1))
                           for k in range(len(PROMPTS))]).argmax(0)
    feats = encoder.features(x)
    return {"alignment": align.numpy(), "right_shape": (nearest == prompt).float().numpy(),
            "saturated": (images.abs() > 1).float().mean((1, 2, 3)).numpy(),
            "diversity": [diversity(feats[prompt == k]) for k in range(len(PROMPTS))]}


def summary(s):
    """Means, with the standard error over the 20 prompt-seed cells for alignment."""
    a = s["alignment"]
    return {"alignment": float(a.mean()), "alignment_se": float(a.std(ddof=1) / np.sqrt(len(a))),
            "right_shape": float(s["right_shape"].mean()), "saturated": float(s["saturated"].mean()),
            "diversity": float(np.mean(s["diversity"]))}
