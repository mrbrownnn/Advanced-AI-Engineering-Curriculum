"""Provided. Loads the toy features. Images come from the toy models in ../_shared (see train_fixtures.py)."""
import pathlib
import sys

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from nets import FIXTURES, JointEncoder, load  # noqa: E402
from shapes import PROMPTS, make_images  # noqa: E402

torch.set_num_threads(1)
encoder = load(JointEncoder(), "encoder").requires_grad_(False)
# {model name: float array [N, 16]}. Row i was generated for prompt i % 4.
GENERATED = {k: v.double().numpy() for k, v in torch.load(FIXTURES / "features.pt", weights_only=True).items()}


def real_images(count, seed, prompt=None):
    p = torch.arange(count) % len(PROMPTS) if prompt is None else torch.full((count,), prompt)
    return make_images(p, seed)


def features(images):
    return torch.cat([encoder.features(x) for x in images.split(2000)]).double().numpy()


def right_shape(feats):
    """Share of rows whose nearest prompt embedding is the prompt of that row (i % 4)."""
    image = encoder.image_head(torch.tensor(feats).float())
    names = torch.nn.functional.normalize(encoder.prompt_head.weight, dim=1)
    return float(((image @ names.T).argmax(1).numpy() == np.arange(len(feats)) % len(PROMPTS)).mean())
