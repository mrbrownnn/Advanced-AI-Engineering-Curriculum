"""Reference: compositional probes and their scores (Lesson 4.4)."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from toy_world import COLOUR_NAMES, NUMBERS, RELATIONS, SHAPES, plural


def full_caption(a, b, rel) -> str:
    return f"a {a.colour} {a.shape} {rel} a {b.colour} {b.shape}"


def _other(names, used, rng):
    return str(rng.choice([n for n in names if n not in used]))


def false_caption(kind: str, a, b, rel, rng) -> str:
    if kind == "swap_order":
        return full_caption(b, a, rel)
    if kind == "swap_attribute":
        return full_caption(replace(a, colour=b.colour), replace(b, colour=a.colour), rel)
    if kind == "replace_object":
        return full_caption(replace(a, shape=_other(SHAPES, (a.shape, b.shape), rng)), b, rel)
    if kind == "replace_attribute":
        return full_caption(replace(a, colour=_other(COLOUR_NAMES, (a.colour, b.colour), rng)), b, rel)
    if kind == "replace_relation":
        return full_caption(a, b, RELATIONS[rel])
    if kind == "add_object":
        return (f"{full_caption(a, b, rel)} and a {_other(COLOUR_NAMES, (), rng)} "
                f"{_other(SHAPES, (a.shape, b.shape), rng)}")
    raise ValueError(kind)


def count_captions(obj, n: int, rng) -> tuple[str, str]:
    m = int(rng.choice([k for k in (n - 1, n + 1) if 2 <= k <= 5]))
    return tuple(f"{NUMBERS[k - 1]} {obj.colour} {plural(obj.shape)}" for k in (n, m))


def negation_captions(a, b, rng) -> tuple[str, str]:
    start = f"a {a.colour} {a.shape} and no "
    return start + _other(SHAPES, (a.shape, b.shape), rng), start + b.shape


def choice_accuracy(true_scores, false_scores) -> float:
    t, f = np.asarray(true_scores), np.asarray(false_scores)
    return float(((t > f) + 0.5 * (t == f)).mean())


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    centre = p + z * z / (2 * n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((centre - half) / (1 + z * z / n)), float((centre + half) / (1 + z * z / n))


def winoground(s) -> dict:
    s = np.asarray(s)
    text = (s[:, 0, 0] > s[:, 1, 0]) & (s[:, 1, 1] > s[:, 0, 1])
    image = (s[:, 0, 0] > s[:, 0, 1]) & (s[:, 1, 1] > s[:, 1, 0])
    return {"text": float(text.mean()), "image": float(image.mean()), "group": float((text & image).mean())}


def swap_loss(u, t, t_false, scale: float):
    import torch
    import torch.nn.functional as F
    c = F.normalize(torch.cat([t, t_false]), dim=-1)
    return F.cross_entropy(scale * F.normalize(u, dim=-1) @ c.T, torch.arange(len(u)))
