"""A synthetic world of drawn shapes and captions. Not part of any exercise.

A scene is a list of objects. `render` draws it as a 48 x 64 x 3 uint8 image. The caption functions
write short texts about it. Everything is seeded. There are no photographs and no real captions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SHAPES = ("circle", "square", "triangle", "cross", "ring", "diamond", "star", "bar", "heart", "arrow")
SYNONYMS = ("disc", "box", "wedge", "plus", "hoop", "rhombus", "asterisk", "stick", "valentine", "pointer")
COLOURS = {"red": (220, 50, 40), "green": (50, 170, 70), "blue": (50, 80, 215), "yellow": (225, 205, 50),
           "purple": (150, 60, 175), "white": (240, 240, 240)}
COLOUR_NAMES = tuple(COLOURS)
RELATIONS = {"above": "below", "below": "above", "left of": "right of", "right of": "left of"}
NUMBERS = ("one", "two", "three", "four", "five")

# The seven names below follow the wording of open_clip's SIMPLE_IMAGENET_TEMPLATES.
SIMPLE_TEMPLATES = ("itap of a {}", "a bad photo of the {}", "a origami {}", "a photo of the large {}",
                    "a {} in a video game", "art of the {}", "a photo of the small {}")
DEFAULT_TEMPLATE = "a photo of a {}"
# Written by hand. They stand in for descriptors that a language model would write.
DESCRIPTORS = {
    "circle": ("which is round", "which is filled", "which has no corners"),
    "square": ("which has four corners", "which is filled", "which has flat sides"),
    "triangle": ("which has three corners", "which is filled", "which has a tip"),
    "cross": ("which has two strokes", "which has four arms", "which has flat sides"),
    "ring": ("which is round", "which is hollow", "which has no corners"),
    "diamond": ("which has four corners", "which is filled", "which has a tip"),
    "star": ("which has five arms", "which has a tip", "which is filled"),
    "bar": ("which is thin", "which has one stroke", "which has flat sides"),
    "heart": ("which has a tip", "which is filled", "which has round sides"),
    "arrow": ("which has a tip", "which has one stroke", "which has flat sides"),
}


@dataclass(frozen=True)
class Obj:
    shape: str
    colour: str
    x: float          # centre, raw pixels, column
    y: float          # centre, raw pixels, row
    r: float          # radius, raw pixels


H, W = 48, 64
_YY, _XX = np.mgrid[0:H, 0:W].astype(np.float32)


def _mask(shape, u, v):
    """Boolean mask of a shape in its own coordinates, about [-1, 1] on both axes, v pointing down."""
    a, b, d = np.abs(u), np.abs(v), np.hypot(u, v)
    if shape == "circle":
        return d < 0.95
    if shape == "square":
        return np.maximum(a, b) < 0.85
    if shape == "triangle":
        return (v < 0.8) & (a < (v + 1) * 0.55)
    if shape == "cross":
        return (np.minimum(a, b) < 0.28) & (np.maximum(a, b) < 0.95)
    if shape == "ring":
        return (d < 0.95) & (d > 0.55)
    if shape == "diamond":
        return a + b < 1.05
    if shape == "star":
        ang = np.arctan2(u, -v)
        return d < 0.6 + 0.4 * np.cos(5 * ang)
    if shape == "bar":
        return (b < 0.25) & (a < 1.0)
    if shape == "heart":
        return ((np.hypot(a - 0.45, v + 0.35) < 0.52) | ((v > -0.25) & (a < 0.95 - (v + 0.25) * 0.8)))
    if shape == "arrow":
        return ((b < 0.2) & (u < 0.2) & (u > -1)) | ((u >= 0.1) & (b < (1 - u) * 0.85))
    raise ValueError(shape)


def render(objs, rng, noise: float = 14.0) -> np.ndarray:
    """Draw a scene. Returns uint8 (48, 64, 3)."""
    grey = rng.uniform(35, 120)
    tilt = rng.uniform(-0.6, 0.6, 2)
    img = (grey + rng.uniform(-10, 10, 3) + (tilt[0] * (_XX - W / 2) + tilt[1] * (_YY - H / 2))[..., None])
    for o in objs:
        m = _mask(o.shape, (_XX - o.x) / o.r, (_YY - o.y) / o.r)
        img[m] = np.array(COLOURS[o.colour]) * rng.uniform(0.8, 1.05)
    img = img + rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


# --- random scenes -------------------------------------------------------------------------------

def draw_colour(shape, rng, bias=0.35):
    """Each shape has a favourite colour, as objects do in real captions. This gives text a prior."""
    if rng.random() < bias:
        return COLOUR_NAMES[SHAPES.index(shape) % len(COLOUR_NAMES)]
    return COLOUR_NAMES[rng.integers(len(COLOUR_NAMES))]


def single(rng, shape=None):
    shape = shape or SHAPES[rng.integers(len(SHAPES))]
    r = rng.uniform(8, 17)
    return [Obj(shape, draw_colour(shape, rng), 32 + rng.uniform(-6, 6), 24 + rng.uniform(-5, 5), r)]


def place_pair(a, b, relation, rng):
    """Two (shape, colour) tuples placed so that `a relation b` is true. a is always listed first."""
    off, along = rng.uniform(10.5, 13), rng.uniform(-3, 3, 2)
    sign = -1 if relation in ("above", "left of") else 1
    vertical = relation in ("above", "below")
    out = []
    for (s, c), k, w in ((a, sign, along[0]), (b, -sign, along[1])):
        dx, dy = (w, k * off) if vertical else (k * off, w)
        out.append(Obj(s, c, 32 + dx, 24 + dy, rng.uniform(8, 10.5)))
    return out


def pair(rng):
    """Two objects with different shapes and different colours, and the relation that holds."""
    i, j = rng.choice(len(SHAPES), 2, replace=False)
    a, b = SHAPES[i], SHAPES[j]
    ca, cb = draw_colour(a, rng), draw_colour(b, rng)
    while cb == ca:
        cb = COLOUR_NAMES[rng.integers(len(COLOUR_NAMES))]
    rel = tuple(RELATIONS)[rng.integers(4)]
    return place_pair((a, ca), (b, cb), rel, rng), rel


def group(rng, n, shape=None, colour=None):
    """n equal objects on a jittered 3 x 2 grid."""
    shape = shape or SHAPES[rng.integers(len(SHAPES))]
    colour = colour or draw_colour(shape, rng)
    cells = rng.permutation(6)[:n]
    return [Obj(shape, colour, 17 + 15 * (c % 3) + rng.uniform(-1.5, 1.5), 13 + 22 * (c // 3) + rng.uniform(-3, 3),
                rng.uniform(5.5, 7)) for c in cells]


# --- captions ------------------------------------------------------------------------------------

def plural(shape):
    return shape + ("es" if shape in ("cross",) else "s")


def name(shape, rng, p_synonym=0.15):
    return SYNONYMS[SHAPES.index(shape)] if rng.random() < p_synonym else shape


_SINGLE = ("a photo of a {}", "a {}", "a picture of a {}", "the {}", "a drawing of a {}", "itap of a {}",
           "a origami {}", "a {} in a video game", "art of the {}")


def caption_single(o, rng):
    n = name(o.shape, rng)
    u = rng.random()
    if u < 0.06:
        return n
    if u < 0.16:
        size = "large" if o.r > 12.5 else "small"
        return f"a photo of the {size} {n}"
    if u < 0.20:
        return f"a bad photo of the {n}"
    if u < 0.32:
        d = DESCRIPTORS[o.shape]
        return f"a {['shape', n][rng.integers(2)]} {d[rng.integers(len(d))]}"
    t = _SINGLE[rng.integers(len(_SINGLE))]
    return t.format(f"{o.colour} {n}" if u < 0.70 else n)


def caption_pair(objs, rel, rng, p_synonym=0.15):
    a, b = objs
    na, nb = name(a.shape, rng, p_synonym), name(b.shape, rng, p_synonym)
    u = rng.random()
    if u < 0.55:                                              # names the relation
        if rng.random() < 0.5:
            a, b, na, nb, rel = b, a, nb, na, RELATIONS[rel]
        return f"a {a.colour} {na} {rel} a {b.colour} {nb}"
    if rng.random() < 0.5:
        a, b, na, nb = b, a, nb, na
    if u < 0.80:
        return f"a {a.colour} {na} and a {b.colour} {nb}"
    if u < 0.95:
        return f"a photo of a {na} and a {nb}"
    absent = [s for s in SHAPES if s not in (a.shape, b.shape)]
    return f"a {a.colour} {na} and no {absent[rng.integers(len(absent))]}"


def caption_group(objs, rng):
    o, n = objs[0], len(objs)
    word = NUMBERS[n - 1] if rng.random() < 0.6 else "some"
    return f"{word} {o.colour} {plural(o.shape)}" if rng.random() < 0.6 else f"a photo of {word} {plural(o.shape)}"


def training_scene(rng):
    """(objects, caption function). 45% single objects, 43% pairs, 12% groups."""
    u = rng.random()
    if u < 0.45:
        objs = single(rng)
        return objs, lambda r: caption_single(objs[0], r)
    if u < 0.88:
        objs, rel = pair(rng)
        return objs, lambda r: caption_pair(objs, rel, r)
    objs = group(rng, int(rng.integers(2, 6)))
    return objs, lambda r: caption_group(objs, r)


def _vocabulary():
    words = set(" ".join(SHAPES + SYNONYMS + COLOUR_NAMES + NUMBERS + tuple(RELATIONS) + _SINGLE).split())
    words |= {plural(s) for s in SHAPES} | {w for d in DESCRIPTORS.values() for x in d for w in x.split()}
    words |= set("some and no the large small bad photo shape of a".split())
    return ("<pad>", "<unk>") + tuple(sorted(words - {"{}"}))


VOCAB = _vocabulary()
WORD_ID = {w: i for i, w in enumerate(VOCAB)}
CONTEXT = 16


def tokenize(texts) -> np.ndarray:
    """Word ids, padded to 16. Longer texts raise RuntimeError, as CLIP's tokenizer does by default."""
    out = np.zeros((len(texts), CONTEXT), np.int64)
    for i, t in enumerate(texts):
        ids = [WORD_ID.get(w, 1) for w in t.lower().replace(".", "").split()]
        if len(ids) > CONTEXT:
            raise RuntimeError(f"text has {len(ids)} words, context length is {CONTEXT}: {t!r}")
        out[i, :len(ids)] = ids
    return out


# --- evaluation sets -----------------------------------------------------------------------------

def hard_singles(per_class, seed, noise=40.0):
    """Small shapes in strong noise. Returns (raw images, class indices, list of scenes)."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(len(SHAPES)), per_class)
    scenes = [[Obj(o.shape, o.colour, o.x, o.y, rng.uniform(5, 10))] for c in labels for o in single(rng, SHAPES[c])]
    return np.stack([render(s, rng, noise) for s in scenes]), labels, scenes


def retrieval_set(n, seed, noise=60.0):
    """(raw images, one full caption per image, five free captions per image) for two-shape scenes.

    The full caption names both colours, both shapes and the relation. Free captions may leave things out.
    """
    rng = np.random.default_rng(seed)
    scenes = [pair(rng) for _ in range(n)]
    raw = np.stack([render(objs, rng, noise) for objs, _ in scenes])
    full = [f"a {a.colour} {a.shape} {rel} a {b.colour} {b.shape}" for (a, b), rel in scenes]
    return raw, full, [[caption_pair(objs, rel, rng) for _ in range(5)] for objs, rel in scenes]
