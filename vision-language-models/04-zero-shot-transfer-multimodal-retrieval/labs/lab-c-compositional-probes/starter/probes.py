"""Compositional probes and their scores (Lesson 4.4). You write the TODOs.

A probe item is one image, one true caption and one false caption that differs in one controlled way.
Objects are toy_world.Obj, with .shape and .colour. `rel` is a key of toy_world.RELATIONS.
"""
from __future__ import annotations

import numpy as np

from toy_world import COLOUR_NAMES, NUMBERS, RELATIONS, SHAPES  # noqa: F401  (you will need them)


def full_caption(a, b, rel) -> str:
    """'a red circle above a blue square'."""
    raise NotImplementedError("HINT: 'a {colour} {shape} {rel} a {colour} {shape}', object a first.")


def false_caption(kind: str, a, b, rel, rng) -> str:
    """A fluent caption that is FALSE for the scene (a rel b). a and b differ in shape and in colour.

    kind:
      "swap_order"      the two phrases change places, the relation word stays
      "swap_attribute"  the two colours change places
      "replace_object"  the shape of a becomes a shape that is not in the scene
      "replace_attribute"  the colour of a becomes a colour that is not in the scene
      "replace_relation"   the relation becomes its opposite
      "add_object"      the true caption + ' and a {colour} {shape}', with a shape that is not in the scene
    Other kinds raise ValueError. Use rng for every random choice.
    """
    raise NotImplementedError("HINT: dataclasses.replace makes a changed copy of an object. Check each result: is it false?")


def count_captions(obj, n: int, rng) -> tuple[str, str]:
    """(true, false) for a group of n equal objects, n in 2..5: 'three red circles', 'four red circles'.

    The false number is a neighbour (n - 1 or n + 1) and stays within 2..5. Plurals: toy_world.plural.
    """
    raise NotImplementedError("HINT: NUMBERS[0] is 'one'. At the ends of the range only one neighbour is left.")


def negation_captions(a, b, rng) -> tuple[str, str]:
    """(true, false): 'a red circle and no star' and 'a red circle and no square', for a circle and a square."""
    raise NotImplementedError("HINT: the false caption denies the shape that IS in the image.")


def choice_accuracy(true_scores, false_scores) -> float:
    """Share of items whose true caption scores higher. A tie counts one half."""
    raise NotImplementedError("HINT: a model that gives equal scores knows nothing and must land on 0.5.")


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a share p of n items. Stays inside [0, 1]."""
    raise NotImplementedError("HINT: the centre is pulled towards 1/2 by z^2 / (2n).")


def winoground(s) -> dict:
    """Mean {"text", "image", "group"} scores. s[n, c, i] is the score of caption c with image i, item n.

    Caption 0 belongs to image 0 and caption 1 to image 1. All comparisons are strict.
    """
    raise NotImplementedError("HINT: 'text' fixes the image and compares captions. Lesson 4.4 has a worked item.")


def swap_loss(u, t, t_false, scale: float):
    """Torch scalar: mean over items of -log softmax, for the true caption among 2n candidates.

    u, t, t_false are (n, D) tensors, not normalized. The candidates of image i are all n true captions
    and all n false captions, scored by scale * cosine. Row i of t is the true caption of image i.
    """
    raise NotImplementedError("HINT: concatenate the captions into one (2n, D) candidate list. The targets are 0..n-1.")
