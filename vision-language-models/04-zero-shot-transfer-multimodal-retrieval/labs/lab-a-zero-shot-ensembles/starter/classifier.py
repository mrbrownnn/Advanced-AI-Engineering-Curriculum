"""Zero-shot classifiers from prompt embeddings (Lessons 4.1 and 4.2). You write the TODOs.

Shapes: C classes, M prompts per class, D dimensions, n images.
`t` is a (C, M, D) array of RAW text features: do not assume that they have length 1.
`u` is an (n, D) array of image features that are already normalized.
"""
from __future__ import annotations

import numpy as np


def class_vectors(t, renormalize: bool = True) -> np.ndarray:
    """Embedding-space ensemble, (C, D): normalize each prompt, take the mean, normalize the mean.

    With renormalize=False, stop after the mean. The length of that mean is the prompt agreement.
    """
    raise NotImplementedError("HINT: three steps, as in the CLIP notebook. A long raw feature must not get more weight.")


def probabilities(scores, scale: float) -> np.ndarray:
    """Softmax over the last axis of scale * scores. Must not overflow for large scales."""
    raise NotImplementedError("HINT: subtract the row maximum before you exponentiate.")


def probability_ensemble(u, t, scale: float) -> np.ndarray:
    """Probability-space ensemble, (n, C): one softmax over classes per prompt index, then the mean."""
    raise NotImplementedError("HINT: prompt m is the same wording for all classes. Softmax first, average second.")


def descriptor_scores(u, prompts) -> np.ndarray:
    """Descriptor classification, (n, C). `prompts` is a list of C arrays (M_c, D) of raw text features.

    The score of a class is the mean cosine between the image and that class's descriptors.
    Classes may have different numbers of descriptors.
    """
    raise NotImplementedError("HINT: average the cosines, not the raw features. More descriptors must not add score.")


def topk_hits(scores, labels, k: int = 1) -> np.ndarray:
    """(n,) array of 0/1: is the true class among the k highest scores? Ties: the lower class index wins."""
    raise NotImplementedError("HINT: count the classes that are ranked above the true one.")


def paired_interval(hits_a, hits_b, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """(difference, low, high) of mean(hits_a) - mean(hits_b), 95% percentile bootstrap over IMAGES.

    Both classifiers saw the same images, so each resample must take the same images for both.
    """
    raise NotImplementedError("HINT: one row per image. What do you resample when the two columns belong together?")


def fit_thresholds(scores, present) -> np.ndarray:
    """One score threshold per class, (C,), for tags that do not exclude each other.

    `present` is an (n, C) boolean array. The rule is "present if score >= threshold". For each class
    return the observed score that gives the highest F1 on this data (ties: the highest such score).
    A class that is never present gets +inf.
    """
    raise NotImplementedError("HINT: only the observed scores of a class matter as cut-offs. Treat each class alone.")
