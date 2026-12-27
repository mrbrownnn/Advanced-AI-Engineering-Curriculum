"""Reference: metrics for a VAD comparison (Lesson 7.2)."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def roc_auc(labels, scores):
    labels = np.asarray(labels, bool)
    pos, neg = int(labels.sum()), int((~labels).sum())
    if not pos or not neg:
        raise ValueError("AUC needs both classes")
    return float((rankdata(scores)[labels].sum() - pos * (pos + 1) / 2) / (pos * neg))


def f1(labels, decisions):
    labels, decisions = np.asarray(labels, bool), np.asarray(decisions, bool)
    tp = int((labels & decisions).sum())
    return 2 * tp / int(labels.sum() + decisions.sum()) if tp else 0.0


def all_speech_f1(prior):
    return 2 * prior / (1 + prior)


def detection_error_rate(mask, segs):
    mask = np.asarray(mask, bool)
    if not mask.any():
        raise ValueError("no reference speech")
    said = np.zeros(len(mask), bool)
    for a, b in segs:
        said[a:b] = True
    return float((said != mask).sum() / mask.sum())
