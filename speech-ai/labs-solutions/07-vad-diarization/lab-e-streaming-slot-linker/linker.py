"""Reference: a relabel-only linker for a slot-based streaming diarizer (Lesson 7.5)."""
from __future__ import annotations

import numpy as np


def link(runs, threshold, min_new=0, cannot_link=True):
    sums, last_end, labels = [], [], []
    for r in runs:
        # Runs arrive by start, so a label is still speaking exactly when its latest end lies after r.start.
        cos = [-2.0 if cannot_link and end > r.start else float(s @ r.vector / max(np.linalg.norm(s), 1e-12))
               for s, end in zip(sums, last_end)]
        best = int(np.argmax(cos)) if cos else -1
        allowed = best >= 0 and cos[best] > -2.0
        if not (allowed and (cos[best] >= threshold or r.end - r.start < min_new)):
            best = len(sums)
            sums.append(np.zeros(len(r.vector)))
            last_end.append(0)
        sums[best] = sums[best] + (r.end - r.start) * np.asarray(r.vector)
        last_end[best] = max(last_end[best], r.end)
        labels.append(best)
    return labels


def relabel(runs, labels, total):
    out = np.zeros((total, max(labels, default=-1) + 1), bool)
    for r, k in zip(runs, labels):
        out[r.start:r.end, k] = True
    return out


def activity_unchanged(before, after):
    return bool((np.asarray(before).sum(1) == np.asarray(after).sum(1)).all())
