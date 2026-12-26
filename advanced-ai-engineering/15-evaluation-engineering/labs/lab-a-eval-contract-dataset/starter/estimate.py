"""Weighted estimates that count each item once, and critical-slice gates."""
from __future__ import annotations

import numpy as np


def cell_key(tags) -> str:
    """The unique cell of a tag set: "none", or the sorted tags joined by "+"."""
    raise NotImplementedError("HINT: one unique name per combination of tags.")


def effects(items) -> np.ndarray:
    """success(B) - success(A) per item. A missing outcome (None) counts as failure."""
    raise NotImplementedError("HINT: what did the user get when nothing came back?")


def cell_weighted(values, cells, target: dict) -> float:
    """Partition formula over cells (Lesson 15.2). Every cell with a positive target
    share must have items, and every item's cell must be in `target`; otherwise raise
    ValueError."""
    raise NotImplementedError("HINT: Lesson 15.2, partition rule over cells.")


def item_weights(cells, target: dict) -> np.ndarray:
    """omega_i = target share of the item's cell / sample share of that cell.
    Raises ValueError in the same cases as cell_weighted."""
    raise NotImplementedError("HINT: target share over sample share of the item's cell.")


def item_weighted(values, cells, target: dict) -> float:
    """Sum(omega_i * m_i) / sum(omega_i). Each item counts once."""
    raise NotImplementedError("HINT: a weighted mean where each item appears once.")


def overlapping_slice_sum(values, tag_lists) -> dict:
    """The WRONG estimator, kept for comparison. Treat every tag, plus "none" for
    untagged items, as a slice; weight each slice by its share of the items.

    Returns {"raw": sum w_s m_s, "normalized": raw / sum w_s, "weight_sum": sum w_s,
             "item_counts": total items counted across slices}.
    """
    raise NotImplementedError("HINT: reproduce the wrong calculation of Lesson 15.2 Example A.")


def weighted_interval(values, cells, users, target: dict, seed: int,
                      n_boot: int = 2000, alpha: float = 0.05):
    """(estimate, low, high) for the cell-weighted mean.

    The estimate is cell_weighted. The interval is a percentile bootstrap that
    resamples USERS with replacement, separately inside each cell (each user belongs to
    one cell), keeping all rows of a drawn user, once per time it is drawn.
    """
    raise NotImplementedError("HINT: what is the independent unit? Draw those.")


def slice_gate(values, users, mask, floor: float, alpha: float = 0.05) -> dict:
    """Critical-slice gate: uses only rows where mask is true, and no prevalence weight.

    Block = user. Take each user's mean over its slice rows, then a two-sided t
    interval over those block means. State is "pass" if low >= floor, "refuted" if
    high < floor, else "undetermined". With fewer than 2 users the state is
    "undetermined" and low/high are -inf/inf.
    Returns {"mean", "low", "high", "blocks", "state"}; mean is the mean of block means.
    """
    raise NotImplementedError("HINT: Lesson 15.4 item 3 and item 4: only the slice's own blocks.")
