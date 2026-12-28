"""Label files, constant baselines and language-prior measures (Lessons 10.4 and 10.5). You write the TODOs.

A question row is a dict with question_id, image_id, object and label ("yes" or "no").
"""
from __future__ import annotations


def fingerprint(rows) -> dict:
    """{"rows", "yes", "no", "sha256"}: the identity of a split file.

    The hash covers (image_id, object, label) of every row. It must not depend on the order of the
    rows, on question_id, or on extra fields. Duplicated rows count.
    """
    raise NotImplementedError("HINT: hashlib.sha256 over a canonical text. What makes two files 'the same questions'?")


def constant_baselines(labels) -> dict:
    """{"yes_share", "always_yes", "always_no", "best"}: accuracy of the constant answers."""
    raise NotImplementedError("HINT: on a file that is not 50/50, 0.5 is the wrong reference.")


def relabel(rows, corrected: dict) -> list[dict]:
    """New rows with corrected labels; rows whose corrected label is "ambiguous" are left out.

    corrected: {(image_id, object): "yes" | "no" | "ambiguous"}. A row without an entry keeps its label.
    The input is not changed, and question_id stays, so predictions can be joined.
    """
    raise NotImplementedError("HINT: copy each row before you change it.")


def recall_ceiling(rows, corrected: dict) -> float:
    """Recall that a perfect perceiver reaches against the ORIGINAL labels, ambiguous questions left out."""
    raise NotImplementedError("HINT: Lesson 10.4: 1 - e_plus. Which rows are in the denominator?")


def image_gain(acc_image: float, acc_control: float) -> tuple[float, float]:
    """(G_img, rho_retain) of Lesson 10.5."""
    raise NotImplementedError("HINT: a difference and a ratio.")


def retained_above(acc_image: float, acc_control: float, constant: float) -> float | None:
    """Share of the accuracy ABOVE the constant baseline that survives without the image.

    0 means the control is no better than the constant answer; it can be negative. None when acc_image <= constant.
    """
    raise NotImplementedError("HINT: rho_retain starts at 0 accuracy. This one starts at the constant answer.")


def override_rate(preds, truths, blind) -> float | None:
    """O: among wrong answers, the share equal to the blind answer. None when nothing is wrong."""
    raise NotImplementedError("HINT: the denominator is the wrong answers, not all items.")


def prior_agreement(preds, labels, blind) -> dict:
    """How often errors agree with the blind answer, and how often they would do so anyway.

    "FP": share of false positives whose blind answer is "yes"; "FP_base": the same share over ALL no-label rows.
    "FN": share of false negatives whose blind answer is "no";  "FN_base": the same share over ALL yes-label rows.
    A share over nothing is None.
    """
    raise NotImplementedError("HINT: a blind model that nearly always says 'no' agrees with every FN for free.")


def ranks(scores: dict[str, float]) -> dict[str, int]:
    """Rank 1 is the highest score. Equal scores share the better rank (1, 1, 3)."""
    raise NotImplementedError("HINT: one plus the number of strictly better scores.")
