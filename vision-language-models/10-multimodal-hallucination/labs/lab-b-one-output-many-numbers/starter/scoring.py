"""POPE parsers and aggregation (Lessons 10.2 and 10.3). You write the TODOs.

Labels are "yes" or "no". A prediction is "yes", "no" or None (the parser did not read an answer).
All parsers have the signature parser(text, label), because one of them looks at the label.
"""
from __future__ import annotations


def official(text: str, label: str | None = None) -> str:
    """POPE `evaluate.py`: first sentence, commas removed, split on spaces, exact word test. Never None."""
    raise NotImplementedError("HINT: which three words mean no, and what happens to everything else?")


def vcd(text: str, label: str) -> str:
    """VCD `eval_pope.py`: lower case, substring test for the word that the label asks for. Never None.

    Returns "yes" or "no" so that TP, FN, TN and FP come out as in the script.
    """
    raise NotImplementedError("HINT: Lesson 10.3 gives one rule per label. A miss counts as the opposite answer.")


def lmms(text: str, label: str | None = None) -> str | None:
    """Simplified stated-answer extractor in the spirit of lmms-eval `extract_yes_no_answer`. Case-insensitive.

    Reads an answer, in this order, from
      1. a container: \\boxed{yes} or <answer>yes</answer> (spaces inside are allowed);
      2. a declaration: "answer is yes" or "answer: yes", as whole words;
      3. a line that holds only yes or no, with optional . or ! after it;
      4. an opening "yes" or "no" that is followed directly by a comma or a full stop.
    Otherwise None. "No one is there" states no answer.
    """
    raise NotImplementedError("HINT: four small patterns. Abstain when none of them matches.")


def repope(text: str, label: str | None = None) -> str | None:
    """RePOPE `compute_answer`: lower case, substrings "yes", then "no", then "not", else None."""
    raise NotImplementedError("HINT: the order of the tests is part of the metric.")


def counts(preds, labels) -> dict[str, int]:
    """Keys tp, fp, tn, fn (parsed answers only), unread_pos, unread_neg (None, by label)."""
    raise NotImplementedError("HINT: 'yes' is the positive class. Do not hide the unread answers in fn or tn.")


def metrics(c: dict[str, int], harness: str = "b328f2b") -> dict[str, float]:
    """acc, p, r, f1 and yes from counts(). An undefined ratio is 0.0. Unread answers are wrong.

    harness = "b328f2b"   unread positives are misses; yes = share of ALL questions predicted "yes"
              "f95f681"   before PR #1748: unread positives are left out of recall (and so of f1)
              "pre-1592"  as f95f681, and yes is computed from the LABELS instead of the predictions
              "drop"      RePOPE: unread answers leave every count
    In this lab f1 always uses the recall of the same harness.
    """
    raise NotImplementedError("HINT: write R_old and R_new of Lesson 10.3 first. An unread negative is no false positive.")


def design_se(acc: float, n: int, per_image: int = 1, rho: float = 0.0) -> float:
    """Standard error of accuracy for n questions, inflated for per_image questions with correlation rho."""
    raise NotImplementedError("HINT: Lesson 10.2: 0.0061 becomes 0.0075.")


def clustered_se(correct, image_ids) -> float:
    """Standard error of the mean of `correct` when questions of one image are not independent.

    With residuals e = correct - mean and image sums E_g over G images: sqrt(G / (G - 1) * sum(E_g^2)) / n.
    """
    raise NotImplementedError("HINT: sum the residuals inside each image before you square them.")


def spread(values) -> float:
    """Largest minus smallest value."""
    raise NotImplementedError("HINT: one line.")
