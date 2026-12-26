"""Release gate (Lesson 9.6, Incident 09.1). Fill the TODO."""
from __future__ import annotations


def decide(overall: dict, slices: dict, load: dict, limits: dict) -> dict:
    """Return {"decision": "release" | "hold", "violations": [names]}.

    overall: paired_bootstrap result, candidate minus current. slices: name -> the same.
    load: a load_report. limits: min_gain, max_slice_loss, max_p99_ms, min_within_slo.
    A check fails when the evidence does not support it:
      "gain"          the interval's low end is not above min_gain
      "slice:<name>"  the interval still allows a loss larger than max_slice_loss
      "p99"           p99_ms above max_p99_ms
      "within_slo"    within_slo below min_within_slo
    A missing number (None or NaN) fails its check. Violations in the order above, slices
    sorted by name. Any violation means "hold".
    """
    raise NotImplementedError("HINT: absence of evidence of a loss is not evidence of no loss")
