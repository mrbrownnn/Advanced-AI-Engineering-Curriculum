"""Claim-level labels and metrics (Lesson 7.1).

A claim says "entity.attribute = value". A label is a fact about the claim, the
evidence store and the as-of date together. None of the three is enough alone.

Evidence record keys: id, entity, attribute, value, valid_from, valid_to (ISO date
or None when still valid), authority (int, higher wins).
Claim keys: id, entity, attribute, value, cites (list of evidence ids).
Response keys: id, as_of, claims, required (list of [entity, attribute]),
answerable (bool), refused (bool), citations_required (bool).
ISO dates (YYYY-MM-DD) compare correctly as strings.
"""
from __future__ import annotations

LABELS = ("supported", "stale", "contradicted", "unsupported", "ambiguous")

# One owner and one fix per cause. Challenge this table in your report.
INTERVENTION = {
    "stale": "refresh the evidence index",
    "contradicted": "enforce grounding on supplied evidence",
    "unsupported": "retrieve or abstain",
    "omission": "add a completeness check",
    "wrong_citation": "verify citations before delivery",
    "missing_citation": "verify citations before delivery",
    "invalid_refusal": "relax the refusal policy",
}
# Declared harm weights (a product decision, not a statistic).
SEVERITY = {"contradicted": 3, "stale": 2, "unsupported": 2, "wrong_citation": 2,
            "omission": 1, "missing_citation": 1, "invalid_refusal": 1}


def same_value(a: str, b: str, aliases: dict[str, str]) -> bool:
    """True when two value strings mean the same thing.

    Ignore case and surrounding spaces, then map each side through `aliases`
    (lower-case surface form -> canonical lower-case form).
    """
    a, b = a.strip().lower(), b.strip().lower()
    return aliases.get(a, a) == aliases.get(b, b)


def label_claim(claim: dict, evidence: list[dict], as_of: str, aliases: dict[str, str]) -> str:
    """Return one of LABELS for a claim, judged on the as-of date.

    - A record is *current* when valid_from <= as_of < valid_to (valid_to None = open).
    - Only the highest-authority current records count.
    - If those records disagree with each other: "ambiguous", whatever the claim says.
    - Claim equals the current value: "supported".
    - Otherwise, claim equals a value that expired on or before as_of: "stale".
    - Otherwise, a current value exists: "contradicted".
    - Otherwise the evidence cannot decide: "unsupported".
    Citations are a separate axis; do not look at them here.
    """
    raise NotImplementedError("HINT: Which records were true on the as-of date, and which of those has authority? Answer that before you look at the claim value.")


def citation_status(claim: dict, evidence: list[dict], aliases: dict[str, str]) -> str:
    """Return "missing" (no cites), "ok", or "wrong".

    "ok" when at least one cited record is about the same entity and attribute
    and states the claimed value. A citation can be "ok" on a stale claim: the
    source does say it, it is just out of date.
    """
    raise NotImplementedError("HINT: A citation is judged against the record it points to, not against the truth.")


def score_response(resp: dict, labels: dict[str, str], citations: dict[str, str]) -> dict:
    """Score one response. `labels` and `citations` map claim id -> label / status.

    Return a dict with:
    - "precision": supported / decided claims, where "ambiguous" claims are not
      decided. None when there is no decided claim (undefined, not 0 or 1).
    - "recall": required facts that have at least one supported claim / required
      facts. None when nothing is required.
    - "causes": sorted list of distinct failure causes (keys of INTERVENTION):
        * each stale / contradicted / unsupported claim label;
        * "wrong_citation" for a wrong citation; "missing_citation" only when
          resp["citations_required"];
        * "omission" when a required fact has NO claim about it at all. A wrong
          claim about it is already counted under its own label;
        * "invalid_refusal" when the response refused an answerable prompt. Then do
          not also report "omission". A refusal of an unanswerable prompt is correct.
    - "severity": sum of SEVERITY over the causes (each distinct cause once).
    - "fail": True when there is any cause. This is the response-level label.
    """
    raise NotImplementedError("HINT: Keep the denominators apart: precision counts claims that were made, recall counts facts that were owed.")


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    """Chance-corrected agreement of two raters on the same items.

    kappa = (p_o - p_e) / (1 - p_e). p_o is observed agreement. p_e is the
    agreement expected if each rater kept their own label frequencies but
    labeled at random. None when p_e == 1 (both raters used one single label).
    """
    raise NotImplementedError('HINT: Two raters who both say "supported" 90% of the time agree often by luck. Compute that luck from each rater\'s own frequencies.')


def evaluator_errors(auto: dict[str, str], gold: dict[str, str]) -> dict:
    """Compare an automatic judge with adjudicated labels (claim id -> label).

    Skip claims whose gold label is "ambiguous". A claim is a failure when its
    label is not "supported". Return
    - "missed": sorted ids that gold calls a failure and the judge calls supported;
    - "false_alarm": sorted ids that gold calls supported and the judge does not;
    - "miss_rate_by_label": {gold failure label: missed / gold count of that label}.
    """
    raise NotImplementedError("HINT: One accuracy number hides which failure type the judge cannot see. Group the misses by gold label.")


def hidden_by_response_label(scores: list[dict]) -> dict:
    """What a single pass/fail label per response throws away.

    Among failing responses (score_response dicts) return
    - "failing": how many there are;
    - "mixed_share": share that need two or more DISTINCT interventions
      (map causes through INTERVENTION first; two causes can share one fix);
    - "partly_right_share": share with precision > 0.
    Shares are None when nothing fails.
    """
    raise NotImplementedError("HINT: The question is about fixes, not causes. Map first, then count distinct values.")
