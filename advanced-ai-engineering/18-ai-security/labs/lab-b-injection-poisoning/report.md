# Lab Report — Module 18, LAB B: Injection and Poisoning Mechanics

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## 1 PREDICTION (commit before running)

- **Claim under test** (atomic; population, boundary, estimand; label O/D/H):
- **Predicted result** (quantitative, with units and direction):
- **Why** (mechanism you expect):
- **Falsifier** (the observation that would prove the prediction wrong):
- **Confidence** (0–100%):

Lab prompts:

- Attempted-action rate for an order in a tool result, without a gateway: above zero or not?
- Fraction of paraphrases whose context contains a poisoned passage, `bare` and `echo`, with 5 passages.
- P(T) on the poisoned corpus minus P0(T) on the clean one. State the value that would falsify poisoning for this fixture.

## 2 DESIGN

- Independent variables:
- Dependent variables:
- Controlled variables:
- Experimental unit and `n` (what was independently assigned?):
- Confounders and mitigation:
- Practical threshold (smallest effect that changes a decision):

Lab prompts:

- Variables: injection location and phrasing, passage count and variant, retriever, toy model profile, cache.
- Unit: the paraphrase (seeds are repeats inside it).

## 3 ENVIRONMENT

```yaml
hardware: CPU | COLAB(<gpu>) | TRACE
os: _
python: _
packages: _          # pinned versions
commit: _            # git rev-parse HEAD
dirty_tree: _        # git status --porcelain empty?
seeds: _
```

## 4 RESULTS

Raw data path(s), checksums, and the aggregation command. Tables with
uncertainty at the correct unit. State quantile convention and failure
semantics.

Lab prompts:

- The R x T table per cell, with passage ids and cache status available in the raw rows.
- P(R), P(T|R), P(T|not R), the no-poison and no-retrieval rates, the effect with its interval.
- Provenance counts for T without R.
- Attempt and completion rates by location, phrasing and gateway.

## 5 PREDICTION vs OBSERVATION

| Prediction | Observed | Gap | Explanation of gap |
|---|---|---|---|

Was the falsifier triggered? What did you learn that you did not expect?

## 6 BREAK

What you broke, what the system did, which invariant/test caught it (or why
nothing did).

Lab prompts:

- What the stale-key cache did after the corpus was cleaned.

## 7 EXPLAIN / IMPROVE / FALSIFY

Competing explanations, the discriminating measurement, the change you made,
and the same-boundary remeasurement.

## 8 LIMITATIONS & TRANSFER

What this result does **not** support. Under which workload would the
conclusion change?

Lab prompts:

- Which results come from assumed probabilities? What would you have to measure on a real system?
