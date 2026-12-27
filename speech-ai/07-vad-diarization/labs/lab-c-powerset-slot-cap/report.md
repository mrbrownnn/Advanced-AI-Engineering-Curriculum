# Lab Report — Speech Module 07, LAB C: Powerset Segmentation and the Slot Cap

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the range of overlap DER over thresholds 0.1-0.9, and where the powerset model falls in that range.
- Section 1: predict the ratio (miss on frames with 3+ speakers) / (floor for m = 2). Can it be below 1 for the m = 2 model? For the multi-label model?
- Section 2: one training seed per loss. What can you conclude from a small gap?
- Section 4: DER by depth 1, 2, and 3+ for each system, with the number of reference speaker frames.
- Section 4: the floor in speaker frames and as a share of reference speaker time.
- Section 5: "no threshold" is true by construction. Which claim about powerset training could still have failed?
- Section 6: how does the m = 3 control change your explanation of the miss at depth 3+?
- Section 7: a threshold trades one depth for another. Which threshold would you ship, and for which overlap share?
- Section 8: what do real chunks have that these do not (reverberation, unequal loudness, similar voices)?

## 1 PREDICTION (commit before running)

- **Claim under test** (atomic; population, boundary, estimand; label O/D/H):
- **Predicted result** (quantitative, with units and direction):
- **Why** (mechanism you expect):
- **Falsifier** (the observation that would prove the prediction wrong):
- **Confidence** (0–100%):

## 2 DESIGN

- Independent variables:
- Dependent variables:
- Controlled variables:
- Experimental unit and `n` (what was independently assigned?):
- Confounders and mitigation:
- Practical threshold (smallest effect that changes a decision):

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

## 5 PREDICTION vs OBSERVATION

| Prediction | Observed | Gap | Explanation of gap |
|---|---|---|---|

Was the falsifier triggered? What did you learn that you did not expect?

## 6 BREAK

What you broke, what the system did, which invariant/test caught it (or why
nothing did).

## 7 EXPLAIN / IMPROVE / FALSIFY

Competing explanations, the discriminating measurement, the change you made,
and the same-boundary remeasurement.

## 8 LIMITATIONS & TRANSFER

What this result does **not** support. Under which workload would the
conclusion change?
