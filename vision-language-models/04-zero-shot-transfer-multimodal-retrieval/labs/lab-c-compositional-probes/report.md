# Lab Report — Vision-Language Module 04, LAB C: Compositional, Counting, and Negation Probes with a Text-Only Control

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the accuracy of the encoder and of the text-only model for each of the eight probe types. Which ones do you expect below 0.5?
- Section 1: predict the share of the 780 pairs that trained free vectors realize at D = 2, 4, 8 and 16.
- Section 2: how was each false caption made, and how did you make sure that it is false?
- Section 4: per-type accuracy with Wilson intervals, with the text-only column and the other-image column beside it.
- Section 4: Winoground-style text, image and group scores against 1/4, 1/4 and 1/6. Which is lower, text or image, and why?
- Section 5: for each probe type, write one sentence: does a high score here show vision, language priors, or both?
- Section 5: the count probe split by true number. Is the encoder counting?
- Section 6: which of the gains of the linear head and of the fine-tune survive the other wording? Which claim would you publish without that column?
- Section 7: trained vectors at D = 4 miss most pairs, and the constructed ones miss none. What does each result show, and what does neither show?
- Section 8: which query types would you keep away from this index, and what would you use instead?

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
