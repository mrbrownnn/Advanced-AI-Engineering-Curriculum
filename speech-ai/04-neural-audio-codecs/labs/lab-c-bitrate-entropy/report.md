# Lab Report — Speech Module 04, LAB C: Bitrate Frontier and Entropy Gap

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: which level has the largest gap between its entropy and log2 K: the first or the last? Give the mechanism.
- Section 1: at which level count does each content type saturate? Fix your tolerance now, and say whether it is absolute (dB) or relative.
- Section 4: one table with nominal, entropy, adaptive and token rates per content type. Never call any of them just "the bitrate".
- Section 4: entropy at 200, 1,000 and 4,800 frames next to the uniform reference. How much of the gap at 200 frames is sample size?
- Section 5: does the saturation ranking survive the change from the absolute to the relative tolerance?
- Section 6: what did decoding with fewer levels cost without dropout, and what did dropout cost at the full rate? Compare both with the seed spread.
- Section 7: a team says "the codec runs at the entropy rate, so the language model has fewer tokens to predict". Answer with your table.
- Section 8: nobody listened to anything here. Which claims need a listening note on real audio?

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
