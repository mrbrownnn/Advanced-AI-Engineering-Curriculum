# Lab Report — Speech Module 07, LAB B: Embeddings and the Clustering Threshold

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the EER at 0.5, 1, 2, and 4 s, and the threshold with the lowest confusion for 2, 4, and 8 speakers, as a distance and as a cosine.
- Section 1: predict the estimated speaker count at that best threshold. Is it below, at, or above the true count?
- Section 4: a table with threshold (distance and cosine), estimated count, and confusion, for AHC and VBx.
- Section 4: the shares of wrong time next to the shares of all time.
- Section 5: is confusion lowest at the true count? If not, what fills the other clusters?
- Section 5: which turns are *labeled* wrong, and which turns *caused* it? What does the two-pass arm add to the attribution table?
- Section 6: for each break, could any threshold repair it? Show the number.
- Section 7: rewrite the diagnostic rule "if confusion stays high with the oracle count, the embeddings are the bottleneck" so that it survives your data.
- Section 8: what has to be true of real embeddings for your conclusion to transfer?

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
