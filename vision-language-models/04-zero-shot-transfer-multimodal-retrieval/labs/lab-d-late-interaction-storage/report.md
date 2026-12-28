# Lab Report — Vision-Language Module 04, LAB D: ColPali Page Retrieval and the Storage Ledger

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the change of nDCG@5 at pool factor 3 for sparse and for dense pages, in points.
- Section 1: will removing the stored padding change any score? Say when it could, before you count.
- Section 2: the slices were fixed before the measurement. What is the resampling unit of the interval, and why not the query?
- Section 4: one query and one page scored by hand: the row maxima, their sum, and the value from your matrix function.
- Section 4: a table with bytes per page, GiB per million pages, and nDCG@5 per slice with intervals. Plot quality against bytes for both slices.
- Section 4: raw and length-normalized score ranges for 3, 8 and 20 words, for relevant and for other pages.
- Section 5: what does the average over both slices hide at factor 3?
- Section 6: what happens to one raw cut-off when the query processor changes from 10 to 5 augmentation tokens? Which log entry would have shown it?
- Section 6: page-to-text retrieval: which computation did you use, and what does the transposed forward score tell you?
- Section 7: what separates pooling from dropping the same number of vectors at random?
- Section 8: which of these numbers would you have to measure again for a real model, and which are arithmetic?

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
