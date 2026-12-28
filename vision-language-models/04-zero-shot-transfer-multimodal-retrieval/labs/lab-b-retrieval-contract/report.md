# Lab Report — Vision-Language Module 04, LAB B: Retrieval Metrics Under Contract Changes

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict R@10 in both directions for each contract break. Which breaks change only one direction?
- Section 1: what is K/N here, and which breaks do you expect to reach it?
- Section 2: write the protocol line you will put next to every number: direction, positives per query, tie rule, N.
- Section 4: the full table, both directions, with the spread over the seven caption wordings beside it.
- Section 4: matched and random cosines for both checkpoints, and the precision and recall of one cut-off on both.
- Section 4: tied queries before and after duplication, and R@1 for the originals, the copies and the rest.
- Section 5: five captions per image: is image-to-text easier or harder than with one caption, at K = 1 and at K = 10? What else changed besides the number of positives?
- Section 6: the planted bug: the measurement that exposed it, the expected and observed value, the root cause in one sentence, and which corpus sizes would hide it.
- Section 7: a colleague sees R@10 drop by ten points in production only. List the measurements that separate a contract break from a search bug.
- Section 8: which of these losses depend on this small encoder, and which follow from the definitions?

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
