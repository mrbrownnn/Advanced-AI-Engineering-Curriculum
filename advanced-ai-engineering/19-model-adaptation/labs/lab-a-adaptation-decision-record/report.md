# Lab Report — Module 19, LAB A: Adaptation Decision Record

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: declare delta, the prices, and the horizon in `fixtures/prices.yaml` before the run, and copy them here. Predict the verdict of each half.
- Section 1: predict what happens to the 20 facts that did **not** change after the model is retrained on the 20 that did.
- Section 2: what is the independent unit in the freshness test, and why is it not the question?
- Section 4: one decision record per failure class: alternatives tried, cost terms with prices, delta, verdict with interval, and the falsifier.
- Section 4: retrieval recall next to RAG accuracy for k = 1 and k = 3, and for `replace` and `append` index writes. Which misses belong to the retriever and which to the reader?
- Section 5: which verdicts follow from the assumed prices alone? At which request volume does the format verdict flip?
- Section 6: the format verdict by slice, for both training sets. What would a single overall number have hidden?
- Section 7: the freshness claim compares accuracy on changed facts only. Is that enough to choose? Name the measurement in your raw rows that the claim leaves out.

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
