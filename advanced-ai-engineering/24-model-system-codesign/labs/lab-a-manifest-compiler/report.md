# Lab Report — Module 24, LAB A: Architecture Manifest Compiler and Matched Workload

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the ratio of KV capacity, GQA over MHA, at 8,192 tokens on 8 GPUs. Will it be the same at 2,048 and 32,768 tokens? Say why before you compute.
- Section 1: how many requests do you think an independent-draw generator needs before two seeds agree within a CDF gap of 0.05?
- Section 4: the parameter table for each config, and its difference from the published total. For DeepSeek-V3 say which fields you checked against the pinned config.
- Section 4: weights in GB and in GiB, and KV bytes per token, each with its value class and boundary.
- Section 4: logical and physical KV bytes per token at TP 4, 8 and 16. Explain every cell that has no number.
- Section 5: split the gap between the capacity ratio and 8 into a part from larger weights and a part from rounding down.
- Section 6: what does your compiler do with the DeepSeek-V3 config on the GQA path? What number would a compiler without that check have returned, and how far off is it?
- Section 6: the matching result for the independent generator, and the smallest n at which you would have trusted it.
- Section 7: a matched generator fixes the length population. Name two properties of real traffic that it does not match.
- Section 8: which entries of your resource vector would a profiler have to replace?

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
