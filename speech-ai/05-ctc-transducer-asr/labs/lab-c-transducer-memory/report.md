# Lab Report — Speech Module 05, LAB C: Transducer Memory: Dense, Pruned, and Fused

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the ratio of peak training memory to B T (U + 1) V b for the dense loss. Name the tensors that you count.
- Section 1: predict which `s_range` values train, which fail, and how you will see it.
- Section 2: what does the peak meter count, and what does it leave out?
- Section 4: peak memory and step time for the three losses at U = 20, 60, 120. Which growth is linear in U and which is not?
- Section 4: the loss inside the window next to the dense loss of the same model, for each `s_range`.
- Section 5: did the smallest legal `s_range` cost accuracy? If not, what in the data makes it harmless?
- Section 6: the three breaks, each with the first number that shows it.
- Section 7: the longest U and largest batch you would allow for a 16 GB device, V = 1024, fp32, T = 250. State the multiplier over the logits that you used and where it comes from.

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
