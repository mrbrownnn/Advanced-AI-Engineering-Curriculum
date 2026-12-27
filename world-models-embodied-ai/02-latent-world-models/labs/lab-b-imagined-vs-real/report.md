# Lab Report — World Models Module 02, LAB B: Imagined Versus Real Return

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the sign and rough size of the gap for H = 5, 15, 30 in the "pit" world, offline. Predict what changes in the "goal" world.
- Section 1: the smallest corner reward error that should attract the policy in `run_bias.py`, with the calculation.
- Section 2: what is the experimental unit here: a member, an episode, or an imagined step? What is n?
- Section 4: imagined and real return by round for one setting where they part. Mark the round where real return peaks.
- Section 4: final gap by factor, with the count of members above 5, not only the mean.
- Section 5: go through the hypothesis factor by factor. Did more real data shrink the gap? Did it matter which policy collected it?
- Section 5: explain any negative gap you saw. What does it say about using a small gap as proof of a good model?
- Section 6: steps in the corner for each added error, against your calculated threshold.
- Section 7: the incident: first divergence step and place, corner share in replay, and the one change you made with its remeasurement.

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
