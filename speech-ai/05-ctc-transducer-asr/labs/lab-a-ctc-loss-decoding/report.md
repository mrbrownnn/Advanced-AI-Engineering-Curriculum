# Lab Report — Speech Module 05, LAB A: CTC Loss, Feasibility, and n-gram Decoding

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: of 400 random targets over 4 labels with T >= U, how many will be infeasible? Predict which of S, I and D grows when the word bonus goes from 1 to 3.
- Section 2: which data set picked the weights, and which one reported them? How often did you look at the second one?
- Section 4: the largest relative gap to the library, and whether the bound T < U + r and the infinite losses are the same set.
- Section 4: how many losses does `zero_infinity` report as 0, and what would your training log show?
- Section 4: the dev grid with S, I and D side by side, the chosen point, and the test result with its interval.
- Section 5: do weights tuned on short utterances hold on the long test set? What did you expect?
- Section 6: the planted bug: the measurement that exposed it, the expected and observed value, the root cause in one sentence, and what it did to WER.
- Section 6: which symptom would tell a wrong blank index from a wrong LM text normalization?
- Section 8: which of these conclusions depend on how the posteriors were drawn?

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
