# Lab Report — World Models Module 01, LAB A: Dyna-Q versus Q-Learning

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the ratio of real steps, Q-learning over Dyna-Q, for n = 5 and n = 50 without slip. Then predict the same ratio at slip 0.3. Does n = 50 beat n = 5?
- Section 1: predict which agent recovers first after the wall moves, and why.
- Section 2: which quantity is matched between the methods, and which quantities are not?
- Section 4: median real steps, censored seeds, and total updates for every cell. Give the interval for each ratio.
- Section 4: at slip 0.3 compare the two step sizes for each n. What does a large step size do when most updates are imagined?
- Section 5: does the saving shrink with slip? Use the intervals, not only the point estimates.
- Section 6: after the wall moves, how much probability does the stored model still give to the old opening? How is it related to recovery?
- Section 6: the planted bug: the measurement that exposed it, the expected and observed value, and the root cause in one sentence.
- Section 7: name one change to the model and one change to exploration that could speed up recovery. Test one.
- Section 8: at 10 real steps per second, how many hours does the saving represent? When is it not worth the extra updates?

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
