# Lab Report — Module 27, LAB C: RL Step Simulator

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: sketch trainer utilization and mean lag against eta = 0, 1, 2, 4, 8 for the heavy tail. Where does each curve flatten, and why?
- Section 1: predict whether any consumed sample can have a lag above eta.
- Section 2: list what the simulator holds constant that a real system does not.
- Section 4: one stage table (generation, update, push) that sums to the step time, next to the closed form of Lesson 27.5.
- Section 4: the lag histogram for one asynchronous run, split into generation and waiting staleness.
- Section 5: for which synchronous runs does the closed-form rollout fraction miss the declared tolerance? Which assumption fails there?
- Section 6: with equal lengths, how much of the asynchronous gain is left against each synchronous placement, and where does it come from?
- Section 7: which resource is the bottleneck at each GPU split, and what does a larger eta do in each case?
- Section 7: for a length cap, report the speedup next to what it did to the samples. Which reward rule would you apply to the truncated ones?
- Section 8: state that these results say nothing about learning quality, and name the run that would.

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
