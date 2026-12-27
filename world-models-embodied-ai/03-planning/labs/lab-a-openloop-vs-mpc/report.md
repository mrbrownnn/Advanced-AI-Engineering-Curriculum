# Lab Report — World Models Module 03, LAB A: Open-Loop vs MPC Under a Biased Model

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: for the cart with b = 0.02, predict the settled error of open loop, MPC, and offset-free MPC at H = 5, 15, and 30. Do it for both objectives, `arrive` and `track`.
- Section 1: for the pendulum without a terminal value, sketch real return against H from 5 to 80. Where do you expect it to stop improving, and why?
- Section 2: what does one seed vary here, and what does it not vary?
- Section 4: the error table by bias, push, horizon, and controller, next to H * b.
- Section 4: model steps per decision, measured median and p99 latency, and the assumed latency. Keep the measured and assumed numbers in separate columns.
- Section 5: under which objective does the offset grow like H * b? Explain the difference from the first action each planner prefers.
- Section 6: the planted bug: the value it settles at, the value Lesson WM3.1 predicts without any estimate, the root cause in one sentence, and the logged signal that exposes it.
- Section 6: what does `use_age=True` recover, and what can it not recover?
- Section 7: a longer horizon made the pendulum worse. Give two explanations and the row, or the extra run, that separates them.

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
