# Lab Report — World Models Module 06, LAB A: Throughput and Stability Sweep

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the N where rho stops growing nearly linearly on your machine, and rho there.
- Section 1: for a stack of three equal blocks with damped contacts, predict the ratio of 2/omega to the measured limit.
- Section 2: which stages are inside your t_b? State what else ran on the machine.
- Section 4: the rho-N table with t_b per stage, best and worst repeat, and the rho you would have reported from physics alone.
- Section 4: the instability timestep next to k, c, and the masses of the scene.
- Section 5: was the pre-registered factor of two met in every scene? Which ingredient breaks it?
- Section 6: the energy audit of one policy trained at 5 ms and one at 6.67 ms. Who paid for the height?
- Section 7: choose N and dt for a one-hour run. Give robot-hours and the margin to the stability limit.
- Section 8: a policy can also lose height in the fine simulator without any integrator energy. What else could cause that here?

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
