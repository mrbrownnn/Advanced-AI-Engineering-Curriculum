# Lab Report — Generative Media Module 05, LAB A: Toy Flow Matching and the NFE Frontier

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: for the uniform grid, predict the smallest NFE at which Heun beats Euler. Predict sliced W2 at 1, 4 and 32 NFE, as a multiple of the floor between two fresh target samples.
- Section 1: predict what shift 3 does on this 2-D toy at 8 NFE: better, worse, or no change.
- Section 2: state the path, training and sampler contracts. Say which end is noise.
- Section 4: the frontier at equal NFE for the exact field and for the networks, with the range over training seeds and the floor.
- Section 4: the first and last three grid values that the network received for each shift.
- Section 5: solver_error keeps falling after sliced W2 stops. What limits sliced W2 there?
- Section 6: for each broken contract, does more NFE repair it? How would you tell each one from a model that only needs more steps?
- Section 7: trajectories.svg shows bent paths, but every training path was straight. Explain with the crossing-paths example.
- Section 8: what must you measure again on a real image model before you change its sampler?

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
