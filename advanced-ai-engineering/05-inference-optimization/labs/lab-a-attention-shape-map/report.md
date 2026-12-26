# Lab Report — Module 05, LAB A: Attention Parity and Shape-Regime Map

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: for each of the nine shapes in `experiments/run_shape_map.py`, predict the traffic ratio (tiled / reference) with `dense_traffic_bytes` where the shape is unmasked, and by reasoning where it is masked. Predict separately whether NumPy time goes up or down.
- Section 2: write your parity tolerance and why you chose it.
- Section 4: show the hand calculation of the Lesson 5.1 guided practice next to your state after each tile.
- Section 4: give traffic and time in separate tables. Name the boundary of each.
- Section 5: which shapes break the claim that tiling cuts traffic? Derive the condition on tile size and head dimension.
- Section 6: which test fails when m starts at 0? When the rescale factor is left out? When the mask is ignored?
- Section 7: attention share is given per shape. What is the largest end-to-end gain an infinitely fast attention could give?
- Attach the Section 09 source trace. If you ran the GPU extension, attach traces for three regimes; if not, say so in section 8.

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
