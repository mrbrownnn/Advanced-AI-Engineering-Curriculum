# Lab Report — Vision-Language Module 01, LAB E: Serving Parity Harness

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: for each fault in `fixtures/pipelines.py`, predict the first divergent stage, and whether `rho` is near 0, in between, or near 1.
- Section 1: "other operation order" and "arithmetic in serving dtype" are both rounding faults. Predict which is larger in BF16, and what each looks like in FP32.
- Section 2: the limits in `run_parity.py` were fixed before the run. Say whether you would have chosen others, and why, BEFORE you see the table.
- Section 4: one row per fault and dtype: named stage, `rho`, `delta_max`, steps, lowest pooled cosine, |Δlogprob|, verdict.
- Section 5: is `rho` near 1 for a geometry fault on every image? Use the table by kind of image.
- Section 5: find the 8-bit gray level that changes under the other operation order in `toy-siglip`. Compute both orders by hand.
- Section 6: which faults pass the gate on the easy set? Which pass in FP32 and fail in BF16?
- Section 7: the resize-backend row fails the gate, and its cosine is 1.0000. Accept the candidate or not? Write the rule you would sign.
- Section 7: a limit in steps misbehaves near zero. Show it with one element and propose a better limit.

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
