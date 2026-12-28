# Lab Report — Vision-Language Module 01, LAB B: Geometry Policies on Screenshots and Photos

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: before running, compute by hand for the four page types in `run_policies.py`: kept fraction, glyph height in patches, distortion. Use `S = 336`, `P = 14`.
- Section 1: at which glyph height, in patches, do you expect the probe to fail? Do you expect the same limit under pad and under squash?
- Section 1: predict what happens to text detection when the antialias filter is turned off.
- Section 2: the pair (text line, flat bar) is the unit. Why is a found rate without a false-alarm rate worthless?
- Section 4: found rate by policy, by place, and by glyph height in patches. Give `n` for each cell.
- Section 5: "the formula predicts the removed region exactly". What do the edge errors say, and which rounding causes them?
- Section 6: for each break, `rho`, mean level difference, and cosine. Which break changes few levels but moves the embedding?
- Section 7: choose a policy for tall receipts with the total at the bottom. What must be true about the encoder?
- Section 8: where the text sits was chosen by the design. What would you need to know about real uploads?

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
