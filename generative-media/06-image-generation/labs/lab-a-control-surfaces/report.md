# Lab Report — Generative Media Module 06, LAB A: Control Surfaces

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict E and F for every row of the cost questions in the lab README. Then predict alignment and diversity from w = 1 to w = 12, once for a model trained on noisy captions and once for clean captions.
- Section 1: predict what the control scale does to prompt alignment when the map agrees with the prompt, and when it conflicts with it.
- Section 2: which seeds and which noise do two settings share, and why does that matter?
- Section 4: predicted E and F next to the recorded calls. Does wall time follow E?
- Section 4: alignment, share of right shapes, diversity, and saturation by w.
- Section 5: which part of the hypothesis held for which model? State the condition under which guidance helps alignment.
- Section 6: the three breaks: a negative prompt at w = 1, strength 1.0, and the 8x8 control map. For each: what you expected, what happened, and whether an error or only a metric showed it.
- Section 7: the control scale that you would ship, with the edge agreement you gain and the alignment you lose.
- Section 8: which of these results do you expect to change on a real text-to-image model, and how would you check?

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
