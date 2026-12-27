# Lab Report — Generative Media Module 03, LAB B: Guidance Sweep Frontier

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict alignment, saturation, and diversity at w = 1, 7.5, and 20. Say where you expect alignment to stop rising.
- Section 1: predict whether rescale lowers saturation at matched alignment, and what else it changes.
- Section 2: state your guidance convention, and which alignment levels you will compare. Fix them before you run.
- Section 4: the frontier (alignment against saturation, and against diversity) for the three arms, with denoiser calls per image.
- Section 4: rescale against plain, once at equal w and once at equal alignment. Do the two comparisons agree?
- Section 5: did alignment reach a plateau, or only slow down? Say how you decided.
- Section 5: the negative prompt arm behaves very differently from the empty prompt. Explain it from the difference vector late in sampling.
- Section 6: for each break, the symptom you predicted and the one you saw. Which symptoms could you detect from telemetry alone?
- Section 7: which scale and rescale setting would you ship, and how much diversity do you pay for it?
- Section 8: this denoiser is exact. Name one effect of guidance on a real checkpoint that this lab cannot show.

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
