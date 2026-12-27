# Lab Report — Speech Module 06, LAB A: Window, Token, and Language Audit

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: before running, write the ids of `<|transcribe|>`, `<|notimestamps|>` and `<|2.48|>` for both checkpoints, and say which ids do not move.
- Section 1: a file has 35 s of language 1 and then 145 s of language 2. Predict the language chosen for each of the six windows, for detect-once and for per-window detection. Window 2 holds both languages: say what you expect there.
- Section 4: table of clip length, windows, mel shape, real positions, padding fraction.
- Section 4: per-window table of detected language, probability after the mask, language mass before the mask, language used, and WER.
- Section 5: for the window of silence, compare the probability after the mask with the mass before it. Which one would you put in a production log, and why?
- Section 6: compare the two ways of feeding 80-bin features to the 128-bin checkpoint. Which failure would you rather have?
- Section 6: with 50,364 hard-coded on the 100-language checkpoint, by how much is each time wrong, and why would a listener not notice?
- Section 8: which results follow from the toy's assumptions (separate lexicons, assumed prior), and what must be measured on a real checkpoint?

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
