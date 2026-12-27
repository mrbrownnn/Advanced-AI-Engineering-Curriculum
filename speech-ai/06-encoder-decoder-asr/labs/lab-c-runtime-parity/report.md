# Lab Report — Speech Module 06, LAB C: Runtime Parity Replay

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict disagreement with the reference runtime, in words per 100, for each runtime with its defaults and after alignment. Which single parameter do you expect to close most of the gap?
- Section 1: after how many repeats of a short phrase does the ratio cross 2.4 on text bytes? And 2.4 on token bytes?
- Section 2: which differences can no parameter remove? Name them before you run.
- Section 4: the default and aligned table: disagreement, WER, silent insertions, retries, skips.
- Section 4: `active_guards` for the configuration of Incident 06.1.
- Section 5: is lower disagreement the same as lower WER? Find a row where they move in opposite directions, or say that there is none.
- Section 6: turn the batched defaults back one at a time. State what this says about the hypothesis on issue #1179, and what it cannot say.
- Section 7: choose a token-byte threshold for one runtime. On which strings was it matched, and on which strings did you test it?
- Section 8: which defaults did `runtimes.py` assume, and how will you check each at the pinned commit?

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
