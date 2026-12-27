# Lab Report — Speech Module 12, LAB D: TTS Panel and Speed Report

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: system P is clean but drifts from the target voice; system Q is closer but copies the prompt noise. Predict the better system under each embedder, each prompt kind, each ASR model and each cleanup, at prompt noise 0 and 0.3.
- Section 1: predict RTFx, p50 and p99 for batch 1 and batch 32 at 0.5 and at 6 requests per second.
- Section 2: declare what counts as a changed ranking: a change of the bare means, or a reversal in which both intervals exclude 0. Say why before you run.
- Section 4: the SIM table (embedder x prompt) with the natural ceiling, and the ASR-WER table (ASR model x cleanup), pooled and utterance mean. Name every instrument.
- Section 4: the speed table with load, batch limit, window, request count, percentile method and timeout count.
- Section 5: was the hypothesis rejected under your definition? Does the answer change under the other definition?
- Section 6: the planted bug: the measurement that exposed it, expected and observed value, root cause in one sentence, and which decision it would have reversed.
- Section 7: SIM and ASR-WER disagree at high prompt noise. What would you tell the release meeting?
- Section 8: which verdicts follow from assumed error rates? Which real measurement replaces each of them?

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
