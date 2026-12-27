# Lab Report — Speech Module 05, LAB E: Word Timestamps and Aligner Bias

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the sign and size of the median start error and of the median end error, for spikes and for span edges, at 40 ms and at 80 ms frames.
- Section 1: look at your definitions. On an utterance that greedy decodes correctly, how can a spike start differ from a span-edge start?
- Section 2: which utterances does each row cover, and what does that selection do to the comparison?
- Section 4: signed median with interval, MAE, share within 50 ms, and the bias by word duration, for starts and ends.
- Section 5: do span edges reduce the start error? The end error? By how much, in frames?
- Section 6: for each break, the number that exposes it, and one number that looks normal or even better.
- Section 7: a fixed offset, span edges, or a prior-trained model: what does each one repair, and what does it cost? Report recognition accuracy next to timing.
- Section 8: the redaction contract in README §08 is +-100 ms. What would you need to measure before you apply any number from this lab?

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
