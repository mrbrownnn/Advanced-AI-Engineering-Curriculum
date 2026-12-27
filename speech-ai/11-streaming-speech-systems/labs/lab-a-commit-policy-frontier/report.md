# Lab Report — Speech Module 11, LAB A: Commit Policy and Chunk-Size Frontier

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: use `commit_interval` with the assumed compute and transport time to predict the mean latency at C = 1.0 s for LocalAgreement-2 and for AlignAtt with 10, 25 and 50 frames. State the predicted difference for each threshold.
- Section 1: predict which policies show revisions, and which show cut words. Say what the user would see in each case.
- Section 2: which words does the latency metric leave out? Could that favour one policy?
- Section 4: one frontier table or plot: latency against WER, with revisions as a label, for each chunk size.
- Section 5: the observed difference between the two policies is not C - 0.02 x threshold. Split the gap into a LocalAgreement part and an AlignAtt part, and name the cause of each. Use the attention-position runs as evidence.
- Section 6: for each break, the number that changed first. In the 20-minute run, say when one stream alone falls behind.
- Section 7: the seam guard removes words that were really said twice. Show the cost, and say what you would lose without the guard.
- Section 7: pick one policy and chunk size for live captions with a 1.5 s mean latency target. Give the runner-up and the measurement that would change your mind.
- Section 8: list the assumptions in `toy_recognizer.py` that your choice depends on.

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
