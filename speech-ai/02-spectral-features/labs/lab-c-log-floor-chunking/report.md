# Lab Report — Speech Module 02, LAB C: Log, Floor, and Chunking Break Tests

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict the shift for gains of +20, -20 and -40 dB. For which values is it not exact?
- Section 1: a loud click sits in chunk 1 of 4. Say for each chunk whether chunked features differ from whole-file features, and in which direction.
- Section 1: predict in which scene the relative floor does nothing at all.
- Section 4: clamped share per scene with the chunk's own peak and with the file peak, and the share of changed values.
- Section 4: toy word error rate per condition with the paired interval. Say whose error rate it is.
- Section 5: where did a large feature change leave the toy error rate alone? What about the training data could explain that? State it as a hypothesis and name the test.
- Section 6: the planted bug: the property of the input that decides, the expected and observed value, the root cause in one sentence, and why most clips hide it.
- Section 7: your streaming rule for the peak. What do you send to the model before the input has ended?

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
