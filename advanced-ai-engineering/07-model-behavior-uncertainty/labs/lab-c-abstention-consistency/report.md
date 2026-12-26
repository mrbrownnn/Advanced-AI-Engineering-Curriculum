# Lab Report — Module 07, LAB C: Abstention and Consistency Illusions

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Before running: predict the entropy drop on `paraphrase` questions, the change of AUROC inside that kind, and the accept rate on `misconception` questions.
- Which part of the hypothesis is arithmetic (it could not have failed), and which part could have been wrong?
- Operating point: signal, threshold, coverage, risk, utility, rejected items (and how many were right), queue load, calls per question. Name two rejected alternatives and why.
- Compare selection-split and test-split utility for each signal. How optimistic was selection?
- Cluster audit: split and merge counts per judge. Which error is more dangerous for this service, and why?
- Counterexamples: three questions with zero entropy and a wrong answer. Which outside evidence would catch them?
- False rejects on `multi` questions: the model disagrees with itself and every answer is right. What should the service do with them?
- Is one more sample worth its cost? Use the sample-count sweep, and say what a single seed cannot tell you.
- State the latency you assume for sequential and for parallel sampling.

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
