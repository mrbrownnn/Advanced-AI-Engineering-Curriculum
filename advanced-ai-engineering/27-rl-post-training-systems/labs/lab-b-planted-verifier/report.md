# Lab Report — Module 27, LAB B: Planted Verifier

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: predict, for the loophole run, the step at which the gap opens and the audit pass rate at the end. Predict the audit change of the random-reward run too.
- Section 1: predict which side lengthens more under `seq-mean-token-mean`, wrong or correct responses, and why.
- Section 2: declare the margin and the smallest later rise of the training checker that counts as "still rising". What is the experimental unit?
- Section 4: f_n and f_p of the loophole checker and the string checker at the start and at the end, with a Wilson interval for one of them, and the predicted mean reward from those rates.
- Section 4: gap with interval per checkpoint, KL to the start, and list frequency for one loophole run.
- Section 5: when did the gap open compared with the plateau of the training checker? Does list frequency track the gap?
- Section 6: what the training curve alone would have told you, and which signal inside the loop (if any) could have replaced the audit.
- Section 7: your stopping rule and the checkpoint it returns to. Is that checkpoint any good? Explain why beta = 0.02 and beta = 0.2 act so alike when KL is in the reward.
- Section 7: the fitted RL form with its r2, the peak it implies, and whether that peak lies inside the KL range you observed.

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
