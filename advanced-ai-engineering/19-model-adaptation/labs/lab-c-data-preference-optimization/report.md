# Lab Report — Module 19, LAB C: Data and Preference Optimization

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: four predictions, one per hypothesis in §06: the effect of removing near-duplicates, of a lower beta, of length normalization on wrong answers, and of removing the KL term. Give a direction and a size for each.
- Section 1: the derivative of the DPO loss with respect to the chosen log probability, on paper. What does it say about the size of an update when beta is small?
- Section 4: the data manifest, with the threshold. How many planted copies did the scan miss, and why? Compute the Jaccard value of both kinds of copy by hand.
- Section 4: response token share and response loss share before and after training, with and without the mask.
- Section 5: compare `leaky` with `dedup` and with `dedup, same size`. Which comparison isolates leakage? Use the three groups of evaluation items.
- Section 5: KL to reference by beta for both optimizers. State the claim that survives.
- Section 5: response length by correctness, before and after GRPO. Was the falsifier triggered?
- Section 6: the planted bug: the measurement that exposed it, the expected and observed value, the root cause in one sentence, and why the training loss did not show it.
- Section 6: wrong template and missing mask: held-out validity for each. Which one would an offline test miss that uses the training template?
- Section 7: the poisoning exercise: gate result and triggered result for clean and poisoned runs. What does the gate allow you to claim? Which control would have stopped this?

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
