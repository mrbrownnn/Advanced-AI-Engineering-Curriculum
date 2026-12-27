# Lab Report — Speech Module 03, LAB D: Low-Label CTC Fine-Tuning Policies

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: rank the five policies at 8 and at 48 labelled utterances. Give the size of the re-initialization gain at each budget.
- Section 1: predict what `mask_time_prob = 0.65` does to the masked fraction and to the error rate.
- Section 2: name the unit behind each interval: test utterances for the bootstrap, label subsets for the seeds. Which of the two decides a policy?
- Section 3: add the manifest of Lesson 3.7: `mask_time_prob`, freezing schedule, re-initialized layers, and whether `masked_spec_embed` was loaded.
- Section 4: token error rate by policy, budget and seed, with paired intervals against the standard policy, and training time.
- Section 5: does the re-initialization result agree with the published table in Lesson 3.6? If not, list the differences between the two setups before you explain.
- Section 6: the tensor report for the missing mask vector, before and after the simulated fix. Under which setting would the bug stay invisible?
- Section 7: a colleague reports the best of three seeds at the small budget. What would your table look like if you did the same?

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
