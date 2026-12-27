# Lab Report — Speech Module 06, LAB D: Hallucination Suppression vs Deletion

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: for each mitigation, predict HR and DR relative to the baseline, and the clip type where it fails. Name the method you expect to come closest to breaking the hypothesis.
- Section 1: write the acceptance rule now: how many lost utterances is one removed phantom clip worth in your product?
- Section 2: the non-speech clips that build the phrase bag differ from the clips that score it. Why?
- Section 4: HR and DR with counts and intervals, by non-speech type and by utterance kind.
- Section 4: the paired trade (fixed, broken, lost, gained) for each method.
- Section 5: which method lowers HR by more than half? For each, how many utterances did it lose, and is that different from zero given the sample size?
- Section 6: remove the "thank you" and "bye" references, then the quiet clips. Which method now looks free? What does this say about a test set?
- Section 7: the break-even cost between your two best methods, and your decision.
- Section 8: which results follow from the toy's priors and null score, and which steps remain for a real checkpoint?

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
