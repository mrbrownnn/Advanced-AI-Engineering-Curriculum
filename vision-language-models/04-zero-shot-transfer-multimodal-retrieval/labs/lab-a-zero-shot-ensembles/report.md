# Lab Report — Vision-Language Module 04, LAB A: Zero-Shot Classifiers, Ensembles, and the Random-Descriptor Control

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: put these in order before you run anything: bare label, one template, 7 templates, descriptors, random descriptors. Give a size in accuracy points for each step, and say which steps you expect to be inside the interval.
- Section 1: predict top-1 and mean max-probability when 10 synonyms join the candidate list.
- Section 2: the experimental unit of the interval. What does an interval over images say about another checkpoint?
- Section 4: a table with top-1, top-5 and the paired difference for both checkpoints. Mark every difference whose sign changes between them.
- Section 4: the spread over the 7 single templates and over the 10 random draws, next to the ensemble gain.
- Section 5: which parts of the hypothesis held? What about the training captions could explain the parts that did not?
- Section 6: which break changes the order of the cosines, and which one only changes the probabilities?
- Section 6: why can a softmax above 0.5 never give both tags of a two-shape image? What did the thresholds cost in precision?
- Section 7: the seven templates have almost the same mean length for every class. When would the missing re-normalization matter?
- Section 8: name one conclusion that would need a real checkpoint before you use it.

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
