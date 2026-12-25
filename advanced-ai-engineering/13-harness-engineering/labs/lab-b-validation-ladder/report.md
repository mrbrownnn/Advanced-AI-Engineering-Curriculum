# Lab Report — Module 13, LAB B: Structured-Output Validation Ladder

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Before running: predict the parse, schema and accepted rates for the four paths, and say which differences follow from how masking works and which are a real question.
- Per-stage table: for every case in `fixtures/cases.json`, the first failing stage of each candidate.
- Feature coverage: keyword, enforced by narrow, enforced by wide, only checked after the fact, unsupported.
- Show one grammar-valid output that is wrong. Which of the four artifacts would have caught it?
- What did the grammar turn a refusal into? What should the harness do about it?

### Source trace at XGrammar `4221346f3d26b8306b46de19cb40c8a525c4871c`

1. Entry point into schema compilation, and the defaults of `strict_mode`, `any_order` and whitespace.
2. How does a compiled grammar become per-sequence matcher state?
3. Where is the valid-next-token mask produced, and where is it applied to logits?
4. Where does the sampled token advance the matcher, what happens if it is not accepted, and how is termination detected?
5. List what you did not execute or verify.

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
