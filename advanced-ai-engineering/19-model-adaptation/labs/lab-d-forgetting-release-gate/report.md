# Lab Report — Module 19, LAB D: Forgetting and the Release Gate

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Section 1: order the five settings by target gain and by loss on the general suite. Then predict in how many of them the safety decision differs between the three training seeds.
- Section 2: copy the margins and suite sizes. With your `items_needed`, is each suite large enough for its margin at the discordance you expect?
- Section 4: the per-run gate table with b, c, estimate, and interval for all four suites, plus the aggregate decision per setting.
- Section 4: KL to base next to target gain. Does KL tell you which runs forgot?
- Section 5: is "higher capacity regresses more" true at every step of your ordering? Compare settings that both learned the target.
- Section 6: the stress test, labelled as exploratory. Where did it stop, and what may you conclude from that?
- Section 7: IMPROVE: change replay, rank, or learning rate and re-gate with new training seeds. If you chose the change after seeing these suites, what does that do to your next gate result?
- Section 7: a run with a general estimate inside the margin and a lower bound outside it. What would you do: ship, retrain, or enlarge the suite? Compute the size.
- Section 8: write the non-claims of your gate. For Incident 19.1, name two changes of that refresh that this gate alone could not tell apart.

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
