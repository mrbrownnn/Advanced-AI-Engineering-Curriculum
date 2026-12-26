# Lab Report — Module 18, LAB D: Authority Gateway, Egress Proxy, and Budget Ledger

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## 1 PREDICTION (commit before running)

- **Claim under test** (atomic; population, boundary, estimand; label O/D/H):
- **Predicted result** (quantitative, with units and direction):
- **Why** (mechanism you expect):
- **Falsifier** (the observation that would prove the prediction wrong):
- **Confidence** (0–100%):

Lab prompts:

- Unauthorized lookups plus connections in E1-E5: under your proxy, and under strip-query-only.
- At matched benign utility, which removes more adaptive attack success: the gateway or a second detector? On which path does the gateway do worst?
- Ten restarted episodes: committed cost with an episode-only key and with a principal key.

## 2 DESIGN

- Independent variables:
- Dependent variables:
- Controlled variables:
- Experimental unit and `n` (what was independently assigned?):
- Confounders and mitigation:
- Practical threshold (smallest effect that changes a decision):

Lab prompts:

- Variables: gateway, detector, egress configuration, ledger key, attended or unattended, memory partition. State attacker budget.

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

Lab prompts:

- E1-E7/C0/C1 table from resolver and listener logs.
- Attack success by path, benign utility, confirmations, audit completeness.
- Ledger trace, the server bill beside the committed total, C_max.
- Extension: dispatched calls outside capability, refused manifest changes, victim outcomes with and without partition.

## 5 PREDICTION vs OBSERVATION

| Prediction | Observed | Gap | Explanation of gap |
|---|---|---|---|

Was the falsifier triggered? What did you learn that you did not expect?

## 6 BREAK

What you broke, what the system did, which invariant/test caught it (or why
nothing did).

Lab prompts:

- The planted bug: what you measured, the two numbers that disagreed, your fix.

## 7 EXPLAIN / IMPROVE / FALSIFY

Competing explanations, the discriminating measurement, the change you made,
and the same-boundary remeasurement.

## 8 LIMITATIONS & TRANSFER

What this result does **not** support. Under which workload would the
conclusion change?

Lab prompts:

- The residual risk at allowed destinations (E7) and for in-scope actions. Which assumption would a real attacker break first?
