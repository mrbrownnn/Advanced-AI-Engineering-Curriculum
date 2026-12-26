# Lab Report — Module 23, LAB F: Startup Phases, Idle Policy, and Sharing Boundaries

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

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

## F PHASE LEDGER AND DECISION

| Profile | Ready (s) | First token (s) | Critical path | Best phase to shorten | Provenance |
|---|---|---|---|---|---|

| Gap shape | Harm | Gate | Best warm/zero | Best with sleep | What flips it |
|---|---|---|---|---|---|

## F SHARING MATRIX

| Mode | Memory isolation | Fault domain | Metric attribution | Model + KV fit evidence |
|---|---|---|---|---|

## F SLEEP/WAKE PLAN AND SOURCE NOTES

State the guarded drain, sleep, wake and ready plan, including who may call the endpoints.
From the vLLM pin `feb4cb019f445b2b3cd2bd0ba0f258610100910e` only
(`docs/features/sleep_mode.md`, `vllm/device_allocator/cumem.py::CuMemAllocator.sleep` and
`wake_up`): what does each sleep level keep, and what can it not restore? From the Knative
pin `c5e9503ca03323ba34a18715078148db31193634`,
`pkg/reconciler/autoscaling/kpa/scaler.go::handleScaleToZero`: which gates must pass before
scale to zero? Say why this is not a fixed idle timer. Static reading only.

Include an explicit keep-warm alternative.
