# Lab Report — Module 14, LAB D: Upgrade and Recovery Release Gate

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts (answer inside the sections below)

- Before running: for each of D1-D5 (names only) state the recovery mistake you expect could exist, and predict whether targeted and generic injection find it. Fix the oracle (`EXPECTED` effects) and the budget before you look at results.
- Compatibility matrix: history x candidate, with first divergent position and projected length. Which routing plan do you ship?
- Canary, rollback and routing plan: entry and exit criteria, what happens to runs started on the new version if you roll back, when old workers and histories may be retired.
- Crash coverage: boundaries, trials per boundary, failures per boundary, and the denominator for every rate. What did the boundary list not cover (timing, downtime, two crashes)?
- Where the hypothesis depends on assumptions: how do window width and the downtime mix change the answer?
- Incident 14.1: which of its symptoms can your gate and injection reproduce, and which not?

### Source trace (README §09 Required Artifact)

Temporal Python SDK, commit `eb642b14947bd8bcdf8816cffb6a63869803f5c6`. Record file
paths and line numbers that you read yourself at that commit.

1. Where are `start_activity` / `execute_activity`, and which parameters set timeouts, retry policy and activity identity?
2. Where does the helper hand off to the runtime (`_Runtime.current().workflow_start_activity`), and how far past that call did you follow it?
3. What do `Replayer.replay_workflow` / `replay_workflows` accept, and what does `raise_on_replay_failure` change?
4. How is a replay failure detected and surfaced (`_workflow_replay_iterator`, the eviction hook, `WorkflowReplayResult.replay_failure`)?
5. List what you did not execute or verify: server and bridge behaviour, real crash recovery, any external-effect guarantee.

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
