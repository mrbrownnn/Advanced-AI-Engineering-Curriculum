# Lab Report — Module 27, LAB D: Source Trace and Log-Probability Mismatch

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Source-trace questions (answer in sections 4-7)

Pin: `volcengine/verl` at `fbb4b3a8bf636f290c9c59fc346f756849e9c241`. For every answer give
file, symbol, line range, and a short quote. Mark anything you did not read `TODO_VERIFY`.
Say which parts you read and which you ran.

1. `RayPPOTrainer.fit` (`verl/trainer/ppo/ray_trainer.py`): list the stages of one
   synchronous step in order, with the timer name of each timed stage. When are the rollout
   replicas put to sleep, and when do they get new weights?
2. Which condition selects `apply_bypass_mode` or `_compute_old_log_prob`? In each case,
   which tensor becomes `old_log_probs`?
3. `compute_gae_advantage_return` (`verl/trainer/ppo/core_algos.py`): write the recursion.
   What happens on a masked position? What is applied to the advantages before they are
   returned? Compare with your Lab A `gae` and `whiten`, including the std convention and the
   epsilon inside `masked_whiten`.
4. `compute_grpo_outcome_advantage`: how are token rewards turned into scores, how are groups
   formed, which std convention is used, and what happens with a single-sample group? What
   does `norm_adv_by_std_in_grpo` change?
5. `compute_policy_loss_vanilla`: write the ratio, the two clip bounds, and the condition for
   the dual clip. Does your Lab A `clipped_loss` agree on all of them?
6. `agg_loss`: which modes exist and which is the actor's default? How does each treat a
   response with no valid tokens?
7. `apply_kl_penalty` and `use_kl_loss`: where does KL enter in each case, what are the
   defaults, and where does each path meet the advantage?
8. `compute_rollout_correction_and_add_to_batch`, then
   `compute_rollout_correction_and_rejection_mask`: when is it called in `fit`, and which two
   tensors form `log_ratio`?
9. `compute_rollout_correction_weights`: how do token-level and sequence-level weights
   differ? How do a single threshold and a `lower_upper` threshold act? Do gradients flow
   through the weights?
10. Follow the weights into `verl/workers/utils/losses.py::ppo_loss`. Under which name do they
    arrive, and are they applied before or after aggregation?
11. `verl/trainer/config/algorithm/rollout_correction.yaml`: list the defaults. What does a run
    with untouched defaults correct?
12. `staleness_threshold` in
    `verl/experimental/fully_async_policy/config/fully_async_ppo_trainer.yaml`: what does it
    measure? Why can you not copy AReaL's eta into it?
13. Draw the three policies (rollout, old, current) and mark which tensor pair forms the
    importance weight and which forms the PPO ratio, in decoupled and in bypass mode.
14. List the paths you did not trace.
15. Optional CPU part: the table of mismatch by probability bin, ESS/B with and without
    truncation, and first-minibatch clip fraction in both modes. Which part of CLM-040 did your
    numbers support, and which did they not?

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
