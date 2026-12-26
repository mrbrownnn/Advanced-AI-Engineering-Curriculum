# LAB D — Source Trace and Log-Probability Mismatch

**Hardware**: TRACE (with an optional CPU part)
**Effort**: 2h source trace (counted under `source_trace`) + 3.5h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lessons 27.5-27.6) and the
Required Artifact in README §09.

## Situation

A run logs a nonzero clip fraction on the first minibatch of every batch. Nothing has been
updated yet, so the ratio should be 1. To explain it you must know which policy produced each
log-probability. You will follow that tensor through a real trainer. Then, if you wish, you
will measure the mismatch that number formats alone can create.

## Pin

`volcengine/verl` at commit `fbb4b3a8bf636f290c9c59fc346f756849e9c241`. Read raw files at that
commit, for example
`https://raw.githubusercontent.com/volcengine/verl/fbb4b3a8bf636f290c9c59fc346f756849e9c241/verl/trainer/ppo/ray_trainer.py`.

| File | Symbols |
|---|---|
| `verl/trainer/ppo/ray_trainer.py` | `RayPPOTrainer.fit`, `RayPPOTrainer._compute_old_log_prob`, `RayPPOTrainer._update_actor`, `apply_kl_penalty`, `compute_advantage` |
| `verl/trainer/ppo/core_algos.py` | `compute_gae_advantage_return`, `compute_grpo_outcome_advantage`, `agg_loss`, `compute_policy_loss_vanilla` |
| `verl/trainer/ppo/rollout_corr_helper.py` | `compute_rollout_correction_and_add_to_batch`, `compute_rollout_correction_and_rejection_mask`, `compute_rollout_correction_weights`, `compute_is_metrics`, `apply_bypass_mode` |
| `verl/workers/utils/losses.py` | `ppo_loss` |

Configs: `verl/trainer/config/actor/actor.yaml`, `verl/trainer/config/ppo_trainer.yaml`,
`verl/trainer/config/algorithm/rollout_correction.yaml`,
`verl/experimental/fully_async_policy/config/fully_async_ppo_trainer.yaml`.

Out of scope: the inside of the rollout engine's weight update, the fully-async trainer
code, and the one-step-off-policy and separation trainers.

## PREDICT gate

Commit `report.md` sections 1-2 first. Predict which tensor is `old_log_probs` in each mode,
and in which probability range the mismatch is largest.

## Required: the trace

Answer the questions in `report.md` with file, symbol, line range, and a quote. Static
reading is enough. Anything you did not read or run is `TODO_VERIFY`.

## Optional: measure a mismatch on a CPU

1. Write `starter/correction.py`: importance weights per token and per response, ESS,
   mismatch KL overall and by probability bin, and the first-minibatch clip fraction.
2. Run the experiment. It samples from a tiny random transformer in one number format and
   recomputes the log-probabilities in another.

The provided `toy_lm.py` is untrained and synthetic. The rounding errors are real, but
their size belongs to this model. Both sides run the same code, so differences between two
engines' kernels are missing. This is not a measurement of any inference engine.

```bash
cd 27-rl-post-training-systems/labs/lab-d-verl-trace-mismatch
python -m pytest tests -q
python experiments/run_mismatch.py
```

BREAK: compare the clip fraction in decoupled and bypass mode at eps 0.2 and 0.02. Then
compare the spread of sequence weights at half and full length with the square-root rule of
Lesson 27.6.

## Coverage of the spec

| §06 item | Here | Left for you |
|---|---|---|
| Pinned trace | questions | the reading |
| Mismatch KL, bins, IS weights, TIS, ESS, bypass clip | CPU toy, three number formats | a small real model sampled by an inference engine in bf16 and rescored by a trainer in fp32 and bf16 (COLAB-GPU in the spec; no notebook is provided) |

## Submit

`report.md`. With the optional part, also your `starter/` and the `results/` directory you cite.
The answer key is in `labs-solutions/` (open it only after submitting).
