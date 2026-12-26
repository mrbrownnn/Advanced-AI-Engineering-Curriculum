# LAB D — Source-Trace Answer Key

Open only after submitting the trace.

This key contains only what the module README records from its static inspection of
`volcengine/verl` at `fbb4b3a8bf636f290c9c59fc346f756849e9c241` (verified 2026-10-12). The
source was not read again for this key. Items marked **verify** are not in the README: grade
them against the learner's quote at the pinned commit.

## Trace

1. Order in `RayPPOTrainer.fit`: `async_rollout_manager.generate_sequences`, then
   `checkpoint_manager.sleep_replicas()`; reward extraction (`extract_reward`), with an
   optional colocated reward model; old log-probs (bypass or recompute); optional reference
   and critic forward passes; optional `apply_kl_penalty`; rollout correction;
   `compute_advantage`; optional `_update_critic`; `_update_actor`;
   `checkpoint_manager.update_weights(global_steps)`. Timers (`marked_timer`): `gen`,
   `reward`, `old_log_prob`, `adv`, `update_actor`. Replicas sleep right after generation
   and receive weights at the end of the step. Exact placement of each timer: **verify**.
2. Bypass (`bypass_mode`, default false): `apply_bypass_mode` reuses the rollout log-probs as
   `old_log_probs`. Otherwise `_compute_old_log_prob` runs a trainer forward pass. The exact
   condition in the code: **verify**.
3. `delta = r_t + gamma*nextvalues - values_t`, `lastgaelam = delta + gamma*lam*lastgaelam`, in
   reversed time. Masked positions are skipped. Advantages are then whitened over the response
   mask with `masked_whiten`. Its std convention and epsilon: **verify**. Lab A assumes sample
   std and 1e-8, so a difference here is a finding, not an error by the learner.
4. Token rewards are summed to one score per response, and groups are formed by prompt index. Mean
   and `torch.std` per group (sample std); mean 0 and std 1 for a single-sample group. Returns
   `(score - mean)/(std + epsilon)` with `epsilon=1e-6`. With `norm_adv_by_std_in_grpo` false
   it returns `score - mean` (documented as Dr. GRPO). The scalar is broadcast to every
   response token.
5. `ratio = exp(clamp(log_prob - old_log_prob, -20, 20))`; separate `clip_ratio_low` and
   `clip_ratio_high`; dual clip `clip_ratio_c` (default 3.0) when the advantage is negative.
6. `token-mean` (the actor default), `token-sum`, `seq-mean-token-sum`,
   `seq-mean-token-sum-norm` (divided by a constant horizon), `seq-mean-token-mean`. Treatment
   of a response without valid tokens: **verify**. Lab A leaves it out of the sequence count.
7. `apply_kl_penalty` subtracts beta times KL from token rewards when `use_kl_in_reward` is true
   (default false), so KL passes through the advantage estimator. `use_kl_loss` (default
   false, coefficient 0.001) adds KL to the loss and does not touch the advantage.
8. In decoupled mode, after `old_log_probs` was recomputed and before the advantage.
   `log_ratio = old_log_prob - rollout_log_prob`.
9. Token level: `exp(clamp(log_ratio, -20, 20))`. Sequence level: one weight `exp(sum log_ratio)`
   broadcast over the tokens. A single threshold truncates with
   `clamp(max=rollout_is_threshold)` (TIS). A `lower_upper` threshold sets weights outside the
   band to zero (IcePop). Weights are detached, and ESS metrics are logged. Whether the sum in
   the sequence weight is clamped: **verify**.
10. They arrive as `rollout_is_weights`. `ppo_loss` passes them to `compute_policy_loss_vanilla`,
    which multiplies the per-token losses before aggregation.
11. `rollout_is: null` (off), `rollout_is_threshold: 2.0`, `bypass_mode: false`. An untouched run
    applies no importance correction. The threshold is set but unused.
12. The maximum *proportion* of stale samples (default 0.1): 0 is synchronous, about 1 is
    one-step-off-policy. AReaL's eta is a maximum version *lag*. The units differ. Companions:
    `trigger_parameter_sync_step` 4, `partial_rollout` True.
13. Decoupled: importance weight = old / rollout, PPO ratio = current / old. Bypass: no separate
    weight, PPO ratio = current / rollout.
14. Must include at least: rollout-engine weight update internals, the fully-async rollouter and
    trainer, the one-step-off-policy and separation trainers.

The symptom in the README of this lab: a nonzero clip fraction on the first minibatch is
expected in bypass mode. In decoupled mode it means that `old_log_probs` did not come from
the parameters that start the update.

## Optional CPU part (`run_mismatch.py`: 64 responses x 64 tokens, 3 seeds, zero staleness)

There is no planted code bug in this lab.

| Sampler, trainer | k3 (nats/token) | Mean abs. log-ratio | s.d. of sequence log-weight, 32 / 64 tokens | ESS/B | ESS/B at C = 1.05 |
|---|---|---|---|---|---|
| bf16, fp32 | 1.3e-4 | 1.2e-2 | 0.090 / 0.128 | 0.984 | 0.992 |
| fp16, fp32 | 1.9e-6 | 1.4e-3 | 0.011 / 0.015 | 0.9998 | 0.9998 |
| bf16, bf16 | 1.6e-7 | 1.2e-5 | 0.002 / 0.004 | 1.000 | 1.000 |
| fp32, fp32 | 3e-14 | 7e-8 | 0.000 / 0.000 | 1.000 | 1.000 |

bf16 sampler, fp32 trainer, by trainer probability:

| Bin | below 0.01 | 0.01-0.03 | 0.03-0.1 | 0.1-0.3 | above 0.3 |
|---|---|---|---|---|---|
| Mean abs. log-ratio | 0.0167 | 0.0153 | 0.0151 | 0.0136 | 0.0073 |
| k3 | 2.3e-4 | 1.9e-4 | 1.8e-4 | 1.5e-4 | 5.0e-5 |

**CLM-040 in this toy:**

- *Mismatch concentrates in low-probability tokens: weak support.* The lowest bin has 2.3 times
  the mean absolute log-ratio of the highest. Below probability 0.3 it is nearly flat. The
  falsifier (flat across bins) is not met, but "concentrates" is too strong for these numbers.
- *Truncation raises ESS: held at C = 1.05 (43% of the weights cut), and had nothing to do at
  C of 1.5 or more.* The weights are already close to 1. The default threshold 2.0 would never act here.
- *Matched precision reduces the mismatch: held.* This was to be expected, since both sides share
  one implementation. bf16 against bf16 is still not zero, because token-by-token and
  whole-sequence passes round differently.

**Other expected findings**

- The s.d. of the sequence log-weight grows by 1.42 from 32 to 64 tokens, close to sqrt(2), as
  Lesson 27.6 predicts for independent noise. The size is 0.0160 per token (0.128 / 8).
- The spec asks for a nonzero first-minibatch clip fraction in bypass mode. At eps 0.2 it is 0
  here, because no token's ratio moves by 20%. At eps 0.02 it is 0.19. In decoupled mode it is 0 by
  definition. A zero clip fraction in bypass mode does not prove that the mismatch is zero.
- k1 for the bf16 sampler came out negative (-7.9e-5). A sampled average of k1 can be negative
  although the KL cannot. k3 is the safer estimate at this size.

Not run: any inference engine, any trained model, and any GPU.
