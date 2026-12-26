# Lab Report — Module 26, LAB D: Source Trace and Restart Economics

> Fill sections 1–2 and **commit before running any experiment**. The git log is
> your evidence that the prediction came first. Do not edit sections 1–2 after
> running; record disagreements in section 5.

## Lab-specific prompts and source questions

**Restart economics (answer inside the sections below)**

- Section 1: with a 15 s stall, an MTBF of 8 h, and a restart of 600 s, predict the best interval and the waste. Then predict the waste of a copied 20-minute interval when an upload takes 45 minutes.
- Section 1: which arm do you expect to win under bursty failures?
- Section 2: your falsifier for "fitted beats copied", as a difference in waste. How small a difference would not change your decision?
- Section 4: waste, queue depth, and age of the restore point for each arm. Give paired intervals.
- Section 5: the copied interval with an open queue and with one snapshot in flight. Which part of the gain comes from the fitted interval, and which from the bounded queue?
- Section 6: the planted bug: the fault that exposes it, what the manifest contained, the cause in one sentence, and what would have happened to training after the restore.
- Section 7: a checkpoint policy with interval, queue limit, completion check, alarm on checkpoint age, and drill schedule.
- Section 8: which assumptions of the formula does your failure log violate?

**Source trace (answer in section 4; give file, symbol, line range, and a short quote)**

PyTorch at `38cca96300da024842405ecefa081e4761254922`:

1. `fully_shard`: what does it install on the module? Which state of a parameter group exists between two steps?
2. `FSDPParamGroup.pre_forward`, `post_forward`, `pre_backward`, `post_backward`: for each, does it call `unshard` or `reshard`, and under which condition? Which one can be skipped?
3. `foreach_all_gather` and `foreach_reduce`: which collective does each issue, and when? In which case does a second collective follow the reduce-scatter?
4. Map each alloc and free of the Lab A trace to one of these symbols. Which event of your trace has no counterpart, or the reverse?
5. `async_save` and `AsyncSaveResponse`: which two futures come back, and what has happened when each one resolves? Which one matches `UploadQueue.restore_point`?
6. After the later future resolves, which checks of your `newest_restorable` are still missing?

Transformer Engine at `ef2bf753080c088aa3fb3f1adb3d49713272c67a`:

7. `DelayedScaling`: which fields set the history length and the selection rule, and what are the defaults?
8. `amax_and_scale_update_impl::kernel`: in which order are the amax history and the scale updated? Compare it with your `DelayedScale` in Lab C.
9. `Float8CurrentScaling`, `MXFP8BlockScaling`, `Float8BlockScaling`, `NVFP4BlockScaling`: for each, how many values share a scale, and what else does the recipe fix?
10. `kTileDim` in `fp8_block_scaling.cu`: what is its value, and what does that constrain?
11. For every recipe above, name one thing the configuration does not tell you.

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
