# LAB D — Instructor / BREAK Key

Open only after submitting the lab report. The job, the storage, and the failures are simulated.
The restore drill uses real files and a real (tiny) optimization.

## Planted bug

`starter/bugged_store.py` hashes the bytes that it reads back from the disk after the write. If the
write itself stored a wrong byte, the manifest records the hash of the wrong data, and every later
check agrees with it. Fix: hash the bytes in memory, before the write.

Why it hides: round trips pass, a kill at any point is still caught (there is no manifest, or it is
cut short), and damage *after* the save is still caught. Shortest route: set `flip_at = 0`, save,
and compare the hash in the manifest with the hash of the array in memory. In the drill the
unrepaired store restores step 30 with a weight that is off by 3.86 (it was halved), and the run ends 5.00 away from
the uninterrupted run (largest element). With the fix it restores step 20 and ends in the same state, bit for bit.

## Reference results (24 simulated 30-day jobs per cell, true MTBF 8 h, stall 15 s)

Waste as a share of elapsed time. "Difference" is paired, minus the fitted arm, with a 95% interval.

| Failures, upload | Fitted, 1 in flight | Copied 20 min, open queue | Copied 20 min, 1 in flight | Copied 4 h |
|---|---|---|---|---|
| independent, 5 min | 0.0619 (16 min) | 0.0631 | 0.0631, +0.0012 [+0.0005, +0.0018] | 0.247 |
| independent, 45 min | 0.1587 (50 min) | 0.596 | 0.1550, -0.0037 [-0.0053, -0.0021] | 0.307 |
| bursty, 5 min | 0.0563 (14 min) | 0.0552 | 0.0552, -0.0011 [-0.0018, -0.0004] | 0.118 |
| bursty, 45 min | 0.0958 (50 min) | 0.572 | 0.0939, -0.0019 [-0.0029, -0.0009] | 0.138 |

**Hypothesis: held only against bad copies.**

- The fitted, bounded policy beats a copied 4-hour interval, a copied 5-minute interval on fast
  storage, and every open queue on slow storage.
- It does not beat a copied 20 minutes in general. On fast storage the gain is 0.1 points, because
  the waste curve is flat near its minimum. Under bursts the copied interval wins by 0.1 points.
- On slow storage the **bounded queue does the work**, not the fitted interval. With one snapshot
  in flight, 5 and 20 minutes are both slightly better than the fitted 50 minutes: a refused
  snapshot is retaken as soon as there is room, so uploads run back to back. The 10% margin in
  `choose_interval` only adds idle storage time.
- The open queue fails because the restore point ages: it is 253 minutes old at a crash, with up to
  70 snapshots waiting. Snapshots in flight are assumed to cost 0.5% speed each. Without that
  cost the waste is still 0.595, so the slowdown is not the reason.
- "Staging-only success permits false durability": held. In the slow cells with a 20-minute
  interval and independent failures, a staged snapshot was newer than the restore point at 2003
  of 2083 crashes. This is also true with a bounded queue. The queue limits the damage, and only the
  completion check tells the truth.
- With 10% failed uploads the fitted arm goes from 0.1587 to 0.1671.

Bursts: gap variation 2.76 against 1.01 for independent failures. The MTBF fitted from the bursty
log is 6.82 h, although the true mean is 8 h: 211 failures in groups are few independent events.
For independent failures the fit is 8.14 h. Best interval in the sweep: 15 minutes (independent)
and 20 minutes (bursty). A burst hits when little new work exists, so a longer interval costs less.

Formula check: at 15 s, 8.14 h and 600 s the best interval is 16 minutes. The first-order waste is
0.0525 per useful time, or 0.050 of elapsed time. The simulation shows 0.062, mostly because it also counts the
work done during the 5-minute upload, which the formula leaves out.

## Drill (repaired store)

| Fault in the third checkpoint | Restored | Steps lost | Same final state |
|---|---|---|---|
| none | 30 | 0 | yes |
| killed after staging, before upload | 20 | 10 | yes |
| killed in the 2nd write | 20 | 10 | yes |
| killed in the manifest | 20 | 10 | yes |
| one byte flipped | 20 | 10 | yes |

The falsifier did not trigger: no non-restorable snapshot was selected. With the unrepaired store it does.

## Source trace key

Limited to what README §04-§05 and the claims it cites (CLM numbers, in
`research-registry/26-distributed-low-precision-training.yaml`) support. This key gives no line numbers.
A learner's quote at the pinned commit takes priority over this text.

1. It installs sharded state and module hooks around parameter groups. Between steps the group is sharded: parameters,
   gradients, and optimizer state, with parameters as per-parameter DTensors (CLM-004).
2. Before forward: unshard (grouped all-gather). After forward: reshard, which is optional. Before
   backward: unshard again. After backward: reshard and reduce-scatter the gradients (Lesson 26.1, CLM-004).
   The exact conditions: verify at the pinned commit.
3. `foreach_all_gather` all-gathers the group's parameters, and `foreach_reduce` reduce-scatters its
   gradients. With HSDP an all-reduce follows the reduce-scatter (CLM-004).
4. `gather` alloc = `unshard`, its free = `reshard`; `gradient` free = the end of `foreach_reduce`. The
   optional reshard after forward is a difference: Lab A always frees. Prefetch, streams, and buffer
   reuse: verify at the pinned commit.
5. `staging_completion` and `upload_completion`. The first means that the state was copied to staging
   storage (CPU memory by default). The second means that the upload finished (CLM-028). Only the
   second matches `restore_point`.
6. The README asks for verification after the upload: hash or manifest, and a restore check. Whether
   the library does any of this itself: verify at the pinned commit.
7. The history has a default length of 1024, and the default selection is the maximum (CLM-019). Field
   names: verify at the pinned commit.
8. The scale comes from amax values of earlier iterations (CLM-019). The order inside the kernel: verify
   at the pinned commit.
9. Current: one scale per tensor, from current data. MXFP8: 32 values share a power-of-two E8M0 scale.
   Block scaling: configurable 1D or 2D blocks. NVFP4: two-level scaling with 16-value blocks, 2D weight
   blocks, stochastic gradient rounding, and Hadamard transforms (CLM-019).
10. 128: the kernels work on 128 x 128 tiles (CLM-019). The effect on supported block shapes: verify at the
   pinned commit.
11. Any of: hardware support, accuracy, operator coverage, convergence. The README states that
    configuration presence proves none of them.
