# LAB C — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug in this lab.

## Memory and time (reference run, T = 125, d = 48, batch 1, V = 512, fp32)

| U | Dense: logits / peak | Tiled, 5 frames: peak | Pruned, s = 5: peak | Step ms, dense / tiled / pruned |
|---|---|---|---|---|
| 20 | 5.38 / 22.0 MB | 1.03 MB | 5.93 MB | 7 / 11 / 10 |
| 60 | 15.6 / 63.9 MB | 2.76 MB | 6.31 MB | 13 / 24 / 15 |
| 120 | 31.0 / 126.8 MB | 5.36 MB | 6.99 MB | 30 / 36 / 20 |

Times vary by machine and run. Peak memory does not.

**Hypothesis, memory part: held.** The multiple is the number to report.

- Dense peak grows 5.76 times from U = 20 to 120, exactly (121 / 21). It is also linear in B and V.
- The peak is **4.09 times** B T (U + 1) V b. This meter does not count the
  allocator at all, so that is not overhead. Logits, normalised log-probabilities and their gradients are all V wide. Size a job from
  the measured multiplier, not from the logits.
- Pruned peak grows 1.18 times. The rest comes from tensors of size T (U + 1), which have no V.
- The tiled peak is still linear in U (5.2 times), but with a constant about 24 times smaller than dense. It costs time instead: about 1.2 to 1.8 times the dense step here.
- Pruning is slower than dense at U = 20, because it runs the lattice twice, and faster at U = 120.

A trap in `tiled_lattice`: `lp[..., blank]` is a view and keeps the whole V-wide tensor alive. Checkpointing then
saves only a factor of 4 (32.3 MB at U = 120 instead of 5.4 MB), and the numbers are still right. Only the memory
test sees it. A clone or `gather` fixes it.

Bucketing (512 synthetic lengths, batch 16): padded / useful bytes 2.58 in random order, 1.30 sorted by T,
1.29 sorted by T U. The largest batch does not shrink (1.25 to 1.27 GB): sorting saves average memory, not the peak.

## Pruned training (400 steps, 100 dev utterances)

| | Seed 0, TER | Seed 1, TER | `--stack 3`, TER |
|---|---|---|---|
| s_range 1 | ValueError | ValueError | ValueError |
| s_range 2 | 0.161 [0.133, 0.190] | 0.161 | ValueError (6 frames, 7 tokens) |
| s_range 3 | 0.161 [0.133, 0.189] | 0.165 | 0.355 |
| s_range 5 | 0.175 [0.148, 0.203] | 0.160 | 0.384 |
| dense | 0.164 [0.138, 0.191] | 0.172 | 0.382 |

**Hypothesis, `s_range` part: did not hold as stated.** No legal `s_range` was worse than dense beyond the
intervals. Small values do not degrade slowly here; they stop working.

- Windows that share a position can climb s - 1 labels per frame, so a path needs (T - 1)(s - 1) >= U + 1 - s.
  With s = 1 no token can ever be emitted. With s = 2 at most one token fits in a frame, which is enough when
  every token lasts at least one frame, and fails when three frames are joined into one.
- Early in training the windows of s = 2 keep only 65% of the occupancy, because the simple loss does not know
  the alignment yet; at the end they keep 99.8%. This run survives that phase. A harder task may not, which
  is a reason for the warm-up scales in Lesson 5.4.
- The dense loss of the s = 2 model is 3.92 while its own windowed loss is 4.17. A pruned loss is an upper
  bound on the dense loss, so loss curves with different `s_range` cannot be compared directly.
- This reference raises an error. Lesson 5.4 says that the k2 code warns and raises the range instead. If a
  recipe hides that warning, "s_range 1" in a config is not what was trained.

## Blank swap

Trained with blank as the last class and decoded the same way: TER 0.17, output length 0.88 of the reference.
Decoded with blank at index 0: TER 18.0, output length 18.9 of the reference. The decoder never sees its
"blank" win, so it emits until the limit of 5 symbols per frame. Without such a limit it would not stop.
