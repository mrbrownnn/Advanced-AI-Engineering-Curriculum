# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug; the learner breaks a
correct version. The planted bug of this module is in Lab B.

## BREAK 1: frames that do not fit

| F | 48 | 49 | 50 | 51 | 52 | 53 |
|---|---|---|---|---|---|---|
| frames lost by a silent floor, ct = 4 | 3 | 0 | 1 | 2 | 3 | 0 |

At 8 fps, 3 frames are 0.375 s cut from the end. The usual wrong request is `fps * seconds`,
for example 48, which is the worst case.

## BREAK 2: reshape instead of an axis swap

Impulse at frame 0, position 2, with T = 3 and S = 5:

    reshape(S, T, d)        correct
    1 1 1 0 0               0 0 1 0 0
    0 0 0 0 0               0 0 1 0 0
    0 0 0 0 0               0 0 1 0 0

The wrong version mixes T neighbouring tokens inside one frame and nothing crosses time. Its
shape is right and it costs the same, so no timing or shape test can see it.

## BREAK 3 and `run_motion.py` (tiny trained models, two seeds)

Payload bit error on new clips. Guessing gives 0.5.

| Motion | full, full | space, time | time, space |
|---|---|---|---|
| still | 0, 0 | 0, 0 | 0, 0 |
| same shift | 0, 0.0002 | 0, 0 | 0, 0 |
| independent | 0.0001, 0 | 0.347, 0.346 | 0.006, 0.003 |

- Two factored layers reach every token in both orders (the test shows it). Reach is not enough.
- Space then time fails on independent motion. In the first hop, a token of frame 0 must choose
  what to gather, but it does not know which object will arrive at its position later. In the second
  hop, the last frame can only read its own position. It would need all payloads squeezed into
  one token.
- Time then space works. The first hop copies frame 0 to the last frame, position by position.
  The second hop can then match keys inside one frame.
- A shared shift is easy for every order, although the objects move. The displacement is always
  the same, so the model learns it from positions. Here the hard case is motion that cannot be
  predicted, not motion that is large.
- This is a matching task with two layers. Deep factored models alternate the hops many times,
  so it does not show that a real factored model fails.

## Scaling (one run on a shared laptop CPU, torch, one thread, d = 64, T = 2 to 16)

| S | Pattern | Measured exponent of T | Last doubling | Entry formula |
|---|---|---|---|---|
| 16 | full | 1.22 | 1.82 | 2.00 |
| 16 | factored | 0.74 | 1.01 | 1.28 |
| 64 | full | 1.84 | 2.00 | 2.00 |
| 64 | factored | 0.90 | 1.06 | 1.09 |
| 256 | full | 2.00 | 1.91 | 2.00 |
| 256 | factored | 1.03 | 0.77 | 1.03 |

**Hypothesis: held at S = 256 and failed at S = 16**, as its condition about overhead allows.
Other programs were running, so single doublings are noisy: another run gave 1.55 instead of
0.77 in the last row. Use the fit over all sizes and repeat the run. "Close to T" is itself an
approximation: the temporal layer adds S * T^2, which gives 1.28 at S = 16.

Peak memory growth for one full-attention call at N = 4,096: 137 MB with stored scores and 2 MB with
the fused kernel. One float32 score matrix is 67 MB, and the stored version holds two (scores and
softmax). The entry count therefore predicts time in both cases, but memory only in the first.

## Budget (arithmetic, plus an assumed 400 TFLOP/s)

- Crossover at 19,376 tokens. At 480x720 and in whole seconds, attention is first larger than the
  linear term at 7 s (8 fps), 4 s (16 fps) and 3 s (24 fps).
- 49 frames: 84 s with full attention, 47 s factored. 161 frames: 534 s and 148 s.
- 4 GPUs with 0.02 s of communication per layer take 105 s, slower than one GPU at 84 s. With 0.002 s
  they take 29 s. For 4 GPUs the break-even is 83.6 * (3/4) / (100 * 42) = 0.015 s per layer.
