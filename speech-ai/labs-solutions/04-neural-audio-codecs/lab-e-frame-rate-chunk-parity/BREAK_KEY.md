# LAB E — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`starter/bugged_stream.py` keeps the filter history from the current call only
(`self._last_frames(x, CAUSAL - 1)`). When a call brings fewer than 4 frames, the older
frames are lost and zeros take their place. The history must come from the kept frames plus
the new ones: `self.history = joined[-(CAUSAL - 1):]`.

| Frames per call | 1 | 2 | 3 | 4, 5, 10, 20 |
|---|---|---|---|---|
| Relative error against one call | 0.763 | 0.510 | 0.196 | 0 |
| First wrong output frame | 1 | 3 | 5 | none |

The smoke test uses 20 frames per call, where the bug cannot appear. A low-latency service
delivers one frame per call, the worst case. The output has the right length and level,
nothing crashes, and a full reset does not help. Shortest route: decode the same frames in
several call sizes. The threshold, 4, is the length of the causal filter's history.

## Crops (toy codec, mean of 2 seeds; the recogniser makes 0.171 errors on original mel)

| Rate | Crop | Token frames | Kernel | RMSE, whole file | Phone error |
|---|---|---|---|---|---|
| 50 Hz | 0.38 s | 19 | 7 | 3.10 dB | .303 |
| 12.5 Hz | 0.38 s | 4 | 7 | 3.06 dB | .199 |
| 6.25 Hz | 0.38 s | 2 | 7 | **3.73 dB** | **.298** |
| 12.5 Hz | 1.52 s | 19 | 7 | 2.35 dB | .183 |
| 6.25 Hz | 3.04 s | 19 | 7 | 2.74 dB | .218 |
| 12.5 / 6.25 Hz | 0.38 s | 4 / 2 | 1 | 2.44 / 2.59 dB | .200 / .199 |
| 12.5 / 6.25 Hz | matched | 19 | 1 | 2.46 / 2.63 dB | .203 / .210 |

- **Hypothesis: held from 12.5 to 6.25 Hz.** With the fixed crop the error rises by 0.67 dB and
  the phone error by 0.10. With matched context it rises by 0.39 dB and 0.035. The largest
  seed range is 0.16 dB.
- **Across all three rates it did not hold as stated.** 50 Hz is not the best rate here. At equal
  bitrate this encoder codes longer blocks more efficiently, and speech-like tones change slowly.
- **Mechanism.** The kernel spans 3 frames on each side. A 2-frame crop shows it only zero padding
  at most positions, so those weights stay near their random start. On whole files they
  receive real frames. That is why the 6.25 Hz codec looks fine on a training-length crop
  (2.86 dB) and bad on a whole file (3.73 dB). With kernel 1 the crop length no longer matters.
- The setup contains the mechanism by design (a decoder with context, zero padding). It shows that the
  artifact is possible and how to detect it, not how large it is in a real codec. It does not show
  that 6.25 Hz is good enough.

## Chunk parity (six 30 s files, 50 Hz)

| Window | Overall mismatch | Distance 0 / 1 / 2 / 3 / 4+ |
|---|---|---|
| 0.5 s | .102 | .714 .525 .058 0 0 |
| 1 s | .051 | .713 .543 .056 0 0 |
| 2 s | .024 | .708 .542 .054 0 0 |
| 5 s | .009 | .696 .542 .079 0 0 |
| 1 s, loudness step per call | .714 | .797 .760 .723 .701 .709 |

- **Mismatches concentrate near boundaries: held for the plain encoder**, and beyond 2 frames that is
  certain by construction. The rate near a boundary does not depend on the window. The overall share
  does, since it counts boundaries. So a global percentage says little.
- **It fails when each call normalises loudness.** Then codes differ everywhere, and a longer
  window hardly helps. Any per-call statistic does this. Check for one before you trust overlap.
- At distance 0, levels 1 and 2 differ in about 64% of the frames, level 3 in 83%, level 4 in 75% (1 s).

## Reset, timestamps, steps

| Previous utterance | Reset all | Reset filters only | No reset |
|---|---|---|---|
| finished | 0 of 60 frames wrong | 0 of 60 | 60 of 60 |
| interrupted | 0 of 60 | **60 of 60**, relative error 1.07 | 60 of 60, one extra frame |

The partial reset forgets the frame that waits for its partner. After a normal end nothing waits, so the
policy looks correct. After an interruption the skip path stays one frame late for the whole
utterance. This is the pattern Lesson 4.7 describes for `StreamingAdd` buffers.

- **86 Hz map:** 0, 1, 3, 7 and 39 frames early at 1, 10, 30, 60 and 300 s, that is 0, 12, 35, 81 and 453 ms. The
  module's "about 4 frames (46 ms) after 30 s" is 0.1328 x 30 = 3.98 before rounding down.
- **Step time** for 8 s of audio, one run on a shared machine, median of 9:

| Contract | Tokens | Backbone steps | Frame steps | Flat steps |
|---|---|---|---|---|
| 50 Hz x 3 | 1,200 | 400 | 110 ms | 295 ms |
| 12.5 Hz x 8 | 800 | 100 | 31 ms | 196 ms |
| 5 Hz x 32 | 1,280 | 40 | 20 ms | 315 ms |

  Time tracks frame steps in direction, not in proportion: 10 times fewer frame steps take 5.5 times less time,
  because 1,280 narrow steps remain. When steps are flat, time tracks tokens. The size of the
  narrow model decides how close the first case comes to proportional, so this is a result
  about these matrix sizes.
