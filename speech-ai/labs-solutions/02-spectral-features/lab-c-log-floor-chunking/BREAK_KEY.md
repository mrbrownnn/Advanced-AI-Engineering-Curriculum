# LAB C — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`starter/bugged_stream.py` starts the running peak at `0.0`. A log10 energy can be negative,
so this is not "nothing heard yet": it claims an energy of 1. For any input whose peak is
above 0 the first `max()` hides the mistake and the final matrix equals the offline one
exactly. For a quieter input the floor stays at 0 - 8 = -8 instead of peak - 8, and quiet
bins are raised.

Example: peak -3. The offline floor is -10 (the relative floor is at -11, so the absolute floor decides)
and the lowest output is (-10 + 4)/4 = -1.5. The bugged class gives (-8 + 4)/4 = -1.0.

Shortest route: sweep the gain. Length, chunk size and the position of the peak do not
matter. The minimum of the output stays at -1.0 as the clip gets quieter. That number is
(0 - 4)/4, which names the peak that the class believes in.
Fix: start at `-np.inf`. Starting at -10 (the absolute floor) also works.

The class's other claim is true: flooring twice equals flooring once at the higher level.
A learner who "fixes" that part has not measured it.

## Hypothesis

- **"+20 dB shifts unclamped outputs by exactly 0.5": held** for +20 dB on every value. It
  needs one more condition: no value may touch the *absolute* floor. On a noise-free clip
  46% of values miss the shift at -20 dB and 54% at -40 dB. The gain up is exact there too,
  because the relative floor covers the absolute one in both clips.
- **"Chunking changes the floor for chunks containing a loud transient": wrong as worded.**
  The chunk that holds the file's peak keeps the file's floor, so it does not change. All
  the *other* chunks change. A transient is not needed either: without a click, separate
  peaks changed 36% of values in the quiet room.

## Reference results (20 synthetic clips per scene, 0.5 s chunks, toy recognizer)

| Scene | Clamped later: own / file peak | Values changed by per-chunk peak (max) | Toy WER whole / per chunk / ln |
|---|---|---|---|
| noisy room | 0 / 0 | 0% (0) | 1.9 / 1.9 / 2.5% |
| noisy room, click | 0 / 0 | 0.0% (0.130) | 1.9 / 1.9 / 26.9% |
| quiet room | 0.462 / 0.477 | 36.4% (0.392) | 0 / 0 / 0% |
| quiet room, click | 0.462 / 0.532 | 39.5% (0.926) | 0 / 0 / 33.1% |
| quiet, low level | 0 / 0 | 0% | 0 / 0 / 11.9% |
| quiet, low level, click | 0 / 0.701 | 53.0% (0.997) | 0 / 0 / 100% |

- In the noisy room the background is less than 80 dB below the peak, so the relative floor
  does almost nothing. Per-chunk peaks are harmless there. A test on noisy clips only would pass.
- The stream's provisional features differ from the final ones until the peak has been heard
  (20% of values in the quiet room). With the click at the start they are already final.
- **Per-chunk peaks did not raise the toy WER at all**, even with changes near 1.0. The
  recognizer was trained on quiet and noisy rooms and on many levels, so both versions look
  familiar to it. Feature difference is not accuracy loss. An earlier version of the
  recognizer, not shipped, was trained on noisy rooms only (noise 1-10% of the level, levels
  0.02-0.3, 400 clips, 600 steps). In "quiet room, click" it went from 4.4% to 76.9%.
  Coverage of the training data is the likely cause; a learner can repeat this by
  narrowing the ranges in a copy of `train_toy_asr.py`.
- Natural log is nearly harmless without a click and severe with one. The factor 2.303
  stretches the range, and `peak - 8` then means 34.7 dB instead of 80 dB. A loud click
  therefore pushes the words themselves under the floor.
- PCEN: +20 dB changes the features by 0.09 of their standard deviation, against 3.8 for
  log. Audio in the int32 range gives the same gain robustness, but the standard deviation
  goes from 0.29 to 0.54 and the median from 0.23 to 0.51. A model trained on one scale sees shifted inputs on the other.

## Mutations the tests catch

Bugged peak, floor from the chunk when a peak is given, dropped last chunk, PCEN dividing by M(t-1),
clamped share counting values on the floor.
