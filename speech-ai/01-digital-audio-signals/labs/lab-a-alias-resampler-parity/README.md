# LAB A — Alias and Resampler Parity

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 1.1 and 1.3; the downmix rule is in Lesson 1.4).

## Situation

Three services convert audio to 16 kHz. Each one uses a different library and each team says
its resampler is correct. The arrays still differ. You will build one windowed-sinc
resampler, give it five sets of parameters, and measure what each set does to the top of the
band. You will also see where tones go when someone changes the rate with `x[::3]`.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/resample.py`: the folding rule, the kernel plan of Lesson 1.3, the kernels, the
   resampler, an unfiltered rate change, and the ffmpeg downmix rule.
2. `starter/measure.py`: the level of one tone, the edge of a response, and a safe
   difference between two arrays. These judge the resampler, so test them first.

Provided, read it: `../_shared/signals.py` makes tones and formant-like utterances.

**The presets are models, not libraries.** `PRESETS` puts the parameters from Lesson 1.3 into
your code. Details such as ffmpeg's phase table are not modelled. Two Kaiser shapes are not
quoted in the README and are marked "verify" in the code.

## BREAK

1. Take a 30 kHz tone from 96 kHz to 44.1 kHz with no filter. The ratio is 320:147, so no
   slice exists. `pick_nearest` takes the closest input sample. Explain every line you see.
2. Convert twice. Compare 48 -> 44.1 -> 16 with 48 -> 16 -> 44.1 -> 16. Which one loses
   more, and at which frequency does each extra filter act?
3. Upsample an 8 kHz clip and look for the band that no filter can restore.

There is no planted bug in this lab. The module's planted bug is in LAB D.

## Coverage of the spec

| §06 item | Here | Left for the real libraries |
|---|---|---|
| Naive slicing, alias peaks and levels | experiment | |
| torchaudio, resampy, ffmpeg | parameter models | install, pin, and run them; record versions |
| Source rates, tones | experiment (tone grid) | a log sweep as a cross-check |
| Speech | formant-like synthetic clips | real clips |
| Edge and stop band; ffmpeg edge against 7,760 Hz | measured on the model | measured on `ffmpeg -ar 16000` |
| `-ac 1` on a left-only tone | the coefficient rule | the same clip through ffmpeg |
| Run time per audio second | this NumPy code | each library, same clip and thread count |

## Run

```bash
cd 01-digital-audio-signals/labs/lab-a-alias-resampler-parity
python -m pytest tests -q
python experiments/run_alias.py       # writes results/<stamp>-alias/
python experiments/run_response.py    # writes results/<stamp>-response/
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
