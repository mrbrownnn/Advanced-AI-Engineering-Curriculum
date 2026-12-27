# LAB D — Instructor Key

Open only after submitting the lab report. This lab has no planted bug.

## Hypothesis

- **"Two implementations match within 1e-5 on unclamped values": depends on the clip.** This
  was tested between numpy float64 and torch float32, not between Whisper and Hugging Face.
  It held on the noisy clips (1.2e-6 to 9.8e-6). It failed on the clips with a quiet
  background (2.1e-5 to 3.7e-5), although no field differs. Small energies carry the
  rounding error of the large ones in the same FFT, and the log turns that into a visible
  relative error. The mel stage still shows 3e-7, because that stage is divided by its maximum.
- **"torchaudio defaults diverge first at the filter stage": wrong for the real defaults.**
  The first stage is power, by shape, because the default hop is 200 (585 frames). Then
  power again, by shape, because the last frame is kept (731 against 730). Only then the
  filters: first the scale, then the norm. Lesson 2.6's worked example shows this order too,
  so the hypothesis in §06 holds only once hop and trim are repaired.
- **"HTK without norm raises WER": held for both toy checkpoints**, by a wide margin. This is
  not evidence about `large-v3`.

## Reference results (30 synthetic clips, toy checkpoints; change in toy WER with 95% interval)

| Toggle | First stage | Edge / interior, 80 bins | 80 bins (base 1.7%) | 128 bins (base 1.2%) |
|---|---|---|---|---|
| zero padding | padded | 0.436 / 0 | 0 | 0 |
| symmetric window | window | 0.015 / 0.133 | 0 | 0 |
| Povey window | window | 0.178 / 0.622 | 0 [-1.2, +1.2] | +0.8 [0, +2.1] |
| last frame kept | power (shape) | | 0 | 0 |
| HTK scale | filters | 1.127 / 1.439 | +64.6 [55, 74] | +102.5 [95, 110] |
| no filter norm | filters | 0.618 / 0.618 | +21.7 [17, 27] | +13.3 [8, 20] |
| HTK, no norm | filters | 1.020 / 1.824 | +81.7 [77, 87] | +85.8 [80, 92] |
| natural log | log | 1.310 / 1.314 | +0.4 [-0.8, +1.7] | +1.2 [0, +3.3] |
| no relative floor | none, or output | 0 / 0 | 0 | 0 |
| hop 200 | power (shape) | | -1.2 [-3.3, 0] | 0 [-1.2, +1.2] |

- The maximum feature difference does not rank harm. Natural log reaches 1.3 and barely
  matters here; no filter norm reaches 0.6 and costs 13 to 22 points.
- Padding and trim had no effect on the toy: its clips start and end with background, so no
  word sits in an edge frame. That is a property of these clips, not evidence against CLM-028.
- An error rate above 100% is possible because insertions count.
- "No relative floor" is invisible on 80-bin features of noisy clips. A parity suite needs a
  clip with a quiet background, and that is also the clip that needs the looser tolerance.

## BREAK answers

1. Raises a shape error: the first convolution expects 128 channels and gets 80.
2. No error. One extra frame, found as a shape difference at the power stage. If the frame
   is cut after the log step instead, the shapes agree, and a loud end can still move the
   floor. `test_trimmed_frame_does_not_set_the_peak` covers that.
3. No error. The quiet clip changes by up to 1.39 and goes from 0 to 2 errors in 8 words.

Extractor time in the author's run: 0.45 ms (numpy) and 0.36 ms (torch) per second of
audio. One machine, one run; expect other values.

## Mutations the tests catch

Trim after the log step, a missing shape check, NaN treated as equal, batch peak used for
each sample, beta wrong for coefficient 0, lifter index from 0.
