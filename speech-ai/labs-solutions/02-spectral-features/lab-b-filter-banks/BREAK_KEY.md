# LAB B — Instructor Key

Open only after submitting the lab report. This lab has no planted bug.

## Hypothesis

- **Minimum peak 0.157 for 128 Slaney bins at n_fft 400: held** (0.157; 0.481 for 80 bins).
- **Match within 1e-6 of each library: not tested here.** librosa and torchaudio were not
  installed. The reference agrees with every number in Lesson 2.3 and with the invariants.
  A learner must run `compare_libraries.py` to close this part.

## Reference results (exact computation)

| n_fft 400, fmin 0 | Min peak | Empty | One nonzero bin | Centers below 1 kHz |
|---|---|---|---|---|
| Slaney 23 / 80 / 128 / 256 | 0.863 / 0.481 / 0.157 / 0 | 0 / 0 / 0 / 45 | 0 / 3 / 45 / 113 | 7 / 26 / 42 / 85 |
| HTK 23 / 80 / 128 / 256 | 0.804 / 0.216 / 0 / 0 | 0 / 0 / 4 / 43 | 0 / 9 / 35 / 105 | 8 / 28 / 45 / 90 |

- 256 Slaney bins have edges 11.7 Hz apart in the linear part, so a triangle is 23.5 Hz
  wide on a 40 Hz grid and many fall between two bins. A 512-point grid still leaves 24 empty.
- **128 HTK bins at n_fft 400 already have 4 empty filters.** Lesson 2.3 reports none, but
  only for Slaney. The HTK scale packs its lowest filters more tightly. So a 128-bin HTK
  frontend with a 400-point FFT feeds four constant channels, and the shape check passes.
- An empty filter gives energy 0, so the log is the absolute floor in every frame.

Swap table (one synthetic utterance, 80 bins, change in log10 energy):

| Swap | Mean change | After removing one offset per channel |
|---|---|---|
| norm none | 1.880 | 0.000 |
| scale htk | 0.496 | 0.394 |
| fmax 7600 | 0.229 | 0.197 |
| fmin 20 | 0.158 | 0.118 |
| sides straight in mels | 0.001 | 0.001 |

The norm multiplies each filter by a constant, which the log turns into an offset. It gives
the largest change and the simplest one: per-channel mean normalization would remove it.
The scale moves energy between channels, and no offset repairs that. The size ranking of
raw differences is therefore not a ranking of harm. Relative floors (Lab C) act after this
step, so with a floor the norm is no longer a pure offset.

The `mel` axis for Kaldi is this lab's own statement, not the lesson's. Verify it at the
pinned commit. Its effect is small on narrow filters and larger on 23 wide ones.

## Mutations the tests catch

Norm computed from half the width, Slaney corner in the wrong unit, edges equally spaced
in Hz, `mel` axis ignored, empty filters skipped in `min_peak`.
