# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug in this lab.

## Reference run

| Codec | r (Hz) | Frame | Q | B (bps) | T (tokens/s) | Headlines more than 0.1% off |
|---|---|---|---|---|---|---|
| EnCodec 24 kHz | 75 | 13.33 ms | 8 | 6,000 | 600 | none |
| DAC 44.1 kHz | 86.1328 | 11.61 ms | 9 | 7,751.95 | 775.2 | 86 Hz (0.15%), 8 kbps (3.20%), 91.16x against 91.02x (0.15%) |
| Mimi | 12.5 | 80 ms | 8 | 1,100 | 100 | none; the checkpoint holds 32 levels |

**Hypothesis: held**, because of DAC. This is arithmetic on published values, not an
experiment with an uncertain outcome. It could have been false: two of the three codecs
have no wrong headline. A good answer says which codec carries the claim.

## Breaks

- **10.003 s.** EnCodec gives 751 frames and Mimi 126, where the floor says 750 and 125.
  DAC gives 862 for both 10 s and 10.003 s. Ten seconds is 861.3 frames, so the last frame
  already had room for the extra samples.
- **1 s.** Mimi gives 13 frames, not 12.5. The tensor then carries 104 tokens for one
  second against T = 100. Padding makes short clips cost more than the rate suggests.
- **5 kbps from EnCodec.** 6 levels, 4,500 bps. Ten percent less than requested, silently.
- **Mimi with 32 levels.** B = 4,400 bps and T = 400. The frame rate and the 80 ms frame
  duration do not change. A 5 kbps request would need 36 levels, so it is refused.

## Common mistakes

- Using 10 bits for Mimi. It gives 1,000 bps.
- Leaving out Mimi's last factor of 2. It gives 25 Hz and doubles every rate.
- Applying EnCodec's `ceil(sample_rate / hop)` to DAC. It gives 87 Hz, which is wrong. The
  two agree for EnCodec only because 24,000 / 320 is a whole number.
