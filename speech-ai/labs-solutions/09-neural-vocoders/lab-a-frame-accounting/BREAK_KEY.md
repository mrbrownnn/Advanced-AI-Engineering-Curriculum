# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug; the BREAK is a broken configuration.

## Reference results (real PyTorch operators, dummy tensors)

The frame formula matches `torch.stft` in all 24 cases (3 configurations, 4 lengths, 2 padding rules).

| 10 s input | Padding | Frames | Output | Output - input |
|---|---|---|---|---|
| HiFi-GAN V1, BigVGAN v2 | manual | 861 | 220,416 | -84 (3.8 ms short) |
| HiFi-GAN V1, BigVGAN v2 | center | 862 | 220,672 | +172 (7.8 ms long) |
| Vocos, trim "same" | center | 938 | 240,128 | +128 |
| Vocos, trim "center" | center | 938 | 239,872 | -128 |

**Hypothesis: held for frame counts and for both transposed-convolution stacks. It failed for one
inverse STFT.** With trim "center" (`torch.istft(center=True)`) the output is hop x (frames - 1),
in 8 of 8 cases. The deviation does trace to padding, but to the padding *removed by the output
head*, not to the frame count. So Lesson 9.1's 282 x 256 = 72,192 samples for 3 s is right only for
a head that emits hop samples per frame. A centered inverse STFT returns 71,936. Which trim the
released Vocos checkpoint uses must be read from its config: verify at the pinned commit.

## BREAK: product 240 with hop 256

| Stack | Samples | Seconds | Pitch, waveform path | Pitch, frame-value path |
|---|---|---|---|---|
| product 256 | 220,416 | 9.996 | 1.0000 | 1.0000 |
| product 240 | 206,640 | 9.371 | 1.0667 | 1.0000 |
| product 240, kernel left at 32 | 206,656 | 9.372 | 1.0667 | 1.0000 |

- Duration is always scaled by 240/256 = 0.9375.
- Pitch rises by 256/240 only when the periodicity is carried through the edited layer. When the
  frame states a frequency in Hz and the output rate is unchanged, pitch stays. This second
  result follows from how the toy oscillator is built. It is a mechanism, not a measurement of a
  trained vocoder.
- A mel frame states energy per frequency, so for a hop mismatch *between two systems* (Lesson 9.3's
  hop of 300 example) the second path is the closer picture: speech is about 15% fast, and pitch
  need not rise. The lesson says it does. A learner who argues either way must name the path and
  propose the test on a real checkpoint.
- Playing 22,050 Hz audio at 24,000 Hz moves both duration and pitch, by 1.088, on either path.
- The kernel left at 32 adds one sample in layer 0: (L-1)15 - 2*8 + 32 = 15L + 1. Later layers
  multiply it: 4 x 2 x 2 = 16 extra samples at the output. The number does not depend on L.
- 240 cannot be reached by editing one rate of [8,8,2,2] or [4,4,2,2,2,2]: the edited rate u becomes
  15u/16, so u must be a multiple of 16.

## Expected answers

- 1,000 joined clips: -84 samples each is -3.8 s; +172 each is +7.8 s.
- Receptive field: 3 blocks 3070 samples = 191.9 ms, 4 blocks 4093 = 255.8 ms at 16 kHz.
- Mu-law level of 0.01 is 157; linear is 129.
