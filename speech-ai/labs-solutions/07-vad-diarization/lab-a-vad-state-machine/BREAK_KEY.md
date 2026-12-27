# LAB A — Instructor Key

Open only after submitting the lab report. No planted bug in this lab.

All numbers come from a toy VAD on synthetic audio. They are not results for Silero or TEN VAD.

## Experiment 1: window protocol (120 recordings of 8 s)

| Protocol | AUC | Minus 32 ms native [95% CI] |
|---|---|---|
| native 32 ms, state kept | 0.968 | reference |
| native read at 20 ms, state kept | 0.967 | -0.001 [-0.002, -0.001] |
| re-chunked 20 ms, state kept | 0.952 | -0.016 [-0.021, -0.012] |
| padded 20 ms, state kept | 0.924 | -0.044 [-0.056, -0.033] |
| native 32 ms, state reset | 0.826 | -0.142 [-0.165, -0.114] |
| re-chunked 20 ms, state reset | 0.825 | -0.143 [-0.167, -0.114] |
| padded 20 ms, state reset | 0.768 | -0.200 [-0.221, -0.181] |
| energy 20 ms | 0.853 | -0.115 [-0.137, -0.100] |

**Hypothesis: held for the toy.** Native windows with kept state are within 0.02 of the 32 ms
result. A good report says that this arm is weak evidence: it reads the *same* scores on a
finer grid, so it could only fail through the grid mapping. The other arms carry the
information:

- Losing the state costs about 0.14, even with native windows. It is the largest effect.
- Zero padding costs 0.04 with the state kept, and 0.06 on top of a reset.
- Full windows at a 20 ms hop cost only 0.016. The model then steps 1.6 times faster than in training.
- With padding and reset, the neural toy falls below the energy baseline (0.768 against 0.853).
  A benchmark that used this protocol would rank the two the wrong way round.
- Babble at -5 dB stays hard (0.73) in the best protocol. Fixing the harness does not fix that.

## Experiment 2: segment rules (mean detection error rate, 12 recordings per set)

| Set | Prior | AUC | F1 at 0.5 | All-speech F1 | Default rule | threshold 0.1 | min speech 600 ms |
|---|---|---|---|---|---|---|---|
| mixed, 10 dB | 0.54 | 0.990 | 0.958 | 0.698 | 0.087 | 0.428 | 0.153 |
| babble, -5 dB | 0.55 | 0.703 | 0.674 | 0.706 | 0.665 | 0.881 | 0.677 |
| 8 kHz on the 16 kHz path | 0.54 | 0.955 | 0.826 | 0.701 | 0.299 | 0.377 | 0.490 |
| speech-heavy, 10 dB | 0.83 | 0.972 | 0.941 | 0.910 | 0.106 | 0.135 | 0.158 |

- Babble: F1 0.674 is *below* the all-speech baseline 0.706. F1 alone looks acceptable.
- 8 kHz: AUC still reads 0.955, but the detection error rate more than triples. The ranking
  survives while the operating point moves.
- `threshold=0.1` puts the exit at 0.01. In the mixed set there are 0.83 segments per true
  burst: neighbours merge.
- Speech-heavy: F1 0.941 looks close to the mixed set's 0.958, but all-speech already scores
  0.910. The gain over doing nothing is 0.03 against 0.26.
- One threshold is not worse than hysteresis here (0.082 against 0.087). The toy's scores are
  smooth and the 100 ms rule already bridges short dips. The Lesson 7.1 track shows a case where
  hysteresis matters. Do not claim a general gain from this run.

## Expected answers

- Lesson 7.1 track: default [1536, 11776], padded [1056, 12256]; 50 ms silence [1536, 7680];
  one threshold [1536, 6656].
- Lost "no": lower `min_speech_duration_ms`. The smallest effective step is one frame, 32 ms
  at 512 samples and 16 kHz. More clicks will pass.
