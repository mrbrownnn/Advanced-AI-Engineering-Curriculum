# LAB D — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug. Compute times are real, on one shared
Apple-silicon CPU with PyTorch 2.16, one thread, float32. Networks are untrained and frame arrival
is simulated. Learners will get other absolute numbers. Two runs of the reference are shown as a range.

## Offline

| Model | RTF p50 | First call / p50 |
|---|---|---|
| time-domain small (32 channels) | 0.0007-0.0008 | 1.4 |
| Fourier small (64) | 0.0008-0.0010 | 1.3-2.5 |
| Fourier large (1024) | 0.0025-0.0032 | 1.0-1.1 |
| time-domain large (384) | 0.010-0.012 | 1.1-1.2 |
| time-domain huge (1536) | 0.051-0.068 | 1.2 |

RTF rises for short inputs: Fourier large is about 0.009-0.012 at 16 frames against 0.002-0.003 at
344. That fixed cost matters in streaming, where every call is short.

## First audio

| Model | C=4, L=2 (floor 69.7 ms) | C=32, L=2 (floor 394.7 ms) | Smallest floor share |
|---|---|---|---|
| both small models | 69.8-69.9 ms | 395.0-395.2 ms | 1.00 |
| Fourier large | 71.5-71.6 | 397.0 | 0.96 |
| time-domain large | 70.6-71.0 | 398.6-399.1 | 0.98 |
| time-domain huge | 80.5-81.6 | 426 | 0.82-0.83 |

**Hypothesis: held, with a limit on the second half.**

- The floor dominates in every cell. This is close to arithmetic: compute on C + L frames is about
  RTF x floor, so compute equals waiting only when RTF on short inputs is near 1. (Later steps also
  process left context.)
- Over all cells, first audio has rank correlation 0.99 with the floor and 0.09 with offline RTF.
  The first number is high partly because the sweep moves the floor by a factor of 10.
- **At fixed C and L the correlation with RTF is 0.84-0.87.** So RTF does order the models once
  chunking is fixed. It just moves the delay by a few ms. "Does not track" is true across chunk
  settings and false within one.

## BREAK

First call: on this CPU it costs 1.0 to 2.5 times a normal call, so with 10 repeats the mean RTF
moves by at most about 15%. The networks were built before timing. On a GPU the first call may also
pay for context creation and kernel selection (Lesson 9.7); that was not measured here.

Error at the chunk edges, relative to the RMS of the unchunked output, C = 8:

| Context | time-domain small | Fourier small |
|---|---|---|
| none | 0.082 | 1.30 |
| left 8 only | 0.054 | 1.05 |
| lookahead 8 only | 0.062 | 0.77 |
| left 8, L = 2 | 0.017 | 0.44 |
| left 8, L = 4 | 0.0003 | 0.020 |
| left 8, L = 8 | 0 | 0 |

- Left context costs compute, not waiting: those frames already exist. Lookahead costs 11.6 ms per frame.
- Lookahead needed for exact output: **6 frames for the Fourier head, 5 for the time-domain network.**
  Fourier: one frame per kernel-3 layer (4 layers) plus 2 because the 1024-sample windows of the
  next two frames overlap this frame's samples. Time-domain: 3 from the kernel-7 input layer, and
  less than 2 more from the upsampling kernels and residual pairs.
- The Fourier error without context is far larger here: it loses overlapping windows *and*
  convolution context. Random weights make the size of both numbers arbitrary; the context lengths
  are not. The error also spreads several frames into the chunk, not only to the 32 edge samples.

## Expected answers

- Gaps: playback starts with an empty buffer, so any step slower than the first one leaves a gap.
  They are 0.04-6 ms for the four faster models. One disturbed run of the huge model reached 30 ms.
  A start-up buffer of the p95 compute time removes most of them and adds exactly that much delay.
- 150 ms target: C + L up to 12 frames has a floor of 139.3 ms. C = 6, L = 6 gives exact Fourier
  edges; C = 7, L = 5 does so for the time-domain network.
