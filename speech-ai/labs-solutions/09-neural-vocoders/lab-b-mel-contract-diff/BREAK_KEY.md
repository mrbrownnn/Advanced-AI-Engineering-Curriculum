# LAB B — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`starter/bugged_extractor.py` caches filterbanks under a key made of sample rate, FFT size, band
count, f_min and f_max. **Scale and norm are missing.** Two contracts that differ only in those
fields share one matrix, and whoever calls first decides which one.

Called in this order on noise, against a direct computation:

| Call | Largest error, nats | Mean error, nats |
|---|---|---|
| HiFi-GAN V1 | 0 | 0 |
| same, HTK scale and no norm | 6.47 | 4.34 |
| same, HTK scale | 2.61 | 0.33 |
| HiFi-GAN V1 again | 0 | 0 |
| BigVGAN v2 | 0 | 0 |

Shapes are always right. A test with one contract passes, and so does a test where the first caller
is the one you check. Shortest route: run the same contract first and last, in both orders. The
answer changes with the order, so there is state. The only state is `_basis`.

Fix: use the whole contract as the key (it is a frozen dataclass). Adding the two fields also works
today, but breaks again when a field is added. Turning the cache off fixes the values and fails the
reuse test. The pinned HiFi-GAN code has the related defect from Lesson 9.5: its key never matches,
so it rebuilds every call.

## Reference results (6 synthetic clips, mean absolute log difference per band)

| Pair | Bands over 1 nat | Median band | After per-band offset removal | Gate |
|---|---|---|---|---|
| HiFi-GAN vs torchaudio style, power 1 | 80/80 | 4.03 | 1.39 | values |
| HiFi-GAN vs torchaudio style, power 2 | 79/80 | 4.39 | 2.32 | values |
| BigVGAN vs torchaudio style, power 1 | 80/80 | 4.26 | 1.19 | values |
| HiFi-GAN vs Vocos cut to 80 bands | 80/80 | 4.60 | 2.01 | shape (one frame) |
| HiFi-GAN vs BigVGAN, same library | 32/80 | 0.81 | 0.70 | values |
| HiFi-GAN vs Vocos | not comparable | | | shape |

**Hypothesis: held for every cross-library pair with equal band counts.** Most of it is arithmetic:
the missing norm alone adds 3.6 to 5.7 nats. The pair behind Incident 09.1 is *same-library*, and
there only 32 of 80 bands pass 1 nat. "Over 1 nat in half the bands" would have missed the incident.

One field at a time, from HiFi-GAN V1:

| Field changed to | Bands over 1 nat | Median | Caught by |
|---|---|---|---|
| norm None | 80 | 3.74 | values only |
| power 2 | 61 | 1.54 | values only |
| hop 240 | 63 | 1.44 | frame count |
| sample rate 24,000 (same samples) | 41 | 1.03 | values only |
| f_max None | 32 | 0.81 | values only |
| scale HTK | 30 | 0.90 | values only |
| f_min 30 Hz | 2 | 0.45 | values only |
| n_fft 2048 (window still 1024) | 0 | 0.62 | values only |
| log floor 1e-7 | 0 | 0.47 | values only, in pauses |
| padding center | 0 | 0.19 | frame count |
| window length 800 | 0 | 0.14 | values only |
| 100 bands | | | shape |

**The falsifier did not fire**: no field stayed under 0.1 nat everywhere. Window length and padding
come closest. Their medians depend on the audio: steady vowels hide a time shift.

- Norm is one constant per band, so an offset repairs it, except where one side sits on the log
  floor (0.73 nats left here because of the pauses). On audio that never touches the floor the residual is 0.
- Scale and f_max barely improve with an offset: the band looks at another frequency.
- The floor changes only silent cells, by up to 4.61 nats = ln 100. A mean hides that.
- PyTorch 2.16 raises "stft requires the return_complex parameter be given for real inputs". This
  confirms the lesson's derivation on that version. 1.13.1 and the librosa versions were not run.
