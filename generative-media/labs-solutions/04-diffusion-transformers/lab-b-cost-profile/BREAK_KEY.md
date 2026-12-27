# LAB B — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`starter/bugged_sampler.py` reads the clock after the denoising loop without waiting for the device.
The calls only queue work, so `denoise_s` is the launch time (1 ms per call) and the final
`synchronize()` charges all denoising to the decode. The total is right and the stages add up.

| 512 px, guided, simulated | Bugged denoise / decode, s | Repaired denoise / decode, s |
|---|---|---|
| S = 20 | 0.020 / 1.082 | 1.050 / 0.053 |
| S = 50 | 0.050 / 2.625 | 2.622 / 0.053 |
| S = 200 | 0.200 / 10.339 | 10.486 / 0.053 |

Shortest route: change the step count. The decode runs once, so it must not react, but it grows 10x.
Fix: call `device.synchronize()` before reading `denoised`. The report would have sent the team to
optimise the VAE, and it would have appeared to confirm the hypothesis about the decode share.

## Exact arithmetic

- XL/2 forward: 0.237, 1.049 and 5.818 TFLOP at 256, 512 and 1024 px. Growth 512 to 1024 px: 5.55x.
- Attention share: 3.6%, 12.9%, 37.2%. (The lesson prints the ratio to the linear term: 3.7%, 14.8%, 59.3%.)
- The share passes one third at N = 3d = 3,456 and one half at N = 6d = 6,912. So 1024 px is past the
  first point and not past the second.

## Reference CPU profile (real timings, width 64, one thread, busy shared machine)

Load average was about 14 during these runs. Treat them as an example, not as a target. Two runs:

| N | Attention share | FLOP slope | Fused slope | Unfused slope |
|---|---|---|---|---|
| 64 to 256 | 14% to 40% | 1.26 | 0.94, 0.90 | 1.08, 0.70 |
| 256 to 576 | 40% to 60% | 1.50 | 1.54, 1.61 | 1.63, 1.62 |
| 576 to 1,024 | 60% to 73% | 1.67 | 1.63, 1.73 | 1.94, 1.93 |
| 1,024 to 2,304 | 73% to 86% | 1.80 | 2.25, 2.18 | 1.96, 1.90 |

Loops at N = 256 relative to S = 10, g = 1: S = 5: 0.32 and 0.44; S = 20: 1.96 and 2.19; g = 2
batched: 1.57 and 1.90; g = 2 in two calls: 1.57 and 2.26.

**Hypothesis, clause by clause:**

- *Latency scales with S x g*: roughly held for S. Guidance cost 1.6x to 2.3x, not a clean 2x, and the
  spread between runs is as large as the difference between batched and two calls. This run cannot decide
  which one is faster.
- *Super-linear in N once attention passes a third*: held here. Below that, the measured slope was under
  1 although the FLOP slope is 1.26, because fixed overheads weigh more in small calls. At the largest N
  time grew faster than FLOPs. The FLOP model does not explain that; memory traffic is a candidate, not
  tested here.
- *The decode becomes a visible share at high resolution*: **not supported**. Decode work grows with
  pixels, like the linear term, while denoising grows faster. The toy decoder's share at S x g = 10 went
  from 17% (N = 64) to 6% and 5% (N = 2,304), with noise in between. In the simulation at S = 10 it
  falls from 10.6% (256 px) to 6.8% (1024 px). What makes the share visible is few steps: 2% at
  S x g = 100 against 67% at S x g = 1. The simulated result follows from the assumption that decode
  cost is proportional to pixels. A real VAE may have attention in it or may be tiled, so measure it.

## Simulated service (assumed constants)

- 512 to 1024 px with fused attention at both: 5.39x (S = 10) to 5.54x (S = 250).
- With a fallback to unfused at 1024 px only: 7.47x to 7.83x. The incident's 6x lies between the two, so a
  partial cause, another kernel cost or measurement at another boundary are all possible. Compare the
  denoiser step time with the kernel forced, as the protocol says.
- Largest guided batch in 16 GiB: 58 at 512 px for both kernels; 14 (fused) and 7 (unfused) at 1024 px.
  Fused is limited by the decoder: 1 GiB per image. Unfused is limited by the scores and their softmax:
  2 x 512 MiB x 2 branches = 2 GiB per image. `max_batch` gives (16 - 1.26) / 2 = 7.
- Batched guidance and two calls have the same FLOPs. The memory for scores doubles when batched.

`gpu_profile.py`: GPU path not executed by the author. `--device cpu --tiny` ran (48 rows).
