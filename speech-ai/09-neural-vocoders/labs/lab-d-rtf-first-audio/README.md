# LAB D — RTF and First-Audio Delay

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lesson 9.7).

## Situation

A vendor sheet says "RTF 0.01, so latency is not a problem". The product streams audio while the
acoustic model is still producing frames. You will measure both numbers on your own CPU, cut the
mel into chunks, and find out what a chunk edge needs in order to be inaudible.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/streaming.py`: the algorithmic floor, a chunk plan with left context and lookahead, the
   streaming loop, and an edge-error measure.
2. `starter/timing.py`: warm-up separation, RTF, a nearest-rank quantile, a real-time arrival
   schedule, and playback gaps. The clock is an argument, so the tests never wait.

Provided, read it: `models.py` has a time-domain network (HiFi-GAN-shaped) and a Fourier-head
network (Vocos-shaped).

**What is real and what is not.** Compute times are real measurements on your CPU. The networks are
untrained, so their output is noise and nothing here is about quality. Frame arrival is simulated:
one frame per hop, exactly on time. The numbers do not describe the released models.

"Edge error" compares chunked output with the unchunked output of the same network. It is a stand-in
for clicks: a trained vocoder with this error may or may not click audibly.

## BREAK

1. Put the first call into the mean once. How much does RTF change, and why is the effect on a GPU
   likely to be larger?
2. Remove the chunk context and look at the edge error. Then give back left context only, and
   lookahead only. Which one costs latency? How many lookahead frames does each network need?
   Derive the number from the kernels in `models.py` before you read the sweep.

There is no planted bug in this lab.

## Coverage of the spec

| §06 item | Here | Left for you |
|---|---|---|
| RTF, offline | two families, up to three sizes, real CPU time | two released vocoders |
| First-audio p50 / p95, chunk size, lookahead | experiment | a live acoustic model with jitter, and queueing |
| Threads and precision | offline RTF only | the full grid on your target machine |
| Device | CPU | GPU: synchronize before each clock read |
| Clicks at chunk edges | error against offline output | listening at the edges with trained weights |

## Run

```bash
cd 09-neural-vocoders/labs/lab-d-rtf-first-audio
python -m pytest tests -q
python experiments/run_latency.py     # about 20 s; writes results/<stamp>-latency/
```

Close other programs first. Wall-clock numbers move from run to run; run it twice.

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
