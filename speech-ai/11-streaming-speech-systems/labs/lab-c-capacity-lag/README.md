# LAB C — Capacity and Lag Slope Under Load

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lesson 11.4 and Incident 11.1).
`run_encoder_timing.py` needs CPU `torch`; the rest does not.

## Situation

Captions are fine in the morning and fall further behind every minute in the afternoon. Either
too many streams share the device, or each stream slowly becomes more expensive. Both look the
same on a lag graph. You will predict capacity from one stream, load a simulated device past it,
and learn which measurement separates the two causes.

**Compute times are simulated** from the constants in `starter/load.py`. One script,
`run_encoder_timing.py`, measures real time on your CPU, for a small random network.

## PREDICT gate

Fill in `report.md` sections 1-2 and commit them before you run anything in `experiments/`.

## What to build

1. `starter/capacity.py`: RTF, stream capacity, re-processed audio, lag slope, and a diagnosis rule.
2. `starter/server.py`: one device that serves updates in order, with optional batching.

Provided: `load.py` (costs, jobs, the batch cost rule, and a client that merges late updates).

## BREAK

1. Planted bug: `starter/bugged_session.py` keeps the state of one live stream. Its buffer is
   trimmed and its dashboard number stays normal. Find what is wrong by measuring one stream for
   20 minutes, then fix it in place. `tests/test_break.py` stays red until you do.
2. `run_load.py` also runs one stream too many, no trimming, no VAD gate, and four batching
   settings. **Repair the session first.** Until then every result in that script contains the bug;
   keep one run from before the repair, because it is the evidence for section 6.

## Coverage of the spec

| §06 item | Here | Left for a real service |
|---|---|---|
| Chunk size, stream count, trimming, VAD gating | simulated, 20 minutes per cell | the same sweep on your device, with real concurrent kernels |
| t_e, t_d per update | assumed in `load.py`; a toy encoder is timed for real | per-update timers with device synchronisation, at the real concurrency |
| Queue depth | lag, which is the queue in seconds | server queue counter |
| Batching and formation wait | assumed cost: the longest job plus 35% of each other job | measured batch cost curve |
| Utilization | offered load | device counters |
| Memory | not modelled | encoder and decoder cache per stream |

## Run

```bash
cd 11-streaming-speech-systems/labs/lab-c-capacity-lag
python -m pytest tests -q
python experiments/run_load.py               # a few seconds
python experiments/run_encoder_timing.py     # a few seconds, real timing
```

## Submit

`report.md`, your `starter/` with the repaired session, and the `results/` directories you cite.
