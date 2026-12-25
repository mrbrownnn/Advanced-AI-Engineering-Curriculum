# LAB C — Stream Alignment and the Quality Boundary

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lessons 21.4, 21.6).

## The situation

Audio and video reach your service on different clocks and with different delays. Someone
says the video "lags by 130 ms". Separately, someone wants to lower `max_pixels` because
the aggregate score "did not move".

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/`. Also commit your margins, slices,
and suite sizes (`fixtures/plan.json`). Predict: which injected timing faults survive
reference-time mapping, and which compressed settings pass the aggregate but fail a slice.

## What to build (`starter/`)

- `align.py`: wrap-safe tick differences, reference time, skew, clock-rate estimate from
  sender reports, half-open windows and when each can be emitted.
- `boundary.py`: paired bootstrap lower bound, per-slice admissibility, cheapest setting.
- Given: `streams.py` (synthetic streams with faults) and `quality.py` (a synthetic suite).
  Both are **assumed models**. `quality.py` says outright that slices differ in how many
  positions they need, so that some slice fails at some budget is built in. What the lab
  can show is whether your aggregate and your suite size would have noticed.

## BREAK

1. 32-bit RTP wrap in mid-stream.
2. A sender report whose reference clock is 40 ms off. Can the receiver detect this from
   the streams alone? What outside signal would it need?
3. A video clock that runs 1 % fast after the midpoint.
4. A slice where the needed evidence appears late, with pruning on.

## Run

```bash
cd 21-multimodal-ai-systems/labs/lab-c-alignment-quality-boundary
python -m pytest tests -q
python experiments/run_timing.py
python experiments/run_boundary.py
```

The aggregate in `run_boundary.py` pools items by traffic share (70/10/10/10) with a
2-point margin.

## What this package covers, and what it does not

| §06 item | Here | You do on real systems |
|---|---|---|
| Clock offsets and rates, jitter, wrap, window length | synthetic streams | read real RTCP sender reports |
| Pixel bound, pruning on/off | synthetic quality | run a real VLM on paired items |
| Frame rate | not covered | sweep it in place of the pixel bound if you choose video |
| Computed skew, window completion, positions, paired intervals | yes | |
| Stage latency | prefill only, at the §08 fixture rate of 0.11 ms/position | measure stage spans |

## Submit

`report.md` (sections 1-2 committed first), `starter/`, and the cited `results/`.
