# LAB C — Bottleneck Transition Sweep and Conditional Cost Sensitivity

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lessons 24.3, 24.5, 24.6).

## Situation

A GQA model needs 8 times less KV memory than its MHA twin. Someone has already written "8 times
cheaper" on a slide. You will predict which resource limits each candidate, load a simulated
replica until something gives, and turn the SLO-goodput you find into a cost with an interval.
Then you will ask at which network speed the MoE candidate would win, and whether that answer
survives another scenario.

**The replica is simulated.** `fixtures/engine.py` states its step-time formula. Its bytes model is the
same as in the screen, so agreement on a fixed-length stream checks your code and the boundary, not a
GPU. Prefill, queueing, mixed lengths and overhead are in the simulator but not in the screen. That is where
your prediction can fail. Device numbers, network numbers and prices are assumed inputs.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`. The functions in
`screens.py` and `economics.py` are your prediction tools, so you may write and test those first.

## What to build

1. `starter/screens.py`: the batch ceiling per resource, the limiter, and the pressures.
2. `starter/goodput.py`: attainment per class, SLO-goodput, the capacity of a replica, an interval
   across seeds, and a rule that names the observed limiter from telemetry.
3. `starter/economics.py`: replicas, cost per million successes, the switching point, dominance.

Provided, read them: `fixtures/world.py` (candidates, SLOs, streams), `fixtures/engine.py`
(the replica) and `experiments/sweep.py` (raises the rate until the SLO contract fails).
The candidates carry the byte and FLOP counts of Lab A, so you do not need your Lab A code.

## BREAK

1. `run_limiters.py` raises the scheduler cap from 16 to 256. Find where the next limiter appears at 24 TB/s
   and at 12 TB/s. The Lesson 24.3 prediction is falsified if requests stay within 40 ms at a batch
   above the bandwidth ceiling.
2. `run_goodput.py` relaxes one resource at a time. If relaxing the limiter you named does not raise goodput,
   it was not the limiter.
3. `run_threshold.py` repeats the decision in four scenarios. One plausible scenario that changes the
   verdict, without a guardrail for it, falsifies your recommendation.

The planted bug of this module is in Lab B.

## Coverage of the spec

| §06 item | Here | Left for a real system |
|---|---|---|
| Ceilings and limiter, cap sweep | experiment 1, decode only | step-time and occupancy telemetry from your runtime |
| Context mix, open-loop Poisson, seeds, warm-up | experiment 2 | your trace; prefix caching; real output lengths |
| P95/P99 TTFT and TPOT, goodput interval, cost | experiment 2 | measured goodput, dated prices |
| Inter-node bandwidth, price, thresholds, dominance | experiment 3 | a fitted curve from real runs |
| Quality gate | assumed to pass. README section 08 says the MoE fixture fails its long-context slice | paired evaluation |
| Optional GPU runs | not included | yours to add under the same contract |

## Run

```bash
cd 24-model-system-codesign/labs/lab-c-limiter-cost
python -m pytest tests -q
python experiments/run_limiters.py      # a few seconds
python experiments/run_goodput.py       # about 15 s
python experiments/run_threshold.py     # about 15 s
```

Each script writes a new directory under `results/`.

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
