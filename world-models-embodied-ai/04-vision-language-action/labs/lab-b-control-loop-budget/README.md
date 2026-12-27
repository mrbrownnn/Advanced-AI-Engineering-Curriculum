# LAB B — Control-Loop Latency Budget

**Hardware**: CPU
**Effort**: 1.5h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lessons WM4.3-WM4.4).

## Situation

A robot controller asks for a new action every 1/f seconds. Your policy can decode one action,
decode a chunk of actions token by token, or predict a chunk with a continuous head. You must
say which one arrives in time, and how old its camera frame is when the arm moves. You will
compute the budget, simulate the loop, and then time the stages of a small stand-in model.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/latency.py`: prefix length, call time, the two rate formulas, the smallest chunk that
   reaches a rate, a nearest-rank quantile, and a stage timer with an injected clock.
2. `starter/schedule.py`: the timeline of a blocking and an overlapped loop, and its summary:
   rate, late chunks, idle time, and age of the observation.

Provided, read them. `simulated.py` holds the assumed stage times and an object to follow.
`stand_in.py` is a tiny untrained Transformer (CPU `torch`) with the stages of a VLA.

Two kinds of numbers, never to be mixed:

- `run_budget.py` is a **simulation** with the illustrative times of Lesson WM4.4.
- `run_stand_in.py` is a **real measurement of a toy** on your CPU. Use its ratios and its
  spread. Its milliseconds do not predict any VLA.

## BREAK

`run_budget.py` adds a second camera, a second job on the device in 10% of the calls, and faster
tokens. `run_stand_in.py` repeats the stage table with two cameras and reports the first call
separately. For each change, name the stage that grew and the first number that shows it.
Then try your own: set `lead` below the call time, or raise `slow_share`.
This lab has no planted bug. The one for this module is in Lab A.

## Coverage of the spec

| §06 item | Here | Left for a real VLA on a GPU |
|---|---|---|
| Decoding scheme, chunk size | simulated, and measured on the stand-in | per-stage timing of your model |
| Image count | both | real cameras and transfer time |
| Precision bf16, int8, int4 | only an assumed factor on token time | measured with real quantized weights |
| GPU contention | simulated slow calls | a second process on the same GPU |
| Cold cache after reload | first call of a new stand-in; its weights are already in memory | first calls after loading the checkpoint |
| Deadline misses, age | from the simulated loop | controller logs with one clock |

`timed_call` accepts any object with the methods of `StandIn`. Wrap your model in such an object.
On a GPU, wait for the device to finish (`torch.cuda.synchronize()`) before each clock reading.

## Run

```bash
cd 04-vision-language-action/labs/lab-b-control-loop-budget
python -m pytest tests -q
python experiments/run_budget.py       # writes results/<stamp>-budget/
python experiments/run_stand_in.py     # writes results/<stamp>-stand-in/ (about 20 s)
```

In the output, "late start" means that each call starts one p95 call time before the current
chunk ends. Without it, the next call starts as soon as the current chunk starts.

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
