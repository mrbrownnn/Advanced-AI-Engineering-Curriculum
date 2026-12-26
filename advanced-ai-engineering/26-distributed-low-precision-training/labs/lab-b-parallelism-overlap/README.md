# LAB B — Parallelism and Overlap Trace Laboratory

**Hardware**: CPU (simulation and replay of a synthetic trace)
**Effort**: 3.5h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lessons 26.3-26.4).

## Situation

A team compares training plans by adding up their collective durations. The plan with the least
communication wins the review and loses on the clock. You will build the pieces that explain
this: a rank mesh, a 1F1B pipeline simulator, and interval arithmetic for overlap. Then you will
check a dashboard that reports a flattering overlap percentage.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/topology.py`: process groups of a mesh, node crossings, ring all-reduce time, two
   context-parallel designs, and the slowest expert rank.
2. `starter/pipeline.py`: the bubble formula, the 1F1B order of a stage, a discrete-event run of
   it, and the peak number of microbatches in flight.
3. `starter/overlap.py`: a serial collective channel, interval union, hidden time, a per-bucket
   table from Chrome trace events, and the compute slowdown caused by contention.

Provided, read them: `compose.py` joins your functions into one training step (its assumptions
are at the top), and `tracegen.py` builds the traces. **All times are simulated** from the
synthetic constants in those two files.

The fixtures are `step.trace.json` and `step_quiet.trace.json` (the same kernels without
collectives). `ts` and `dur` are microseconds.

## BREAK

1. Planted bug: `starter/bugged_report.py` makes the numbers for the dashboard. It is right on
   many traces, and it never reports more than 100%. Find a trace on which it is wrong, explain
   why, and fix it in place. You may import your own `overlap.py`. `test_report_agrees_with_a_clock`
   stays red until you do.
2. Delay a bucket: in `run_trace.py`, compare "4 buckets" with "4, layer 7 in the last". The sum of
   communication is the same. What moved?
3. Move TP across nodes (`tp_inner=False` with slow links), and slow down one stage. For each, name
   the part of the step that grew.
4. Skew the experts with `run_cp_ep.py`. Which rank count suffers more, and why?

## Coverage of the spec

| §06 item | Here | Left for a real cluster or trace |
|---|---|---|
| Mesh, topology, link speed | DP x TP x PP simulated | measured alpha and bandwidth |
| p, m, stage imbalance | simulated 1F1B | your scheduler |
| Interleaving v | formula only | schedule and extra transfers |
| SP | not simulated: same first-order bandwidth as TP | memory effect (Lab A) |
| CP design, EP skew | arithmetic, outside the composed step | all-to-all and masks |
| Bucket size and order, readiness, tail | simulated, and replay of a synthetic trace | a profiler trace of your run |
| Zero Bubble, PACI | not covered | papers in README §05 |

`compose.py` does not check memory. Some plans that look fast here would not fit: use Lab A.

## Run

```bash
cd 26-distributed-low-precision-training/labs/lab-b-parallelism-overlap
python -m pytest tests -q
python experiments/run_configs.py    # 96 plans in 6 worlds
python experiments/run_trace.py      # analyze, predict a rebucketing, remeasure
python experiments/run_cp_ep.py      # context-parallel designs and expert skew
```

To replay your own trace, load its `traceEvents`, set `cat` to `compute` or `collective`, add
`args.bucket` and `args.grad_bucket`, and pass the list to `bucket_table`.

## Submit

`report.md`, your `starter/` with the repaired report, and the `results/` directories you cite.
