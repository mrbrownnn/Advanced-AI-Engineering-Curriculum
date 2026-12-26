# LAB B — Collective Cost and Tensor Parallelism

**Hardware**: CPU (the same questions apply to 2+ GPUs with NCCL; see Coverage)
**Effort**: 3.5h, plus the source trace

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lessons 20.2 and 20.3).
Uses CPU `torch`, already needed since Module 01.

## Situation

A colleague says: "I know the link speed, so I know what tensor parallelism costs." You will
check this. Measure all-reduce between real processes, fit the two-parameter model, and use the
fit to predict the communication time inside a real sharded step.

The processes run on your machine and talk through Gloo. **The times are real measurements of
local CPU processes. They say nothing about GPU interconnects.** The method transfers; the
numbers do not.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

Work in this order. Each file has its own test file.

1. `starter/collective_model.py`: bus factors, all-reduce time, step time, and the fit.
2. `starter/measure.py`: how to time a collective, and how to combine the ranks.
3. `starter/tp_layers.py`: column-parallel and row-parallel linear layers.

Provided, read them: `comm.py` has two groups with one interface. Threads are for the tests and
Gloo processes are for the measurement. `toy_model.py` builds one decode step from your layers
and has the unsharded step as the oracle.

Watch the weight layout. The weight is (out, in) as in `torch.nn.Linear`, so "column-parallel"
splits dimension 0 here.

## Experiments

- `run_measured.py`: the sweep from 16 KiB to 64 MiB, then 12 sharded steps in two modes.
  `plain` times each all-reduce as it happens. `aligned` puts a barrier before each one.
  Close other programs and run it at least three times. `--ranks 4` needs four free cores.
- `run_link_grid.py`: arithmetic, not a measurement. It varies the inter-node link and compares
  TP8 over two nodes with two TP4 replicas on the same 8 GPUs.

## BREAK

1. Add the bias on every rank, or gather after every column-parallel layer. For each: which test
   notices, and would the output look wrong to a user?
2. Refit with absolute errors in place of relative errors. What happens to alpha?
3. If you have two nodes, test CLM-026: cross-node TP against intra-node TP replicas at equal
   GPU count. Report it if cross-node TP matches.

There is no planted bug in this lab. Lab D has one.

## Coverage of the spec

| §06 item | Here | Left for real hardware |
|---|---|---|
| All-reduce time against size and rank count | measured, Gloo, 2 ranks (4 optional) | NCCL or nccl-tests on 2+ GPUs |
| Fit of alpha and B_bus | yes | repeat per topology and size range |
| Column/row-parallel layers and parity | yes, threads and two processes | the same layers on GPUs, in bf16 |
| Communication share of a step | measured on the toy step | profiler trace of a real model |
| Intra-node and inter-node link | derived grid only | two nodes |
| Source trace, TP part | questions in `report.md` section 7 | |

On GPUs, change the backend to `nccl`, move the tensors, and synchronize the device before each
clock read (Lesson 2.3). A GPU collective returns before it is finished. This package has not been
run on GPUs.

## Run

```bash
cd 20-distributed-inference/labs/lab-b-collective-tensor-parallel
python -m pytest tests -q
python experiments/run_measured.py      # writes results/<stamp>-measured-2ranks/
python experiments/run_link_grid.py     # writes results/<stamp>-link-grid/
```

If the processes hang at start on your machine, set `GLOO_SOCKET_IFNAME` to your loopback
interface (`lo` on Linux, `lo0` on macOS).

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
