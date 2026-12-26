# LAB C — Forward-Only Pipeline, Expert Skew, and Context Blocks

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lesson 20.4).

## Situation

Three ways to split a model have a neat formula in Lesson 20.4. You will build a small simulator
for each, without using the formula inside it, and then look for the workload where the formula
stops being true. **Everything here is simulated.** All times are assumed inputs.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

The three files are independent. Each has its own test file.

1. `starter/pipeline.py`: the ring formula, an event simulation of the ring, and the measurement of
   its steady state. Decode has a dependency: a batch cannot start its next step until its last
   token is back at stage 0.
2. `starter/experts.py`: load per rank, slowdown, and a greedy choice of redundant copies.
3. `starter/context_ring.py`: block exchange around a ring that overlaps with compute.

`starter/workloads.py` is provided. It makes skewed expert assignments and mixed work.

Start with paper. `test_first_steps_by_hand` has two stages and two batches. Draw it before you
write `simulate_ring`.

## Experiments

- `run_pipeline.py`: fixed stage times against the formula, one-shot prefill, then mixed work.
- `run_experts.py`: copies are chosen on one batch. They are tested on that batch and on a batch
  where other experts are popular.
- `run_context.py`: block size against link bandwidth, for one attention layer.

## BREAK

1. Mixed work: some batch-steps carry a prefill chunk. Show where the formula with the mean stage
   time fails, and by how much. Then find the two extremes where it is right again.
2. Expert drift: the hot experts change and the copies stay. What are the copies worth now?
3. Make one rank of the context ring slow. Which ranks stall, and which do not?

There is no planted bug in this lab. Lab D has one.

## Coverage of the spec

| §06 item | Here | Left for you or for real hardware |
|---|---|---|
| Decode ring, one-shot prefill | simulated | per-stage busy time of a real runtime |
| Stages, stage times, hops, batches in flight | experiment 1 | your model's layer times |
| Skew and redundant experts | experiment 2 | real routing traces; all-to-all time |
| Context ring, block size, bandwidth | experiment 3 | causal masks, which make the ranks unequal |
| Mixed prefill and decode | experiment 1 | a real scheduler that places the chunks |

## Run

```bash
cd 20-distributed-inference/labs/lab-c-pipeline-experts-context
python -m pytest tests -q
python experiments/run_pipeline.py     # writes results/<stamp>-pipeline/
python experiments/run_experts.py      # writes results/<stamp>-experts/
python experiments/run_context.py      # writes results/<stamp>-context/
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
