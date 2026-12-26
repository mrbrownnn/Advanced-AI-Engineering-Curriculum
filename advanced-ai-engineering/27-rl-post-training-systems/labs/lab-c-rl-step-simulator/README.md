# LAB C — RL Step Simulator: Long Tails, Placement, and Staleness

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lessons 27.5-27.6).

## Situation

You have 16 GPUs. An RL step generates 128 responses, trains on them, and copies the new
weights back to the generators. A few responses are very long, and everyone waits for
them. Three layouts are on the table: share all GPUs in turns, split them into two pools,
or split them and let generation and training overlap. You will build a simulator that
says where the time goes, and how old the samples are when the trainer uses them.

**Everything here is simulated.** Rates, update time, and bandwidths are assumptions in
`world.Config`. A speedup is a result about those numbers, not about any system. The
simulator says nothing about learning quality.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/accounting.py`: the closed forms (generation time, slot utilization, stage
   table, weight copy time, AReaL's admission rule, the soft length penalty).
2. `starter/simulator.py`: `run_sync` for both synchronous layouts, then `run_async`, then
   the split of lag into generation and waiting staleness. Draw the schedule of
   `test_async_by_hand` on paper before you write `run_async`.

Provided, read it: `world.py` has the settings, the synthetic lengths, the records, and the
window metrics.

Three modelling choices to know about:

- The trainer takes the trajectories that *finished* first. AReaL's rule limits when a
  trajectory may *start*. The README does not fix the consumption order, so this is an
  assumption of the lab.
- Update time is constant. It does not depend on the lengths in the batch.
- A truncated response keeps its place in the batch and trains with weight 0 (filtering).

## BREAK

1. Make all lengths equal (`equal` in `run_staleness.py`). What is left of the asynchronous
   gain against the split layout? And against the shared one?
2. Make the link slow (`run_controls.py`). At which bandwidth does the synchronous split
   layout clearly lose to the shared one? Did it ever win?
3. Try to falsify CLM-041: does trainer utilization rise from eta = 0 to eta = 1? Does it
   keep rising? Compare the runs in which the trainer is the bottleneck.

## Coverage of the spec

| §06 item | Here | Left for a real system |
|---|---|---|
| Three layouts, eta in {0, 1, 2, 4, 8} | simulated | measured stage timers |
| Length tail, GPU split, bandwidth, push interval, length cap | one factor at a time | combinations; B (change `Config.batch`) |
| Slot utilization, busy fractions, samples/s, lag histogram | yes | the same from your logs |
| Decode rate that rises as a batch drains, reward time, prefill | not modelled | Module 04 |
| Length-dependent update time | not modelled | your trainer |

## Run

```bash
cd 27-rl-post-training-systems/labs/lab-c-rl-step-simulator
python -m pytest tests -q
python experiments/run_staleness.py     # tails x layouts x eta
python experiments/run_controls.py      # link, split, cap, push interval
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
