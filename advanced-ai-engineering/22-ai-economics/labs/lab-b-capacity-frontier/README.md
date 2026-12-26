# LAB B — Build-versus-API Capacity Frontier

**Hardware**: CPU
**Effort**: 3.5h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lessons 22.2 and 22.6).

## Situation

A team wants to know from which monthly volume self-hosting beats an API. The
answer depends on how many replicas the peak needs, which moves in whole steps.
You will measure the sustainable rate of one replica under a latency SLO, build
the cost model, and find every volume where the winner changes.

Prices are **synthetic**. The fleet is a **simulation** (`starter/fleet_sim.py`,
provided); its latencies are not measurements of any real server.

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/run_frontier.py`. The claim to
test: the first self-hosting win moves to higher volume as peak-to-average ratio
(PAR) rises (**H**, `CLM-026`).

## What to build (`starter/`)

- `slo_capacity.py`: nearest-rank P95 and a search for the highest rate that meets
  the SLO. This is your `mu`.
- `capacity.py`: replicas, monthly cost, utilization, capacity margin, cost per
  successful task, exact winning volume intervals, and flip points for one input.

The cost model uses `mu = 2.0` from Lesson 22.2 so you can check the worked
example. The experiment also plugs your simulated `mu` into a peak check.

## Covered here, and left to you

Covered: volume, PAR, headroom, redundancy, `mu`, fixed cost, replica price,
success; replicas, utilization, margin, fully loaded cost per success, flips.

Left to you: measuring `mu` on a real server with your own workload, contract
minimums, lead time and capacity during failures.

## BREAK and FALSIFY

1. Sweep across replica boundaries. Find a volume range where more traffic turns a
   win into a loss. Say which assumption causes it.
2. Sweep PAR in small steps, not only 1.5, 3 and 4. Does the first win move at
   every step? Is there a PAR at which self-hosting never wins?
3. Compare your flip points for fixed cost and PAR at 8M tasks/month (self-hosted
   success 0.915, rival 0.002582 USD per success) with Lesson 22.6. Report any
   difference and the assumption that explains it.
4. Falsifiers: the first win does not rise with PAR, or self-hosting wins at the
   lowest volume. Try to reach each one by changing inputs.

## Run

```bash
cd 22-ai-economics/labs/lab-b-capacity-frontier
python -m pytest tests -q              # your starter/
python experiments/run_frontier.py     # results/<stamp>-frontier/{raw.jsonl,result.yaml}
```

## Submit

`report.md` (sections 1-2 committed first), your `starter/`, a plot of replicas,
utilization and cost per success against volume, and the `results/` directories
you cite.
