# LAB A — Placement Plan, Router, and Failure Domains

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 20.1 and 20.6).

## Situation

You have one synthetic 70B model and a cluster. First decide how many GPUs one replica
needs. Then decide how requests reach the replicas. Then break a GPU and see what the
fleet loses. **Every time and rate here is simulated** from assumed numbers.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

Work in this order. Each file has its own test file.

1. `starter/placement.py`: memory fit, legal TP degrees, and the failure-domain formulas.
2. `starter/router.py`: least loaded, affinity, and load-bounded affinity.
3. `starter/fleet.py`: the five event handlers at the bottom. The clock, the event queue
   and the routing step are provided. Read the model at the top of the file first.
4. `starter/metrics.py`: goodput and p99.

`starter/trace.py` is provided. It makes the requests. `fixtures/plans.yaml` holds the
three plans and their assumed rates.

The hard part is `on_fault`. Events that were scheduled before the fault are still in the
queue after it. The tokens that a client already has must not be sent twice, but their KV
must be computed again.

## Experiments

- `run_routing.py`: policy x prefix skew x load, three seeds. One replica needs 175 ms for a
  prefix miss and 25 ms for a hit.
- `run_faults.py`: one fault and one straggler under three plans for 32 GPUs. The fleet is
  first saturated, to measure lost capacity. Then all plans get the same demand.

## BREAK

1. Find a prefix distribution and load where pure affinity beats bounded affinity. State the
   condition, and report every seed, not only the mean. If your sweep has none, report the
   sweep as bounded evidence.
2. Change `slack` and `bound` in `run_routing.py`. Does your answer to 1 survive?
3. Fault the home replica of the hottest prefix. Compare the recovery with a random replica.

There is no planted bug in this lab. Lab D has one.

## Coverage of the spec

| §06 item | Here | Left for you or for a real fleet |
|---|---|---|
| Placement plan | arithmetic on logical payloads | measured footprint and headroom |
| Router, prefix skew, load | experiment 1 | real prefix lengths and your traffic |
| Replica count and group size | experiment 2 | measured rate for each group size |
| Fault and straggler | experiment 2, one at a time | correlated faults (node, switch) |
| Recovery time | detection + reload, assumed | measured detection, reload and warmup |
| Prefill/decode interference | not modelled | Lab D |

## Run

```bash
cd 20-distributed-inference/labs/lab-a-placement-router-faults
python -m pytest tests -q
python experiments/run_routing.py     # writes results/<stamp>-routing/
python experiments/run_faults.py      # writes results/<stamp>-faults/
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
