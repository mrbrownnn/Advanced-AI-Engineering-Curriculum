# LAB D — Adaptive Budget Controller Under Cost and SLO

**Hardware**: CPU
**Effort**: 5h

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lessons 6.5 and 6.6).

**Artifact reuse:** `policy_eval.py` imports `workpath.py` from your Lab B `starter/`. Finish
that file first, or the ledger and replay tests will fail.

## The situation

Requests can go to one of five strategies: `direct`, `sequential`, `parallel3`, `parallel6`,
or `search4` (four candidates and a verifier). The product team wants a router that spends
more on hard requests. You must decide which features it may use, choose routes under an
average budget, and show that the gain is not just extra spend.

`fixtures/workload.py` is a synthetic request log. It stores the outcome of every strategy
for every request, so you can replay any policy. `fixtures/serving.py` is a small event
simulator with a queue, a deadline and cancellation.

## PREDICT gate

Commit `report.md` sections 1-2 before you run `experiments/run_controller.py`. Fix the
largest accuracy drop you accept in a group (`--max-group-drop`) and the `--deadline`.

## What to build (`starter/`)

1. `stopping.py`: the exact early stop for plurality votes. The tests compare it with every
   possible continuation.
2. `router.py`: the feature audit, the value table, and the route choice under a budget.
   The audit must follow each feature's lineage back to its roots. A timestamp alone does
   not show a leak.
3. `policy_eval.py`: work and critical path, replay, the strongest feature-free baseline, a
   comparison that refuses credit at unequal budgets, and SLO metrics.

README checks in the tests: 10.7 accelerator-seconds with paths of 3.7 and 5.7 s; replay
accuracy 0.712, 0.760, and 0.772 at a larger budget.

About the baseline: a policy without features may still flip a coin between two strategies,
so it can hit any budget. Compare against the best such mix, not against one convenient
uniform setting.

## Run

```bash
cd 06-reasoning-test-time-compute/labs/lab-d-adaptive-budget-controller
python -m pytest tests -q
python experiments/run_controller.py --max-group-drop 0.02 --deadline 8
```

The run prints the feature audit; one row per router, budget and population; the ledger of
each route; the loaded test; and the votes saved by early stopping. `p95=inf` means that
more than 5% of requests were cancelled.

## BREAK

1. **Leakage.** One router uses `catalog_tag`, which is available 1 ms after arrival. Compare
   its gain with the `proxy` router. How would you have noticed without the audit?
2. **Shift.** The `shifted` rows come from a later period. The `leaky catalog_tag` router
   does not lose its gain there. Why does that make it look even better, and why is that wrong?
3. **Groups.** Follow group `g1` through the route ledger: at the same bin, are its requests
   as hard as those of `g0`? What does that do to its accuracy?
4. **Load.** Compare the policies at steady and bursty traffic with the same mean rate. When
   does `direct` deliver more correct answers per second, and what did the others spend?

## Covered here, and left to you

- Covered: features, budgets, five strategies, load, deadline, routing and ledger per route,
  equal-budget replay, leakage audit, shift, bursts, subgroup effects, cancellation waste,
  and SLO-goodput. Set the resource envelope with `--workers`.
- Yours: a routing confusion table (use `Request.hidden` only for this), the canary and
  rollback design, and the operational limits. On a real service you also need an
  exploration or replay plan, because a real log holds only the strategy that ran.

## Submit

`report.md` (sections 1-2 committed first), your `starter/`, and the `results/` you cite.
