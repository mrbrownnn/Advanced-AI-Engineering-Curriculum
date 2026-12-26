# LAB D — Stochastic Search and Fault Campaign

**Hardware**: CPU
**Effort**: 3h (2h build, 1h analysis)

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lessons 16.5, 16.6,
Incident 16.1).

**Reuses Lab A:** the campaign judges with your Lab A `oracle.py`, and you
minimize ledger cases with your Lab A `shrink.py`. Finish Lab A first. To shrink a
case with `crash_mid` or `dup_late`, pass `config=campaign_space.TARGET` and a
`domain=` function that allows those faults, and state that wider domain in the
ledger entry.

## The situation

A new build of the payment service is about to ship (`campaign_space.TARGET`).
You have a limited fault budget. A colleague wants risk-weighted search; another
wants coverage. Decide with evidence, report how often the failures happen
without pretending search results are production rates, and leave the test
environment clean.

The faults, costs, severity weights, policy weights and workload rates are fixed
in `fixtures/campaign_space.py` **before** any result. Do not tune them after
looking. A changed number is a new campaign.

## PREDICT gate

Fill `report.md` §1-2 and commit before `experiments/run_campaign.py`. The
hypothesis under test: a risk-weighted portfolio improves unique consequential
yield per declared cost over one coverage-maximizing baseline.

## What to build (`starter/`)

- `stats.py`: zero-failure bound, search budget, exact interval.
- `campaign.py`: coverage cells, the two policies, contained execution (blast
  radius, abort, cleanup, postcondition), the campaign loop, yield, protected
  workload sample, ledger entry. Read `fixtures/campaign_space.py` and
  `fixtures/sandbox.py` first.

`starter/bugged_replay.py` is a finished replay harness for the timing race of
Lesson 16.5. Use it, but check it.

## Run

```bash
cd 16-falsification-engineering/labs/lab-d-fault-campaign
python -m pytest tests -q              # your starter/
python experiments/run_campaign.py     # results/<stamp>-campaign/{raw.jsonl,result.yaml}
```

## BREAK

1. **The replay harness.** It runs, is reproducible and prints believable rates.
   It has one real bug. Find it by measurement, fix it in place, and show the
   before and after. `tests/test_break.py` passes once it is gone.
2. **Adaptive trials.** Put the failure fraction of your search cases into
   `zero_failure_upper` or `clopper_pearson` and call it prevalence. Compare with
   the protected workload sample. Say which assumption failed.
3. **Unsafe cleanup.** Run with `Sandbox(broken_cleanup=True)`. Then remove your
   postcondition check and show what the next case sees.

## What this covers

Covered from §06: discovery, confirmation and workload samples; transport,
duplicate-delivery, cancel-race and worker-crash faults, including the window
between acknowledgement and commit; abort and cleanup; k/n with exact intervals;
two policies on equal budgets; the ledger. Faults are simulated in one process:
there is no real network or worker, so recovery time and latency of a real system
are not covered. Wall time is reported as campaign cost only. Escapes need a
later release and are not measured here; list them as TODO_VERIFY.

## Submit

`report.md`, your `starter/`, the `results/` run you cite, the campaign manifest
(space, weights, budgets, seeds), a fault matrix, one full ledger entry per
cluster you promote, the cost/yield/escape report and the TODO_VERIFY list.
