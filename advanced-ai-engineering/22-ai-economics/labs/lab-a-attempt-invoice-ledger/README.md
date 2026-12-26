# LAB A — Task, Attempt, Usage, and Invoice Ledger

**Hardware**: CPU
**Effort**: 3h (source trace separate)

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 22.1 and 22.3).

## Situation

A gateway dashboard reports a cost per call. The provider's invoice says something
else, and many tasks never succeed. You must join tasks, attempts, usage and invoice
lines, report cost per successful offered task, and explain the difference in money.

All prices and traffic are **synthetic**. The gateway behaviour is a model of the
description in Lesson 22.3; it is not the library's code and nothing here calls it.

## PREDICT gate

Commit `report.md` §1-2 before running `experiments/run_ledger.py`. Also write your
predicted logged cost for each of the five cases in `fixtures/trace_cases.json`
(do this before reading `tests/test_pricing.py`, which holds the answers).

## What to build (`starter/`)

- `pricing.py`: price one usage block; model the gateway's zero-cost paths.
- `ledger.py`: append-only ledger, one terminal outcome per offered task.
- `reconcile.py`: split invoice minus gateway into named causes; unit costs.
- `retries.py`: attempts and success for a mix of easy and hard tasks.

Provided: `records.py` (types) and `workload.py` (seeded traffic and provider bill).
Money is `decimal.Decimal` throughout. Do not use floats for money.

## Covered here, and left to you

Covered: retry cap, failure correlation, rejection rate, partial streams, price-map
completeness, offered/accepted/success counts, attempts, gateway estimate, invoice
residual, cost per success, and the five fixtures.

Left to you: the static trace of the pinned LiteLLM commit (README §05), and any
comparison with a real invoice. Label what you read as static observation and what
you ran as synthetic.

## BREAK and FALSIFY

1. Build a complete, no-retry, no-failure workload where the gateway per-call cost
   and the cost per successful task are equal. Show it.
2. Find a setting where per-call gateway cost is **higher** than reconciled cost per
   success. What does that say about the hypothesis as worded?
3. The hypothesis fails if the full ledger cannot explain the residual. Add an
   unlabelled adjustment line and report it honestly.

## Run

```bash
cd 22-ai-economics/labs/lab-a-attempt-invoice-ledger
python -m pytest tests -q              # your starter/
python experiments/run_ledger.py       # results/<stamp>-ledger/{raw.jsonl,result.yaml}
```

## Submit

`report.md` (sections 1-2 committed first), your `starter/`, and the `results/` run
directories you cite. Results are append-only.
