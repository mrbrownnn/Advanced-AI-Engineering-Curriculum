# LAB A — Evaluation Contract and Dataset

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 15.1, 15.2).

## The situation

A team wants to replace support assistant A with assistant B. You have graded outcomes
for both on the same items. The sample over-represents some kinds of request, users
contribute several rows each, some requests never returned, and someone would like to
drop a few inconvenient rows. Build the contract and the dataset manifest first, then
the estimate.

All data is **synthetic** (`fixtures/worlda.py`). The generator knows the true effect,
so your estimators can be scored against it.

## PREDICT gate

Fill `report.md` §1-2 and commit them before running anything in `experiments/`.

## What to build (`starter/`)

- `contract.py`: validate the predeclared contract, hash it, design effect.
- `dataset.py`: text normalization, near-duplicate similarity, leakage check, and
  `build_manifest`, which gives every item one fate and records why.
- `estimate.py`: cell-weighted and item-weighted estimates (they must agree), the wrong
  overlapping-slice sum for comparison, a user-level bootstrap interval, and a
  critical-slice gate.

The docstrings are the contract. Run the tests often.

## Scope

Covered here: decision, population, unit, boundary, estimand, thresholds, missingness,
target weights, deduplication, protected split, freshness, two overlapping tags (L, N),
one critical slice, and the injected faults of §06.

You still do by hand, in `report.md`: the coverage map and limitations register, and a
contract for a decision of your own. On real data you must also supply provenance,
licence and sampling probabilities. The toy items do not carry them.

## BREAK

`worlda.inject` can add exact duplicates, near-duplicates, stale items, leaked answers,
exclusion requests made after results, and one very heavy user. Each is chosen to
flatter B. For each, predict how far the naive number and your number move, then check.
Also break your own code: resample rows instead of users and watch the interval.

## Run

```bash
cd 15-evaluation-engineering/labs/lab-a-eval-contract-dataset
python -m pytest tests -q                # your starter/
python experiments/run_coverage.py       # results/<stamp>-coverage/{raw.jsonl,result.yaml}
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md`, your `starter/`, and the `results/` run directories you cite.
