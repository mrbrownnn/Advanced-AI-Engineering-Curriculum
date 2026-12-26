# LAB A — Generators, State Machines, and Shrinking

**Hardware**: CPU
**Effort**: 3h (2h build, 1h analysis)

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 16.1, 16.2).

## The situation

A payment service sometimes pays twice. You get the service
(`../_shared/payments.py`, a small synthetic model of fixture F-16) and some
traces (`fixtures/traces.py`). Your job: find the failure, shrink it to the
smallest **valid** trace that fails for the **same reason**, and say what your
search never tried.

The service has more than one known fault. Do not fix it in this lab.

## PREDICT gate

Fill `report.md` §1-2 and commit before you run `experiments/run_search.py`.
The hypothesis under test: constructive generation plus signature-aware
shrinking improves valid boundary reach and replayable minimization over
filter-heavy generation on this domain.

## What to build (`starter/`, in this order)

1. `oracle.py`: the receiver-side oracle and failure signature. Lab D
   reuses this file.
2. `generators.py`: `in_domain`, a constructive generator, a support report.
   The naive generator you compare against is `fixtures/unconstrained.py`.
3. `shrink.py`: signature-preserving shrinker with a log of every rejection,
   the naive shrinker, and replay.
4. `machine.py`: the same model as a Hypothesis rule-based state machine with a
   pinned seed.

Before coding, write the contract in `report.md`: schema, authorization,
cancellation, retry and effect rules, and at least three non-claims.

## Run

```bash
cd 16-falsification-engineering/labs/lab-a-generators-and-shrinking
python -m pytest tests -q            # your starter/
python experiments/run_search.py     # results/<stamp>-search/{raw.jsonl,result.yaml}
```

## BREAK

Make each of these happen and record what your report shows:

- invalid over-generation: drop one domain rule from your constructive generator;
- heavy filtering: read the rejection rate of the naive generator;
- rare transition: find the cell in `BOUNDARY_CELLS` with the fewest hits;
- correlated choices: make both attempts always get the same fault. What can no
  longer be found?
- nondeterminism: part 3 of the experiment. Why does the shrinker stop early?
- a shrinker that changes failure identity: change `shrink` to accept any
  violation and compare the signatures before and after.

## What this covers

Covered from §06: generator design, shrink order, nondeterminism, fault
boundary; reach, rejection rate, unique failures, shrink validity and ratio,
predicate calls, replay, cost (wall time). Not covered: concurrent action
topology (steps are sequential) and stale-version actions. Schema and
authorization appear only as domain rules (amount range, opened account), not as
oracle invariants: write them in your contract. All numbers describe
this toy model only. The pinned Hypothesis source trace is the separate §09
artifact.

## Submit

`report.md`, your `starter/`, and the `results/` run you cite, with the support
table, one original and minimized trace, the shrink log, the replay count and
your non-claims.
