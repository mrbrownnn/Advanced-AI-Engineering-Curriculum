# LAB C — Differential and Mutation Adequacy

**Hardware**: CPU
**Effort**: 3h (2h build, 1h analysis)

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lesson 16.4).

## The situation

A team compares two model versions, two ledger backends and two harness
revisions of a refund agent. "All eight agree, so ship it." You get the agent
(`fixtures/toolloop.py`, synthetic and rule-based), the contract (top of
`starter/oracle_toolloop.py`), the test suite the team has today
(`BASELINE_SUITE`) and the domain (`all_scenarios()`). Show what agreement and a
green suite do not tell them.

## PREDICT gate

Fill `report.md` §1-2 and commit before `experiments/run_adequacy.py`. The
hypothesis under test: mutation will expose at least one common-mode blind spot
missed by related differential targets on the seeded fault set. Before reading
`toolloop.py` closely, also predict the baseline mutation score.

## What to build (`starter/`, in this order)

1. `adequacy.py`: kill matrix, score, triage (equivalent, invalid, subsumed).
2. `f16_suite.py`: rebuild the Lesson 16.4 table on `../_shared/payments.py`.
3. `oracle_toolloop.py`: contract oracle and differential runner.
4. `mutants.py`: at least one live mutant for each of the eight operators, and
   the scenarios you promote after looking at survivors.

## Run

```bash
cd 16-falsification-engineering/labs/lab-c-differential-and-mutation
python -m pytest tests -q              # your starter/
python experiments/run_adequacy.py     # results/<stamp>-adequacy/{raw.jsonl,result.yaml}
```

## BREAK

- Make your oracle read only `episode.status`. Which mutants now survive?
- Run everything with `mock=True`. List the clauses that can no longer fail.
- Report only the mutation score. Then find a surviving or weakly killed mutant
  that moves money wrongly, and say why the score hid its severity.
- Add a mutant that raises an exception. Check it is counted as invalid.

## What this covers

Covered from §06: the 2 x 2 x 2 target cross with contract adjudication, shared
mock against faithful dependency, the eight mutation operators,
killed/equivalent/invalid/subsumed, score before and after promotion, method
overlap, common-mode misses, wall-time latency and model-call cost (in
`Episode.model_calls`; add it to your report). Not covered: real model versions
or a real backend. Run that on your own system for the mastery artifact.

## Submit

`report.md`, your `starter/`, the `results/` run you cite, the operator
registry, the differential matrix, the kill matrix before and after promotion,
and the gaps ranked by hazard.
