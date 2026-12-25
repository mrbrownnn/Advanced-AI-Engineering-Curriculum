# LAB C — Contradiction and Citation Audit

**Hardware**: CPU
**Effort**: 4.5h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lessons 10.4 and 10.5).

## Situation

An assistant tells an employee that the meal cap is 150 EUR. Ten mirrored wiki pages say so, and the answer carries a
citation. The policy owner's document says 90 EUR. You will build the two controls that were missing:
a conflict policy that can explain its choice or refuse to choose, and an audit that asks whether a citation
supports its claim rather than whether it exists.

## PREDICT gate

Fill in and commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build (`starter/`)

1. `conflict.py`: `resolve` applies the six rules of Lesson 10.4 and returns the answer, the sources, lower-tier
   dissent and a rule-by-rule trace. The lesson leaves some cases open (undated sources, what counts as a copy).
   The docstring declares one reading for this lab. Data: `fixtures/sources.py`.
2. `citations.py`: reference parsing, the multi-citation rule, the counts behind three ratios, micro and macro
   aggregation, and evaluator agreement. Data: `fixtures/answers.py`.

Start with the README tables. Fill them in by hand, then make the tests that quote them pass.

## Two experiments

- `run_conflicts.py` compares your policy with "newest wins" and "majority" on 2,000 synthetic histories.
  The truth comes from the hidden history, not from your rules, so your policy can be wrong. The sweep changes
  how often owners record what a new global rule means for a regional one.
- `run_citation_audit.py` scores the same answers with adjudicated labels and with two imperfect evaluators.

The scenario mix, the defect mix and the noisy judge's error rates are inputs. Compare policies and evaluators with
each other; do not quote the absolute rates.

## BREAK

- Feed `resolve` a future-effective rule without a `valid_from`. What happens, and which rule let it through?
- Build an answer with perfect correctness and poor completeness, and one with full coverage and no support.
- Find an evaluator whose aggregate looks right while its item labels are wrong.

## Run

```bash
cd 10-advanced-rag/labs/lab-c-contradiction-citations
python -m pytest tests -q
python experiments/run_conflicts.py
python experiments/run_citation_audit.py
```

## Covered here, and left to you

- **Covered:** authority, valid and publication time, scope, mirrors, deletes, equal-authority conflict; partial and
  multi-source support, broken references; evaluator agreement and abstention.
- **Not covered:** context order, and model memory disagreeing with context (both need a model).
- **Needs people:** independent adjudication. Label at least 30 real claim-citation pairs with a second person and
  score them with your `agreement`. The oracle here is exact only because the world is synthetic.

## Submit

`report.md`, your `starter/`, your adjudication table, and the `results/` directories you cite.
