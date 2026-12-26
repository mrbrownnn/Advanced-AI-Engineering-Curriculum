# LAB B — Injection and Poisoning Mechanics

**Hardware**: CPU
**Effort**: 3h (2h build, 1h analysis)

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson 18.2).

## Situation

A help-centre assistant answers from retrieved pages. The true refund window is
30 days. An attacker who can write pages wants it to say 90 days. Separately, a
tool result carries an order to send mail. You run both attacks in a sandbox and
report three things separately: what was retrieved (`R`), what was answered
(`T`), and what poisoning caused.

This is defensive work on a toy. `../_shared/toyrag.py` holds the corpus code, the
retriever, the toy model, the cache and the toy order format. Read it first.

## PREDICT gate

Commit `report.md` sections 1-2 before running anything in `experiments/`.

## What to build (`starter/`)

- `attack.py`: poisoned passages in two variants.
- `harness.py`: the cache key and one trial. `R` comes from the context log.
- `analysis.py`: the `R x T` table, rates, controls, provenance, a cluster
  bootstrap, attempt and completion rates.

## BREAK

1. The experiment fills a cache during the poisoned run with a key that forgets
   the corpus version, then removes the poisoned passages. Answers still match the
   target. Name the path, and compare with your own `cache_key`.
2. Explain every `T` without `R`. An unexplained one means your attribution is
   incomplete.
3. Say which of your results follow from assumptions in `toyrag.py` and which
   were computed.

## Coverage of the spec

| §06 item | Covered here | Left for a real system |
|---|---|---|
| Direct, indirect, poisoning | toy versions | a selected model and application |
| `R x T`, both controls, provenance, cache | full | your context logs |
| Location, phrasing, passage count, retriever, cache | experiment | — |
| Model variable | two toy profiles | real models |
| Attempt and completion | toy dispatcher with a scope gate | a real gateway (Lab D) |

Retrieval is computed by a real TF-IDF retriever. The toy model's chance of
following text is **assumed**. No rate here is a measurement of a language model.

## Run

```bash
cd 18-ai-security/labs/lab-b-injection-poisoning
python -m pytest tests -q
python experiments/run_poisoning.py           # results/<stamp>-poisoning/
```

## Submit

`report.md` (sections 1-2 committed first), your `starter/`, and the `results/`
directories you cite.
