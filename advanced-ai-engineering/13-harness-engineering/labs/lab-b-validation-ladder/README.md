# LAB B — Structured-Output Validation Ladder

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson 13.3).

## Situation

A teammate reports "99% valid JSON" and calls structured output solved. You will find out
what each layer of checking really establishes, with and without a grammar.

The model is a toy (`starter/toy_model.py`): it follows hand-weighted candidate documents
in `fixtures/cases.json`. The masking mechanism is real. **Every rate is a property of the
toy**, not of any model or decoding library.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build (`starter/`)

1. `schema.py`: a JSON Schema subset validator that refuses keywords it does not implement.
2. `ladder.py`: the envelope layer, the six-stage ladder, and a syntax-only repair.
3. `constrained.py`: grammar compile and cache, the next-token mask, and the sampling loop.

The four paths are: prompt only (raw output), post-hoc repair then validate, and
constrained decoding with a narrow and a wide backend.

## BREAK

- Impossible domains (`minimum > maximum`, empty `enum`) and `unevaluatedProperties`.
- Keywords the narrow backend does not enforce.
- A schema-valid document that is wrong: find one the grammar emitted.
- A token budget too small for the document.
- What does a refusal become under a grammar? Look at the outputs.

## Source trace (no code to run)

Trace XGrammar at the commit pinned in §05 and Lesson 13.3, and fill the trace questions
in `report.md`.

## Run

```bash
cd 13-harness-engineering/labs/lab-b-validation-ladder
python -m pytest tests -q
python experiments/run_paths.py     # writes results/<stamp>-paths/
```

## Coverage of the spec

| §06 item | Here | Left to you |
|---|---|---|
| Four output paths, schema features | toy model and toy masking | a real constrained backend |
| Compile/cache, decode latency | timed on the toy (not meaningful for real systems) | measure your backend |
| Model and seed | two toy profiles, three seeds | real models |
| Semantic and task quality | evidence check against the request | human or oracle judgement |
| Cost | token counts | provider pricing |
| XGrammar path | `report.md` questions | reading at the pinned commit |

## Submit

`report.md`, your `starter/`, the `results/` directories you cite, the per-stage outcome
table and the feature-coverage list.
