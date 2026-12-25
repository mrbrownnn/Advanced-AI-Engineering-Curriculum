# LAB A — Manifest, Change Classifier, and Compatibility Gate

**Hardware**: CPU
**Effort**: 3h (2h implementation, 1h analysis)

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lesson 17.1, Incident 17.1 steps 1, 3-5).

## The situation

Your service changed and behaviour got worse. You have a log of which configuration
produced each response. You must say, honestly, what caused the change. Sometimes the
honest answer is "unknown" or "interacting".

## What to build (`starter/`)

| File | You write |
|---|---|
| `manifest.py` | canonical digest, field diff, change type |
| `gate.py` | request-validity checks per target, forced-change deadline |
| `attribution.py` | paired effect, verdict rules, which cells to replay |

`starter/world.py` is provided. It is a synthetic replay server: you choose the true
effects, so you know the right answer. It can also drift in a way no manifest records.
`fixtures/catalog.json` is a synthetic model catalog.

## PREDICT gate

Fill `report.md` §1-2 and commit **before** running anything in `experiments/`.

## Run

```bash
cd 17-harness-evolution/labs/lab-a-manifest-compat-gate
python -m pytest tests -q
python experiments/run_attribution.py
```

Every experiment writes `results/<stamp>-<name>/{raw.jsonl,result.yaml}`.

## BREAK

1. Seed an alias move, then a deprecated parameter, one at a time. If your gate passes
   either, it is incomplete.
2. Reproduce the A/A, B/A, A/B, B/B interaction. Delete one cell and check that your
   report refuses a single cause.
3. Add provider drift with a complete local manifest. Explain why the digest cannot
   help.

## What this covers of §06

- Covered: completeness of the manifest (missing field is refused), one-at-a-time versus
  joint changes, the listed change types, alias versus snapshot, causal classification.
- You measure yourself: **invalid-request rate caught pre-deploy** (write a small set of
  bad manifests and count), and **identity-reconstruction accuracy** (drop fields from
  logged manifests and count how often two different configurations become
  indistinguishable). The script gives one example only.
- Not covered: replay of a real endpoint. Write the manifest of one you know (§07 guided
  practice) and mark each field pinned, aliased or unlogged.

## Submit

`report.md` (sections 1-2 committed first), your `starter/`, and the `results/` run
directories you cite.
