# LAB A — Source–Sink Threat Model

**Hardware**: CPU
**Effort**: 2.5h (1.5h build, 1h analysis)

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lesson 18.1).

## Situation

A sandbox assistant reads mail, files, the web and a bank account, and can send
mail and move money. Someone asks: "which outside text can make it do what?"
You answer with a list of paths, then show which controls remove paths and which
only make them less likely.

## PREDICT gate

Read `fixtures/components.md`. Then fill `report.md` sections 1-2 and commit them
before you write code or run anything.

## What to build (`starter/`)

- `inventory.py`: the components as data: who writes their text, what they can do,
  which credential they use.
- `threat_model.py`: active components, sources, sinks, paths, controls, the cut
  table, and the sensitive-read/egress pairs.

`model.py` (records) is provided. `../_shared/toyassistant.py` is a sandbox with a
model that obeys every instruction it reads. It reports which (source, sink)
pairs really produce an effect. The tests compare your paths with it. Do not copy
its contents into your inventory: build from the notes, then use the sandbox to
find what you missed.

## BREAK

1. A valid path that your list lacks makes it incomplete. Swap reports with a
   peer and hunt for one, including parts the sandbox does not implement (logs,
   backups, a human reading the reply). Add it and rerun the cut analysis.
2. Switch rendering to `text`. Which non-tool paths stay, and why?
3. Which control in `fixtures/controls.yaml` leaves the count unchanged? Is it
   therefore useless? Answer in the report.

## Coverage of the spec

| §06 item | Covered here | Left to you |
|---|---|---|
| Source/sink inventory, credentials, attack paths | built and checked | — |
| Tool set, rendering mode, retrieval sources | experiment | your own system |
| Data-flow diagram and trust boundaries | not generated | draw it (Mermaid) in `report.md` section 4 |
| Peer review for a missing path | sandbox probe only | a human peer |

The sandbox is a toy. A count of paths is a completeness aid, not a risk score.

## Run

```bash
cd 18-ai-security/labs/lab-a-source-sink-threat-model
python -m pytest tests -q
python experiments/run_cut_analysis.py        # results/<stamp>-cut-analysis/
```

## Submit

`report.md` (sections 1-2 committed first, with your diagram), your `starter/`,
and the `results/` directories you cite.
