# LAB A — Adaptation Decision Record

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lesson 19.1).

Do Lab B first. The experiment here imports your `lora.py` from it. The tests do not.

## Situation

A support bot fails in two ways. It quotes codes that changed last week, and it answers in
plain text where the ticket system needs a record. Someone proposes to fine-tune it for
both. You will try a prompt, retrieval, and a LoRA adapter, and write a decision record for
each failure class that the data could have proved wrong.

The toy model learned 40 facts before the update. Then 20 of them get new random codes that
nobody could guess. Training and generation are real, on a model of about 100,000
parameters. The retriever noise and **all prices are assumptions**.

## PREDICT gate

Read `fixtures/prices.yaml` and change what you disagree with. Then commit it together with
`report.md` sections 1-2, before you run the experiment.

## What to build

`starter/decision.py`:

1. The three cost formulas and the break-even volume.
2. `recall_at_k`, which counts only the current version of a document.
3. `paired_interval`, a bootstrap over facts. Four phrasings of one fact are not four facts.
4. The two verdict functions, with the falsifiers from §06.

Provided, read it: `starter/retriever.py`, a toy dense retriever over versioned documents.

## BREAK

The experiment runs these. Explain each result.

1. The index is updated by adding the new document without deleting the old one (`append`).
2. SFT learns each fact from one phrasing or from two, and is tested on two others.
3. The format adapter trains on short tickets only and is tested on tickets with a note.

Then change one price so that the format verdict flips, and say if that price is realistic.

There is no planted bug in this lab. Lab C has the one for this module.

## Coverage of the spec

| §06 item | Here | Left for a real model |
|---|---|---|
| 20 fact updates, RAG against retrained SFT | real training on the toy model | your documents and your model |
| Same evidence for both | both see the same 20 new codes | also check the wording of your evidence |
| Retrieval recall | simulated query noise | your retriever |
| Format validity | exact record match, by slice | your parser on real outputs |
| Tokens per request | toy tokens x 200, an assumption | your tokenizer |
| Training, re-gate, and index cost | assumed prices | your invoices and gate hours |

## Run

```bash
cd 19-model-adaptation/labs/lab-a-adaptation-decision-record
python -m pytest tests -q
python experiments/run_decision.py     # writes results/<stamp>-decision/ (about 10 s)
```

## Submit

`report.md` with two decision records, `starter/decision.py`, `fixtures/prices.yaml`, and
the `results/` directory you cite.
