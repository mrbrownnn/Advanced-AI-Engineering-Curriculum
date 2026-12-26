# LAB B — Effective-Context Phase Surface

**Hardware**: CPU
**Effort**: 4.5h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson 11.2).

## Situation

Two reader revisions both accept 65,536 tokens and both pass a short "find one fact" test. Your team wants one
number for "how much context we can use". You will measure whether one number exists.

The reader is a **simulation** (`fixtures/toy_reader.py`). It is not a language model. Use `ask(...)` as a
black box first. Read the mechanism part of its docstring only after your first surface, then explain what you saw.
What you learn here is the method: the design, the pairing, the intervals and the envelope.

## PREDICT gate

Commit `report.md` §1–2 before you run `experiments/run_surface.py`.

## What to build (`starter/`)

1. `prompts.py`: a full crossed design, a check that finds confounded designs, and `assemble`, which places the
   evidence at a chosen token depth while everything else stays the same.
2. `analysis.py`: four outcomes per trial, Wilson intervals, the surface, an interaction estimate with a paired
   bootstrap, and the envelope (the longest length that is safe at every tested position).

The five tasks come from `fixtures/tasks.py`: `lookup` (one fact), `hop` (two linked facts), `sum` (four facts),
`latest` (the last of four updates, as in a long dialogue or changing state), and `no_answer`.

## MEASURE

`run_surface.py` crosses length, position, task, distractors and revision, with the same 40 seeds in every cell.
A distractor is a line that shares two of three key parts with the evidence. There are 0, 8, or 1 per 1,000 tokens.
The last level grows with the prompt, as related text does in a real corpus.
`no_answer` has no evidence, so its five position columns repeat one measurement: n is 40 there, not 200.

## BREAK

The last table shows a confounded design: short prompts have the evidence last, long prompts have it first. State
the wrong conclusion that this design supports, and the cells that refute it. Then make one more design that
`is_crossed` rejects, and show what it gets wrong.

## Run

```bash
cd 11-context-memory-engineering/labs/lab-b-effective-context-surface
python -m pytest tests -q
python experiments/run_surface.py       # results/<stamp>-surface/{raw.jsonl,result.yaml}
```

## Covered here, and left to you

- Covered in simulation: length, position, distractor count and density, number of facts, hops, aggregation, state
  updates, no-answer, revision; success, abstention, invented answers, tokens, formula latency.
- Not covered: code tasks, distractor similarity as a variable, prompt revisions, cost in money and protocol
  failures. The evidence lines are always next to each other.
- Left to you, on a real model: replace `ask` with a call to one pinned model and repeat a smaller grid. Only that
  run supports a claim about a model.

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
