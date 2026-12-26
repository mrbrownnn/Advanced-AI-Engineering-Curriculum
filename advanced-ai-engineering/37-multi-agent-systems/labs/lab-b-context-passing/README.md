# LAB B — Context-Passing Regimes and Seeded-Fact Recall

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lessons 37.2, 37.3).

## Situation

Every time one agent hands work to another, something is read again or something is lost.
You will run the same worker traces through five passing rules and count both. Each worker's
tool output holds seeded facts such as `FACT-07=4812`, so "was it lost?" is a string check.

The workers, the summarizer and the writers are scripted (`starter/transcript.py`).
**Everything is a simulation.**

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`. Rank the five
regimes by input tokens and by fact recall, and predict the writer conflict rates.

## What to build (`starter/`)

1. `regimes.py`: the five regimes, the Lesson 37.3 token formulas, the tool filter, and
   two evidence measures. The module docstring is the contract.
2. `conventions.py`: what each writer reads, a deterministic conflict checker, and the rate.

## BREAK

1. Apply `remove_all_tools` before the writer cites. The facts are still readable. Can any
   citation still be checked?
2. Find a setting where the parallel isolated writers do not conflict more than the others.
   What does that say about the conflict hypothesis on your own task?

## Source trace (TRACE part)

Map each regime to the pinned code and answer in `report.md`, section 7. Use
`openai/openai-agents-python` at `d68961657843c7d81dfc25834484f8aac2957eb3` and
`langchain-ai/langgraph-supervisor-py` at `88859b34017ac3569bbd4a3092c7e77593a0a960`.
Start from the symbols in Lesson 37.2: `execute_handoffs`, `input_filter`,
`nest_handoff_history`, `remove_all_tools`, `Agent.as_tool`, `create_supervisor`,
`output_mode`. Mark each finding static or executed, and generalizable YES, NO or PARTIAL.

## Coverage of the spec

| §06 item | Here | Not covered |
|---|---|---|
| Five regimes, rounds, trace size, summary length | yes | real transcripts and tokenizers |
| Input tokens per call and per task, verbatim recall | yes | whether a model uses what it reads |
| Writers, decision log, conflict checker | yes (scripted) | conflicts a string checker cannot see |
| Task success | recall = 1 and no conflict stand in for it | graded real answers |
| Pinned implementation mapping | your trace | running the pinned code |

## Run

```bash
cd 37-multi-agent-systems/labs/lab-b-context-passing
python -m pytest tests -q
python experiments/run_regimes.py      # results/<stamp>-regimes/
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md` (sections 1-2 committed first), your `starter/`, and the `results/` directory
you cite.
