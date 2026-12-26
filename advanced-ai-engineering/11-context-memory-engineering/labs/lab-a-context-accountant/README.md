# LAB A — Context Accountant and Admission Gate

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lesson 11.1).

## Situation

A service sends requests to a model with a fixed context limit. It counts tokens with a quick rule,
characters divided by four. Some requests are rejected by the server, and some arrive with a tool
result whose call was trimmed away. You will build the part that decides what fits.

The tokenizer and the chat protocol are toys (`../_shared/toytok.py`; read its docstring first).
`toytok.server_usage` plays the role of the server's usage report.

## PREDICT gate

Commit `report.md` §1–2 before you run `experiments/run_admission.py`.

## What to build (`starter/`)

1. `counting.py`: an exact ledger per category, two heuristic counters, an error summary, and a margin
   measured per kind of content (a *stratum*, for example `chinese` or `json_tool`).
2. `admission.py`: atomic history groups, a protocol check, and `admit`, which drops whole units until the
   request fits or rejects it. The rules are in the docstrings and follow the Lesson 11.1 diagram.

Start with `test_counting.py`, then `test_admission.py`. The Lesson 11.1 ledger, its 30,000-token variant and
the Section 09 ledger are test cases (`fixtures/ledgers.json`). The README leaves open which units to drop
once the caps are met. The fixture settles this with `min_units`, which protects the newest history groups.

## MEASURE

`run_admission.py` calibrates margins on one set of messages and tests them on another. It compares five
policies. *Unsafe admit*: the policy says yes and the server would refuse. *False reject*: it says no and the
request would have fitted. It also applies margins fitted on tokenizer `toy-v1` to `toy-v2` traffic.

## BREAK

1. Planted bug: `starter/bugged_margin.py` is a colleague's margin model, shown as `team_margin`. It runs and its
   output looks reasonable. Find the bug by measuring, then fix it in the file. `tests/test_break.py` turns green.
2. Your own: undercount framing, drop single messages instead of groups, raise the reserve above the output limit,
   and move the limit by one token around an exact fit. Record what each does.

## Run

```bash
cd 11-context-memory-engineering/labs/lab-a-context-accountant
python -m pytest tests -q
python experiments/run_admission.py     # results/<stamp>-admission/{raw.jsonl,result.yaml}
```

## Covered here, and left to you

- Covered: counter, language, JSON/code/image shape, protocol and tokenizer revision, length, reserve; signed and
  absolute error, admission errors, protocol validity, unused margin, count time of the toy tokenizer. The only
  fallback is rejection with a reason.
- Left to you, on a real endpoint: compare your counter with the usage figures of one pinned tokenizer and API
  version. The error sizes in this lab come from toy rules and very small word lists. Do not reuse the margins.

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
