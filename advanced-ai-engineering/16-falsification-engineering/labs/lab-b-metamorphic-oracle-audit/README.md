# LAB B — Metamorphic Oracle Audit

**Hardware**: CPU
**Effort**: 3h (2h build, 1h analysis)

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson 16.3).

## The situation

A colleague files many bugs against a retrieval service: "I changed something
harmless and the answer changed." Some are real. Most teams cannot tell which.
You get the service (`fixtures/retrieval.py`, synthetic: an exact index, a toy
approximate index and three releases of the scorer) and six candidate relations.
Decide which relations are sound, write validators that read **inputs only**, and
measure how many false alarms the validators prevent.

Not every release is correct. No relation is guaranteed to notice.

## PREDICT gate

Fill `report.md` §1-2 and commit before `experiments/run_audit.py`. The
hypothesis under test: separating transformation validity from output
adjudication rejects at least one plausible but invalid relation.

## What to build

`starter/relations.py`: relation cards, `check_mr_k` (the Lesson 16.3 table is
in `fixtures/mr_k_cases.json`), a transformation, an input validator, an output
relation per name, and the two-stage `adjudicate`.

## Run

```bash
cd 16-falsification-engineering/labs/lab-b-metamorphic-oracle-audit
python -m pytest tests -q             # your starter/
python experiments/run_audit.py       # results/<stamp>-audit/{raw.jsonl,result.yaml}
```

## BREAK

- Move the `nested_prefix` check into `validate`. Which verdict can MR-K no
  longer return, and why is that a failure of the relation?
- Run the unsound relations with `validate_inputs=False` and file the "bugs".
  Put each in a false-positive taxonomy (your categories).
- Find the release defect that no relation reports. Write the check that does
  report it, and say why that check is not a metamorphic relation.

## What this covers

Covered from §06: five or more relations with preconditions, including
invariance, directional, equivariant and invalid ones; MR-K with its validator on
exact and approximate indexes; the corpus-growth counterexample; scorer version
and index-seed repeats; latency (wall time) and cost (call count is yours to
add). Not covered: model or LLM-judge versions. There is no judge here. Do that
part with your own system and label it as such.

## Submit

`report.md`, your `starter/relations.py` (relation cards and validators), the
`results/` run you cite, one violation example per sound relation that fired, and
a surviving-risk paragraph.
