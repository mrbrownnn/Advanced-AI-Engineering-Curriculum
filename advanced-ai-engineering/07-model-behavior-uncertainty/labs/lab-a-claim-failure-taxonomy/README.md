# LAB A — Claim-Level Failure Taxonomy

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lesson 7.1).

## The situation

An assistant answers questions about a small fictional city. A dashboard shows one
number: the share of "bad" answers. Nobody can act on it. Some bad answers repeat an old
price. Some invent a fact. Some cite the wrong source. Each needs a different fix by a
different team. You will label single claims against dated evidence, then measure what the
one-number view hides.

`fixtures/corpus.json` holds 13 hand-written outputs, already split into claims, and an
evidence store. Each evidence record has a validity period and an authority. The set
includes the hard cases from the spec: facts that changed, equal-authority sources that
conflict, several phrasings of one value, true claims without a citation, and prompts that
cannot be answered.

## PREDICT gate

Commit `report.md` §1-2 before you annotate or run any experiment. Write down the share of
failing responses you expect to need two or more different interventions.

## What to do

1. **Annotate blind.** Run `python fixtures/print_sheet.py` and write a one-page
   `annotation_guide.md`: the five labels, the date rule, the authority rule, and what you
   do when you cannot decide. Then run
   `python fixtures/print_sheet.py --template > my_labels.json` and fill in one label per
   claim: `supported`, `stale`, `contradicted`, `unsupported`, or `ambiguous`.
   Do this before you read `starter/taxonomy.py`, `tests/`, or `fixtures/labels.json`.
   The starter states this lab's label rule, so reading it first spoils the exercise.
2. **Build** `starter/taxonomy.py`:
   - `label_claim`, `citation_status`: the rule as code. Truth and citation are two axes.
   - `score_response`: precision, required-fact recall, causes, severity.
   - `cohen_kappa`, `evaluator_errors`: can people reproduce the label, and which failures
     does an automatic judge miss?
   - `hidden_by_response_label`: what the single label throws away.
3. **Measure.** `experiments/run_taxonomy.py` scores the corpus, compares two raters, the
   automatic judge and your `my_labels.json` with the adjudicated labels, then sweeps a
   synthetic corpus over response length and failure concentration.
4. **Adjudicate.** For each claim where you differ from `labels.json`, decide who is right
   and why, and update your guide. `adjudication_reason` has one entry per rater dispute.

## BREAK

- Find a cell in the sweep where the hypothesis is false: the response-level label hides
  nothing. State what kind of product is in that cell.
- Compare the two prompt families at the end of the run. One looks worse per response and
  better per claim. Which one would you ship, and which contract makes that the right call?
- Change one evidence record (its date or its authority) and rerun. Which labels flip?
  No model output changed.

## What this package covers

- Covered: evidence availability, knowledge date, answer length, claim precision and
  recall, contradiction, stale and unsupported claims, citations, omission, refusal,
  severity, agreement, adjudication, evaluator errors, intervention mapping.
- You must do on a real system: collect outputs from a pinned model and prompt, split them
  into claims, and have two people label them independently. The claim splitter is itself a
  source of error that this lab does not test. The two raters and the automatic judge in
  `labels.json` are written by hand, so their agreement says nothing about real raters.
- Domain and instruction compliance beyond citations and refusals are not varied here.

## Run

```bash
cd 07-model-behavior-uncertainty/labs/lab-a-claim-failure-taxonomy
python -m pytest tests -q                     # your starter/
python fixtures/print_sheet.py                # blinded annotation sheet
python experiments/run_taxonomy.py            # results/<stamp>-taxonomy/{raw.jsonl,result.yaml}
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md` (sections 1-2 committed first), `annotation_guide.md`, `my_labels.json` as it
was before adjudication, your adjudication notes, your `starter/`, and the `results/` run
directories you cite. Results are append-only.
