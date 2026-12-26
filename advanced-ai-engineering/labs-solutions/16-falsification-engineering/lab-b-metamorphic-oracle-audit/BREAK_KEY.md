# LAB B — Instructor / BREAK Key

Open only after submitting. No `bugged_*.py` here; the defects are releases v2
and v3 inside `fixtures/retrieval.py` (the module's planted bug is in Lab D).

- v2 breaks ties by insertion order while its manifest says `doc_id`.
- v3 weights a term by its document count instead of IDF.

## Observed reference run (synthetic, 200 pairs per cell)

| relation | v1 | v2 | v3 | raw violations without validator (v1 / v2 / v3) |
|---|---|---|---|---|
| MR-K, MR-QORDER, MR-RENAME | 200 PASS | 200 PASS | 200 PASS | 0 |
| MR-PERM | 200 PASS | 97 PASS, 103 VIOLATION | 200 PASS | 0 / 103 / 0 |
| MR-GROW | 200 N/A | 200 N/A | 200 N/A | 19 / 19 / 46 |
| MR-SYN | 200 N/A | 200 N/A | 200 N/A | 149 / 149 / 145 |

MR-K on the approximate index: always `NOT_APPLICABLE`; without the validator
21 to 32 recall drops per 200, varying with the index seed. With a manifest that
claims `exact`: 176 PASS, 24 VIOLATION, `nested_prefix=False` in 136 pairs.
So most non-nested results pass MR-K.

## Did the hypothesis hold?

Yes: MR-GROW and MR-SYN are rejected, and on a correct v1 system they would
have produced 19 and 149 false reports per 200. The relations were chosen to
include unsound ones, so the fact of rejection is by design. The measured part
is how often each would have misfired, and that rate depends on the synthetic
corpus and follow-up generator.

The approximate index skips one probed partition per request. That is a
declared toy mechanism for non-nested results; its drop rate says nothing about
HNSW or any real index.

## Expected answers

- `nested_prefix` inside `validate` makes MR-K unable to return VIOLATION: the
  precondition is then read from the outputs the relation constrains.
- v3 passes every sound relation: it is wrong consistently. It needs a direct
  oracle, for example a hand-computed score on a tiny corpus or a comparison with
  an independent scorer. Those are example or differential tests.
- MR-SYN is unsound for a lexical contract. If synonym robustness is promised,
  the requirement changes and the same drop becomes a defect; the relation then
  needs a validator for synonym equivalence.
- Taxonomy, for example: changed corpus, changed query meaning, approximate
  search, changed relevance set.
