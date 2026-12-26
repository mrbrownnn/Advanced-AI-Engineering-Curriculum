# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. Numbers are from the reference run (seed 3, 30 cases per slice).
The reader is synthetic. This lab has no planted bug; the module's planted bug is in Lab A.

## Reference results

Base cell: depth 8, budget 1,500, `select@1.0`, rank order, flat profile. Change in evidence opportunity against the
original query (mean, 95% half-width, paired by case):

| Route | paraphrase | identifier | negation | temporal | multihop |
|---|---:|---:|---:|---:|---:|
| rewrite | +0.40 ± 0.18 | −0.47 ± 0.18 | −0.90 ± 0.11 | −0.03 ± 0.07 | 0 |
| guarded | +0.40 ± 0.18 | 0 | 0 | 0 | 0 |
| expand | +0.40 ± 0.18 | 0 | 0 | 0 | 0 |
| decompose | 0 | 0 | 0 | 0 | +1.00 |

- **Intent and opportunity are different.** On the temporal slice the rewrite drops the year in every case (fidelity 0),
  yet opportunity stays at 0.97, because depth 8 covers all six years. The loss is hidden by depth.
- Expansion matches the guarded rewrite here: it only adds words. A corpus where synonyms are ambiguous could differ.
- Decomposition is the only route that solves multihop. The original query never names the team.
- Zero-width results (0 or +1.00 with no spread) mean that all 30 cases agreed. They do not mean zero uncertainty.

## Packing: part of the expectation fails

- Selection does **not** raise opportunity much. Over all answerable slices at depth 8, budget 1,500: concatenation 0.767
  with 1,393 tokens, `select@1.0` 0.767 with 1,238 tokens. At depth 20, budget 600: 0.733 and 0.739.
- What selection does buy: fewer tokens, and no unreadable chunks. Concatenation put 50 unreadable chunks into contexts in
  the first cell. That is a hard violation, whatever the opportunity score says.
- `select@0.8` is **worse** than concatenation in that cell (0.739). "alder storage service deadline is 88 seconds see also
  the overview" and "... service heartbeat is 77 seconds see also the overview" share 9 of 11 words (0.82). Deduplication deletes
  the only chunk with the answer. Word overlap is not redundancy when passages are templated.
- The README example shows a gain because its duplicates take the space of the needed chunk. How often that happens
  depends on the corpus.

## Order

Correct rate given opportunity (expand, depth 20, budget 1,500): flat 0.851 / 0.851 / 0.851 for rank / reverse / ends;
`ends` profile 0.831 / 0.831 / 0.825; `recency` profile 0.526 / 0.825 / 0.519. The winner is set by the assumed profile. The only
valid conclusion: order must be tested on the target model. More chunks also reduce correct abstention on the no-answer slice
(0.87 at depth 3, 0.80 at depth 8 and 20), again through an assumed distractor term.

## Hypothesis

Held for query transformations: gains and losses depend on the slice, with identifier and negation counterexamples. That
the rewriter damages these slices is built in; the size, and the near-zero temporal effect, are not. The order
counterexample is assumed, not observed.

## Expected answers

- Queries that defeat the guard: a changed entity ("alder gateway" to "alder storage"), "before 2024" turned into "after 2024",
  "except", "unless", or a negation moved to another clause. The guard checks tokens, not meaning.
- Earliest stage for `rewrite` on the identifier and negation slices is mostly `not_retrieved`; the fix is the route,
  not the packer or the reader.
