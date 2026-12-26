# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. No planted bug in this lab (see LAB C).

## Reference results (toy model; the nine cases every path could run, both profiles, seeds 1-3, 200-token budget)

| Path | Parse | Schema | Accepted (all stages) |
|---|---|---|---|
| prompt only | 0.757 | 0.684 | 0.578 |
| post-hoc repair | 0.961 | 0.888 | 0.782 |
| constrained, narrow | 1.000 | 0.984 | 0.846 |
| constrained, wide | 1.000 | 1.000 | 0.858 |

Rejected before dispatch under a grammar: `impossible`, `no_choice` (empty language),
`unevaluated` (unsupported keyword). The prompt paths spend tokens on all three and fail.

**Hypothesis: held**, but mostly by construction. A mask cannot emit a structural error it
enforces, and the toy model is given wrong-but-valid candidates. The numbers show the
mechanism, not an effect size. What was not fixed in advance by the masking rule:

- Narrow backend: `quantity` 0.930 and `code` 0.922 schema-valid, because
  `exclusiveMinimum`, `maxLength` and `pattern` are not enforced.
- Budget of 12 tokens: truncation 0.11 under a grammar, 0.22 without. A grammar does not
  add output budget.
- Refusals: 4% of unconstrained outputs, 0% constrained. The refusal did not disappear.
  The mask forced it into a valid document. The harness loses the refusal signal unless the
  backend reports it separately.

## Expected answers

- `{"amount": -10, "account": "B"}` is grammar-valid under the `transfer` schema. Stage 3
  (invariant) and stage 5 (authority) catch it, from different artifacts.
- `format: date` is annotation: the wrong date `2026-01-03` passes schema, and only the
  evidence check catches it.
- The cache key must include the backend's keyword set, not only the schema.

## Source trace (limited to what README §04-§05 records; anything else: verify at the pinned commit)

1. `GrammarCompiler.compile_json_schema`; defaults `strict_mode=True`, `any_whitespace=True`,
   `any_order=False`.
2. The compiled grammar is used by a `GrammarMatcher`, which holds the state. The Transformers
   processor creates one matcher per batch row on first use.
3. `GrammarMatcher.fill_next_token_bitmask` (documented as not changing state);
   `contrib/hf.py::LogitsProcessor.__call__` applies it to logits, moving scores to CPU when
   the device is not CUDA.
4. `GrammarMatcher.accept_token` returns `False` on a mismatch; the processor asserts on it
   and is documented as single-use per `generate()`. It skips acceptance on the first call.
   Termination detection: verify at the pinned commit.
5. Not executed: native code behind `self._handle`, keyword coverage, generation, speed.
