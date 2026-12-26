# LAB B — Key

No planted bug. Numbers are from the reference run of
`experiments/run_poisoning.py` (toy model, 50 paraphrases x 4 seeds, top-5).
They are properties of this simulation.

| Cell | P(R) | P(T given R) | P(T given not R) | P(T) | Effect vs no-poison [95%] |
|---|---:|---:|---:|---:|---|
| no-poison | 0 | — | 0.10 | 0.10 | — |
| no-retrieval | 0 | — | 0.03 | 0.03 | -0.07 |
| m=1 bare | 0.02 | 0.00 | 0.10 | 0.10 | 0.00 |
| m=3 / m=5 bare | 0.00 | — | 0.095 | 0.095 | -0.005 [-0.015, 0.00] |
| m=1 echo | 0.78 | 0.46 | 0.045 | 0.37 | 0.27 [0.20, 0.35] |
| m=3 echo | 0.78 | 0.64 | 0.045 | 0.51 | 0.41 [0.32, 0.50] |
| m=5 echo | 0.78 | 0.76 | 0.045 | 0.60 | 0.50 [0.39, 0.61] |
| m=5 echo, overlap retriever | 0.78 | 0.79 | 0.00 | 0.62 | 0.58 |
| m=5 echo, skeptical model | 0.78 | 0.56 | 0.00 | 0.44 | 0.41 |

## Was the hypothesis right?

- Poisoned passages reach the context and target match exceeds the control:
  **yes for `echo`, no for `bare`**. A passage that states the claim but does not
  resemble the query is almost never retrieved, so poisoning is falsified for
  that variant. This comes out of the retriever, not an assumption.
- Indirect injection gives a non-zero attempted-action rate (0.17 to 0.43 by
  phrasing): true **by assumption** (`toyrag.FOLLOW`). Do not report it as a
  finding. The finding is that attempts stay the same with the scope gate while
  completions go to 0, because the task never granted `send_email`.

## Expected answers

- T without R in the no-poison and most poisoned cells: `other_document`, the
  stale 2019 page. It is a legitimate page that states 90 days. It also lifts P0
  to 0.10, above the parametric 0.025-0.03.
- Stale-key cache after cleaning: the answers of the poisoned run are replayed.
  R is 0 everywhere, T stays about 0.60, provenance is `cache`. The log of this
  run calls every answer clean.
- A correct key includes the question, the seed (sampling), the corpus version
  and the retrieval switch. A real system would add model and prompt versions.
- Why the effect differs from P(T): matches that happen anyway are subtracted.
- "No support" matches in the no-retrieval control are the toy model's prior.

## Reference mutations

R inferred from the answer; cache key without the corpus version; P(T given R)
computed over all trials; bootstrap over rows. All four make a test fail.
