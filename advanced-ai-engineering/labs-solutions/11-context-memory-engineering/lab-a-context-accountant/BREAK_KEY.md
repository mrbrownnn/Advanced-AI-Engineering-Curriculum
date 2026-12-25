# LAB A — Instructor / BREAK Key

Open only after submitting the lab report. All numbers come from the toy tokenizer and synthetic text.

## Planted bug

`starter/bugged_margin.py` divides the shortfall by the **exact** count in `fit`, but `reserve` multiplies the rate by
the **heuristic** count. At admission time only the heuristic count is known, so the rate must be a fraction of that.
For a small error the two almost agree (exact 210, heuristic 200: 4.8% against 5.0%). For exact 150, heuristic 100 it reserves 134.
Find it by comparing `reserve()` with the exact count on the calibration samples themselves. Fix: divide by `s["heuristic"]`.

Effect, held-out messages, `toy-v1`: `team_margin` makes 140 unsafe admits out of 204 oversized requests; 2 after the fix.

## Reference results (`run_admission.py`)

Mean signed error of the message heuristic on `toy-v1`: english +0.10, vietnamese -0.61, chinese -0.83, code -0.33,
numeric_log -0.44, json_tool -0.51, image -0.95. On `toy-v2` numeric_log moves to -0.74 and chinese to -0.69.

| Policy (fit and used on toy-v1) | Unsafe admits (of 204) | False rejects (of 216) | Mean unused tokens |
|---|---:|---:|---:|
| none | 174 | 8 | 4.5 |
| one mean rate | 38 | 160 | 883.5 |
| one worst-case rate | 0 | 214 | 14,780.8 |
| per stratum | 2 | 83 | 105.4 |

- **Hypothesis held** in this simulation. Images dominate the pooled worst case. Without images one rate still needs
  6.6 times the heuristic count (set by Chinese): 0 unsafe of 173, 167 false rejects of 187, 1,260 unused tokens. Per stratum on
  the same data: 2 unsafe, 56 false rejects, 26 unused tokens. That the strata differ follows from the toy splitting rules.
- The per-stratum margin is not a guarantee: the worst calibration sample is not the worst possible message (2 misses).
- A margin belongs to one tokenizer. Margins fitted on `toy-v1` and used on `toy-v2` give 46 unsafe admits of 203, against 0 when refitted.
- Trimming by message leaves an invalid history in 75 of 300 cases; trimming by group in 0.

## Expected answers for the learner's own breaks

Lowering the framing row makes the ledger smaller than `server_usage`, so an exactly full request is refused by the server.
A reserve above the output limit is rejected with `reserve_exceeds_output_limit`. An exact fit is admitted; one token less drops one unit.
