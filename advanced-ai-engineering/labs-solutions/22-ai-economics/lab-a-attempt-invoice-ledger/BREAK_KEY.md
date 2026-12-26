# LAB A — instructor key

No planted bug in this lab. The BREAK items are workload constructions.
All numbers below come from `experiments/run_ledger.py` against the reference
(seed 22, 2000 offered tasks, synthetic prices).

## Observed reference results (USD)

| case | attempts | success | gateway per call | invoice per success | residual |
|---|---|---|---|---|---|
| clean_no_retry | 2000 | 2000 | 0.006087 | 0.006087 | 0 |
| base (cap 3) | 1966 | 1666 | 0.005050 | 0.006441 | +0.8033 |
| cap1 | 1800 | 1534 | 0.005030 | 0.006384 | +0.7394 |
| cap5 | 1968 | 1667 | 0.005050 | 0.006444 | +0.8033 |
| correlated_0.8 | 2078 | 1566 | 0.004542 | 0.006646 | +0.9707 |
| correlated_0.8_cap5 | 2321 | 1566 | 0.004150 | 0.006908 | +1.1845 |
| partial_unrecorded | 1966 | 1666 | 0.004971 | 0.006646 | +1.2991 |
| unpriced_0.30 | 1966 | 1666 | 0.003889 | 0.006441 | +3.0855 |
| discount_0.60_not_in_map | 2000 | 2000 | 0.006087 | 0.002435 | -7.3042 |

Unexplained remainder is 0 in every case above; join completeness is below 1 only
where logs were lost.

## Expected answers

1. Equality: cap 1, no rejections, failures, cache hits, invalid or late answers,
   complete map, no fee. Here per-call = per-success = 0.006087.
2. The hypothesis **as worded can be false**. A negotiated discount missing from
   the gateway map makes the gateway over-estimate, so its per-call figure exceeds
   invoice cost per success. The robust claim is narrower: at equal pricing and a
   complete join, cost per success is at least cost per attempt, which is
   arithmetic (successes cannot exceed attempts), not a finding.
3. An unlabelled adjustment line must appear as `unexplained`.
- Correlated failures: a cap of 5 versus 3 adds 243 attempts and zero successes.
  Cap recommendation must use marginal attempts per added success.
- With independent failures at p_fail 0.08, cap 3 to 5 adds 2 attempts and 1 success.
- Rejections barely move cost per success; they move cost per offered task.
- Gateway per call falls under correlated failures (zero-cost rows dilute it)
  while true cost per success rises: the dashboard moves the wrong way.

## Limits

The synthetic provider bills interrupted streams for partial output and bills
errors at zero tokens. A real provider's policy must be read from its contract.
