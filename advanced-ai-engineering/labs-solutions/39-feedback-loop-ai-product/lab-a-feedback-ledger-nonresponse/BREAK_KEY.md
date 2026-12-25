# LAB A — Instructor key (synthetic simulator)

Open only after submitting the lab report. No planted code bug in this lab; BREAK is the
`gamma` sweep.

## Reference results (100 seeds, 100,000 exposures per window, truth 0.705)

| cell | naive bias | IPW bias | 95% interval coverage | half-width | misses 0.03 margin |
|---|---:|---:|---:|---:|---:|
| gamma 0, arm 20% | -0.272 | -0.001 | 0.94 | 0.024 | 1% |
| prominence x2 | -0.272 | -0.003 | 0.91 | 0.016 | 0% |
| arm 5% | -0.272 | +0.003 | 0.96 | 0.050 | 20% |
| gamma 0.2 | -0.272 | +0.004 | 0.92 | 0.023 | 2% |
| gamma 0.4 | -0.272 | +0.019 | 0.59 | 0.022 | 22% |
| gamma 0.8 | -0.272 | +0.064 | 0.00 | 0.019 | 100% |
| gamma 0.8, prompt answer 0.9 | -0.273 | +0.011 | 0.77 | 0.018 | 6% |
| gamma 0.8, prompt answer 1.0 | -0.272 | -0.002 | 0.91 | 0.018 | 0% |

Coverage over 100 seeds has a standard error near 0.02 to 0.03, so 0.91 is compatible
with 0.95.

Ledger (one 168 h window, mean delay 6 h): thumbs missing 3.4% at close, 2.3% at +3 h,
0.4% at +12 h, 0% at +24 h. Regenerate gap: code 0.18, billing 0.17, creative 0.007.

## Verdict on the hypothesis

- It held at `gamma` = 0: IPW is close to truth and the naive share misses by 0.27. With
  a 5% arm the estimator is still unbiased but misses the margin in one window in five, so
  "within the margin" depends on arm size.
- The §06 falsifier can fire. With dependence present and a complete arm (answer 1.0),
  IPW stays unbiased. Propensities are conditioned on the true answer, so hidden severity
  alone does not bias them. It biases only when severity also changes who answers the
  prompt. This follows from the model: the expected answer is to say both conditions.
- The sizes of the biases are set by the assumed model. Do not quote them for products.

## Expected answers

- Naive share is low here because unsatisfied users press far more often.
- Volunteered feedback cannot estimate `r_u`, `r_d`: it never shows who stayed silent
  or whether they were satisfied.
- Test of CLM-056: inside each stratum, compare adjudicated quality of volunteered,
  prompted and non-answering exposures; raise the prompt answer rate and watch the
  estimate move.
- Practice (a): U=420, N=360, share 0.538, IPW 0.70.
