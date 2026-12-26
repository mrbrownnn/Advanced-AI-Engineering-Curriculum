# LAB B — Instructor / BREAK Key

Open only after submitting the lab report. This lab has no planted bug file.

## Reference results: `run_shift_grid.py`

Population values (200,000 rows; change in error against the reference). Harm = overall
error up by more than 0.02, or a slice up by more than 0.10.

| family, m | PSI@10 | overall | rare slice | harmful |
|---|---|---|---|---|
| cov_stretch 1.0 | 0.492 | -0.074 | -0.071 | no |
| mixed 1.0 | 0.492 | +0.026 | +0.029 | yes |
| cov_shrink 1.0 | 0.842 | +0.102 | +0.112 | yes |
| cov_move 1.0 | 0.918 | -0.054 | -0.053 | no |
| pipeline 1.0 | 0.918 | +0.183 | +0.182 | yes |
| label 1.0 | 0.427 | +0.000 | +0.007 | no |
| concept 1.0 | 0.000 | +0.152 | +0.156 | yes |
| rare_concept 0.25 | 0.000 | +0.010 | +0.173 | yes |

- High signal, no harm: `cov_move` 1.0 (PSI 0.918, error falls). Low signal, severe slice
  harm: `rare_concept` 1.0 (PSI 0.000, rare-slice error +0.673, overall +0.035).
- Identical P(X), different harm: `cov_stretch` and `mixed`. `cov_stretch` holds P(Y|X).
  `mixed` holds neither P(X) nor P(Y|X). `cov_move` and `pipeline` are a second such pair:
  same served values in distribution, opposite effect.
- Pure covariate shift can harm (`cov_shrink`): cause does not fix harm.
- `label` 1.0 has almost no error change because this rule is symmetric for the two classes.
  That is a feature of the toy, not of label shift.

Scores at n = 3000: AUC for harm between 0.32 (mean shift) and 0.46 (PSI with 10 or 50
bins). Best accuracy of a threshold picked on the same rows: 0.60, against 0.56 for always
answering with the majority. AUC below 0.5 says that in this mix of families the largest
visible shifts are more often harmless. It is not a law; another mix gives another AUC.

PSI with no shift, 95th percentile:

| n | 4 bins | 10 bins | 50 bins |
|---|---|---|---|
| 100 | 0.072 | 0.167 | 0.463 |
| 300 | 0.024 | 0.055 | 0.211 |
| 1000 | 0.007 | 0.018 | 0.064 |
| 10000 | 0.001 | 0.002 | 0.007 |

So the common cut-offs 0.10 and 0.25 can both fire on an unchanged world.

Slice prevalence, `rare_concept` at m = 0.5: the slice error rises by about 0.33 at every
prevalence, while the overall error rises by 0.003, 0.017 and 0.067 at 1%, 5% and 20%. A
canary of 150 labels then holds 1.5, 7.5 and 30 rows of the slice.

## Reference results: `run_alert_stream.py` (20 streams, held-out half)

| miss cost | rule | alerts | false | recall | delay (days) | cost | cost minus psi (95% CI) |
|---|---|---|---|---|---|---|---|
| 600 | psi | 7.9 | 4.3 | 0.58 | 1.6 | 1878 | - |
| 600 | canary | 6.0 | 1.4 | 0.77 | 7.5 | 1164 | [-900, -528] |
| 600 | psi and canary | 5.8 | 1.4 | 0.79 | 7.9 | 1170 | [-948, -456] |
| 600 | never alert | 0 | 0 | 0 | - | 2130 | [+36, +498] |
| 3000 | psi | 16.9 | 10.4 | 0.91 | 2.5 | 3078 | - |
| 3000 | canary | 9.6 | 4.0 | 0.91 | 6.8 | 2196 | [-1824, +246] |
| 3000 | psi and canary | 6.4 | 1.9 | 0.85 | 7.7 | 2568 | [-1602, +672] |
| 3000 | never alert | 0 | 0 | 0 | - | 10650 | [+6474, +8682] |

- At miss cost 600 the labeled rules are clearly cheaper than PSI alone. At 3000 their lower
  mean cost is not separated from PSI (the interval contains 0).
- PSI reaches recall 0.91 at miss cost 3000 by choosing a low threshold. It then alerts often
  and probably hits some invisible incidents by chance (not separated here). High recall is not detection here.
- PSI alerts about 5 days earlier, because labels arrive 7 days late.
- Labels are free in this simulation. Charging for 150 labels a day can reverse the ranking.

**Hypothesis:** held. No score identified harm, and none can identify cause. The part about
families with identical P(X) is true by construction. The poor AUC on the visible families
is a result of this grid.
