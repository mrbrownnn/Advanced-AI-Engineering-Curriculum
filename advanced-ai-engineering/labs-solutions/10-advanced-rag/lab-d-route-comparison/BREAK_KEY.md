# LAB D — Instructor / BREAK Key

Open only after submitting the lab report. All numbers come from the shipped simulation (1,200 questions). They describe its
assumptions, not any real model or product. This lab has no planted bug; the module's planted bug is in Lab A.

## Reference results

| Load | Route | Q | p95 (s) | cost (USD) | stale | goodput (/s) | Feasible? |
|---|---|---:|---:|---:|---:|---:|---|
| busy 5/s | RAG | 0.816 | 0.98 | 0.0040 | 0.0008 | 4.18 | yes, U = 0.776 |
| | long context | 0.828 | 5.21 | 0.0280 | 0.0008 | 3.43 | no: latency |
| | hybrid | 0.848 | 2.42 | 0.0113 | 0.0008 | 4.34 | yes, U = 0.743 |
| | cached prefix | 0.807 | 1.14 | 0.0059 | 0.0250 | 4.13 | no: stale |
| bursty 5/s | RAG | 0.816 | 4.76 | 0.0040 | 0.0008 | 3.30 | no: latency |
| | long context | 0.828 | 15.39 | 0.0280 | 0.0008 | 1.00 | no: latency |
| | hybrid | 0.848 | 9.44 | 0.0113 | 0.0008 | 1.85 | no: latency |
| | cached prefix | 0.807 | 4.27 | 0.0059 | 0.0250 | 3.56 | no: stale, latency |

- Calm and busy load: RAG is selected. Hybrid has higher quality (+0.032 ± 0.016, paired 95%), but costs more. The tie weight is
  0.45 per USD (calm) and 0.38 per USD (busy), far below the declared weight of 5.
- Hybrid has the highest goodput at busy load, although utility prefers RAG. The two objectives disagree, so declare which one decides.
- Bursty load: **no route is feasible**. `selected` is None. The right reaction is admission control, more capacity, or a declared
  degraded mode, then a new measurement. Relaxing a hard limit silently is the wrong one.

## Slices (busy load, quality)

| Slice | Best quality | Best utility |
|---|---|---|
| lookup | hybrid 0.945 | hybrid |
| multi-evidence | long context and cached prefix 0.835 (RAG 0.600) | cached prefix |
| temporal | hybrid 0.930 | hybrid |
| long noisy | RAG and hybrid 0.720 | RAG |
| no context needed | RAG 0.935 | RAG |
| no answer | RAG 0.900 | RAG |

## Hypothesis

Held in this simulation: no route wins every slice. This is only partly a finding. Long context cannot miss evidence by
assumption, and long inputs dilute it by assumption, so some trade-off is built in. Which slices flip, and whether the
overall choice survives, is not built in:

| Dilution assumption (tokens) | Q: RAG / long context / hybrid | Selected |
|---|---|---|
| 100,000 | 0.794 / 0.601 / 0.748 | none (quality floor) |
| 400,000 | 0.816 / 0.828 / 0.848 | RAG |
| no dilution | 0.823 / 0.948 / 0.887 | RAG (long context still fails latency) |

`closed_book` scores 0.307 overall: it answers the no-context questions and abstains on no-answer ones. Any claim that
retrieval helps must be made on the other four slices.

## Router

- Threshold 0.35 / 0.55 / 0.75 sends 18% / 40% / 64% to long context. Quality is 0.824 / 0.848 / 0.846: past 0.55 only the cost
  rises (0.0113 to 0.0158 USD).
- Signal shifted by +0.25 (overconfident retrieval) at threshold 0.55: the long-context share falls from 40% to 13% and router error
  rises from 0.073 to 0.101, while quality drops only from 0.848 to 0.820. Shifted by −0.25: the share rises to 71% and cost to
  0.0171 USD, with almost no quality change (0.845). Watch the route share and the cost; quality moves last.

## Expected answers

- Utility without constraints on the Lesson 10.6 table: cached long context wins as soon as the cost weight falls slightly. At 4 per
  USD, RAG scores 0.762 and cached long context 0.766, although 2.5% of its answers are stale.
