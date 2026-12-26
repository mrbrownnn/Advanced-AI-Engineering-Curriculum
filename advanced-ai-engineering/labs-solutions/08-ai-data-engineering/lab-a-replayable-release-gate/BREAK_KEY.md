# LAB A — Instructor / BREAK Key

Open only after submitting the lab report.

## Planted bug

`starter/bugged_deletion.py` makes one pass over `sorted(parents)`. That is correct only
if every parent sorts before its children. Ids are strings, so `syn10` sorts before `syn2`
and `syn9`. A record such as `syn100` whose parent is `syn99` is visited before `syn99` is
marked, and stays in the release. With fewer than ten synthetic records the order is
right, so small tests pass. The docstring's claim (parents are created first) is true;
the code does not iterate in creation order.

Observed with random lineages (three sources, parent = a source or one of the last five
synthetic records, seed 1, delete `s1/r3`). "Survivors" are kept records with a deleted
ancestor after one pass:

| synthetic records | survivors after pass 1 | after pass 2 | correctly affected |
|---|---|---|---|
| 5, 9, 12, 30 | 0 | - | 2 |
| 100 | 1 | 0 | 31 |
| 300 | 2 | 0 | 121 |

Whether a given lineage exposes the bug depends on its edges, so the smallest failing size
differs between learners. A chain (`syn i` from `syn i-1`) fails from size 10. Fix: compute
reachability with a work list, as in `release.descendants`. Repeating the pass until
nothing changes is also correct. Sorting by number is fragile: it trusts the id format.

## Reference results: `run_replay.py`

| rebuild | bytes | count | order |
|---|---|---|---|
| all inputs pinned | equal | equal | equal |
| source order reversed; rows shuffled | equal | equal | equal |
| source read again from its URI | differ | equal | equal |
| normalizer upgraded | differ | differ | differ |
| generator called again | differ | equal | equal |

Deletion on 300 synthetic records: 303 released, 121 with a deleted ancestor; one pass
leaves 182 released and 0 survivors.

Equal counts and equal order hide two of the three changed releases. Only the byte hash
shows them. Replay with pinned inputs is a property of this code (a pure function of its
inputs), so its success is close to true by construction. The information is in the rows
that fail.

## Reference results: `run_gate_matrix.py` (40 seeds)

- Every defect except `country_swap` is caught in 40 of 40 batches, by one layer:
  `missing_id` by schema (relational checks would also see it); `join_fanout`,
  `orphan_key`, `dollars_as_cents` by relational; `unit_ms`, `encoding` by semantic;
  `eligibility` by policy. Clean batches: 0 false fails in the four layers. These rates are
  high because each defect was planted to break a stated invariant.
- `country_swap` passes all four layers in 40 of 40 batches. Every value is valid and every
  total is conserved. The canary catches it at every tolerance tried.
- Canary false fails on clean batches: 0.93 at tolerance 0.05, 0.33 at 0.10, 0.07 at 0.15,
  0.00 at 0.20. At 0.20 it still catches 40 of 40 swaps, because VN and BR have very
  different shares. A swap of two countries with similar shares would pass.
- `dollars_as_cents` is caught only because the source system declares a total. The canary at
  0.15 flags it in 0.12 of batches, against 0.07 on clean ones.

**Hypothesis:** held. Pinned replay reproduced the release, and all seven
schema-green defects needed a deeper check: six a deeper layer, one the canary.

## Expected answers

- Snapshots and deletion: the store still holds the deleted bytes. Erasing the snapshot makes
  old releases non-replayable; the manifest must then say so. Erasure and exact replay
  conflict, and a policy has to choose.
- Policy anomalies must never be overridden by a data owner.
- Fixing a fan-out with DISTINCT hides which profile row won.
