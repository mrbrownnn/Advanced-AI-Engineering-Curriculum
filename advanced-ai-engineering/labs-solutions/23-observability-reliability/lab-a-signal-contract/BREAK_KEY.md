# LAB A — instructor key

No planted bug. BREAK is the fault injection in `experiments/run_signals.py`.

## Observed reference results (5,000 requests, seed 11)

| Case | Orphan rate | Completeness | Mapped parity | Hard-coded parity | Content bytes |
|---|---|---|---|---|---|
| baseline | 0 | 1.0 | 1.0 | 1.0 | 0 |
| lost header at attempt | 0.4686 | 1.0 | 1.0 | 1.0 | 0 |
| lost header at orchestrator | 1.0 | 1.0 | 1.0 | 1.0 | 0 |
| renamed fleet (r2) | 0 | 1.0 | 1.0 | 0.0 | 0 |
| mixed fleet r1+r2 | 0 | 1.0 | 1.0 | 0.4962 | 0 |
| content hook, 1% traces | 0 | 1.0 | n/a (sampled) | n/a | 10,455,795 |

The content bytes are those of all 5,000 requests although only 178 spans were exported.
Note that completeness stays at 1.0 while the tree is broken: completeness and connectivity
are different measures.

`orphan_rate` uses non-gateway spans as the base. A lost header at the orchestrator hop
disconnects the whole subtree (1.0). At the attempt hop only the attempts are orphaned.

## On the hypothesis

"Revisioned mappings preserve queries across a rename; hard-coded queries break" held.
This follows from the construction: the mapping table lists the new name. The experiment
shows the failure shape (a silent partial number on a mixed fleet), not an empirical law.
It would be false for a revision that changes meaning or units, or for an unmapped
revision. The reference raises `UnknownRevision` for the second case. For the first, the
learner should add a per-revision value transform or refuse to merge the series.

## Source trace answers (limited to what the module README states)

1. `70550277d98a01ca3fe83bcfc3a2dac18a0d98b7`.
2. `model/gen-ai/{spans,metrics,events,token-metrics,registry}.yaml` at
   `b31e9e8ea26ac1c086d3313d474e31d7c3f391ae`; all inspected signals are Development.
3. Verify at the pinned commit. The README states only that a logical client span may cover
   retries and that attempt children preserve detail.
4. 30 s and 50,000; eviction and late-span behaviour are documented in the pinned README.
   Exact wording: verify at the pinned commit.
5. Any full commit hash, recorded per mapping, with a named owner.

Grading: reject any claim that the attributes are Stable, and any subtraction of client
TTFC that yields server TTFT. Lesson 23.1 values: 1.250 s, 0.020 s, 0.010 s.
