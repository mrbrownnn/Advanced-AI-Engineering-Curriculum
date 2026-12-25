# Module 09 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../LABS.md). Shared code lives in
`_shared/`: `labkit.py` (implementation selection, append-only results), `toycorpus.py` and
`toyencoder.py` (synthetic articles, a co-occurrence encoder), `hnswgraph.py` (graph storage
and construction), `queuesim.py` (open-loop queue on a simulated clock), `toyadapt.py`
(domain-adaptation world and a small trainer). You read it; you do not fill it in.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Lexical vs exact dense retrieval](lab-a-lexical-vs-dense/) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_slices.py` |
| [B — HNSW and filter phase diagram](lab-b-hnsw-filters/) (BREAK: `starter/bugged_walk.py`) | CPU | 4.5h | `python -m pytest tests -q`; `python experiments/run_phase_map.py` |
| [C — Hybrid fusion and rerank depth](lab-c-fusion-rerank/) (reuses Lab A) | CPU | 4.5h | `python -m pytest tests -q`; `python experiments/run_frontier.py` |
| [D — Offline-to-loaded retrieval release](lab-d-loaded-release/) (reuses Lab A; BREAK: `starter/bugged_load_report.py`) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_release.py` |
| [E — Adaptation, negative audit, held-out release](lab-e-adaptation-audit/) (reuses Labs A and D) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_adaptation.py` |

Run each command from the lab directory. Start with Lab A: its BM25, exact search and metrics
are imported by C, D and E. Lab B stands alone. Instructor: prefix with `LAB_IMPL=solution`
(PowerShell: `$env:LAB_IMPL='solution'`).

Everything here is synthetic and small. Quality numbers are real measurements of toy systems.
Milliseconds under load come from assumed service costs and are simulations. Neither describes
a production engine or a neural encoder.
