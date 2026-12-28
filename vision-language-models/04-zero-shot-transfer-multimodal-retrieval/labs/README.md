# Vision-Language Module 04 Labs

Scaffolding for README §06. Conventions: `LABS.md` in the core track (`advanced-ai-engineering/LABS.md`).
Shared plumbing lives in `_shared/`: implementation selection and the append-only result writer (`labkit.py`),
drawn scenes and captions (`toy_world.py`), two small trained dual encoders (`toy_clip.py`), a text-only
language model (`text_lm.py`), and drawn pages with a late-interaction encoder (`toy_pages.py`). It is not part of any exercise.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [A — Zero-shot classifiers, ensembles, and the random-descriptor control](lab-a-zero-shot-ensembles/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_prompts.py`; `python experiments/run_breaks.py` |
| [B — Retrieval metrics under contract changes](lab-b-retrieval-contract/) (BREAK: `starter/bugged_search.py`) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_contract.py`; `python experiments/run_protocol.py` |
| [C — Compositional, counting, and negation probes](lab-c-compositional-probes/) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_probes.py`; `python experiments/run_heads.py`; `python experiments/run_topk_sets.py` |
| [D — ColPali page retrieval and the storage ledger](lab-d-late-interaction-storage/) | CPU | 4h | `python -m pytest tests -q`; `python experiments/run_storage.py`; `python experiments/run_scores.py` |

Run each command from the lab directory. The labs do not depend on each other.
Instructor: prefix with `LAB_IMPL=solution` (PowerShell: `$env:LAB_IMPL='solution'`).
All experiments need CPU `torch`. The trained weights are in the repository; `_shared/make_checkpoints.py` and
`_shared/make_page_model.py` show how they were made and take about a minute each.

There are no photographs, no downloads and no real checkpoints here. Keep three kinds of numbers apart in every report:

- **exact arithmetic**: ranks, tie rules, chance levels, MaxSim of given vectors, bytes;
- **quality of toys**: accuracy, recall and nDCG of tiny encoders on drawn shapes and invented glyphs. Never a result about CLIP or ColPali;
- **times on your CPU**: small NumPy and PyTorch code.
