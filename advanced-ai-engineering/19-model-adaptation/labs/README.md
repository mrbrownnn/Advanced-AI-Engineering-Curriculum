# Module 19 Labs

Scaffolding for README §06. Conventions: [LABS.md](../../LABS.md). Shared plumbing lives in
`_shared/`: `labkit.py` (implementation selection, append-only result writer), `toylm.py` (a
tiny decoder that trains on a CPU), and `toyworld.py` (synthetic tasks). `base_model.npz` is the
trained toy base model, and `make_base.py` shows how it was made.

**Order: B, A, C, D, then `run_poison.py` of Lab C.** Later experiments import your earlier code.

| Lab | Hardware | Effort | Run |
|---|---|---|---|
| [B — Memory and LoRA mechanics](lab-b-memory-lora-mechanics/) | CPU | 3.5h + 2h trace | `python -m pytest tests -q`; `python experiments/run_memory.py`; `python experiments/run_mechanics.py` |
| [A — Adaptation decision record](lab-a-adaptation-decision-record/) (uses Lab B) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_decision.py` |
| [C — Data and preference optimization](lab-c-data-preference-optimization/) (BREAK: `starter/bugged_collator.py`) | CPU | 3.5h | `python -m pytest tests -q`; `python experiments/run_sft.py`, `run_dpo.py`, `run_grpo.py`, and last `run_poison.py` |
| [D — Forgetting and the release gate](lab-d-forgetting-release-gate/) (uses Labs B and C) | CPU | 3h | `python -m pytest tests -q`; `python experiments/run_confirmatory.py`; `python experiments/run_stress.py` |

Run each command from the lab directory. Instructor: prefix with `LAB_IMPL=solution`
(PowerShell: `$env:LAB_IMPL='solution'`). All labs need CPU `torch`. Numbers come from a toy
model with about 100,000 parameters. They show mechanisms, not the behaviour of large models.
