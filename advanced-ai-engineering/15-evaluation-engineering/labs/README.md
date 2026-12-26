# Module 15 Labs — Evaluation Engineering

Specs: [README §06](../README.md#06-engineering-labs). All data, judges, raters and
traffic in these labs are synthetic or simulated.

| Lab | Folder | Hardware | Effort | Run (from the lab folder) |
|---|---|---|---|---|
| A: Evaluation contract and dataset | [lab-a-eval-contract-dataset](lab-a-eval-contract-dataset/) | CPU | 3h | `python experiments/run_coverage.py` |
| B: Grader meta-evaluation | [lab-b-grader-meta-evaluation](lab-b-grader-meta-evaluation/) | CPU | 3h | `python experiments/run_meta_eval.py` |
| C: Paired regression gate | [lab-c-paired-regression-gate](lab-c-paired-regression-gate/) | CPU | 3h | `python experiments/run_gate_study.py` |
| D: End-to-end evaluation pipeline (uses C) | [lab-d-end-to-end-eval-pipeline](lab-d-end-to-end-eval-pipeline/) | CPU | 3h | `python experiments/run_pipeline.py` |

Tests: `python -m pytest tests -q` inside a lab folder.

Work in order: predict, commit `report.md` §1-2, build, measure, break, submit.
