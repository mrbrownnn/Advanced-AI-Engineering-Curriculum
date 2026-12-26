# LAB A — Architecture Manifest Compiler and Matched Workload

**Hardware**: CPU
**Effort**: 3h

Spec: [README §06 LAB A](../../README.md#06-engineering-labs) (Lessons 24.1, 24.2, 24.5).

## Situation

Your team wants to compare three architectures. Each person has a spreadsheet, and no two
agree on the weight bytes. You will replace the spreadsheets with a compiler: a pinned config
goes in, a table of labeled numbers comes out, and a config that the formula does not describe
is refused. You will also write the workload generator and the gate that every candidate shares.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`.

## What to build

1. `starter/manifest.py`: parameter table, KV bytes per token (logical, and physical under
   tensor parallelism), decode FLOPs, the capacity screen, and the labeled resource vector.
   Keep counts as exact integers.
2. `starter/workload.py`: a generator whose length distribution does not depend on the seed,
   and the check that proves it. A naive generator, `iid_workload`, is provided for comparison.
3. `starter/gate.py`: the shared quality and system gate, and a hash that identifies a contract.

Provided, read them: `fixtures/configs/*.json` and `fixtures/world.py`. The Qwen fields come
from the module README. Some DeepSeek-V3 fields do not: `_verify` in that file lists them.
Check those against the pinned config before you cite the total.

The device numbers in `world.py` are **assumed inputs**. Nothing in this lab is measured on a GPU.

## BREAK

1. Send the DeepSeek-V3 config through the GQA formula. The config has a
   `num_key_value_heads` field, so a careless compiler returns a believable number. Yours must refuse.
2. Generate workloads with different seeds from both generators and compare them.
   `run_matching.py` shows how large a sample the naive one needs.

## Coverage of the spec

| §06 item | Here | Left for you |
|---|---|---|
| Parameter totals | exact for both Qwen configs | DeepSeek-V3: the README gives only the rounded 671B |
| Contexts, dtype, TP degree | experiment grid | page rounding: Lab D |
| Screening `B_KV` | arithmetic on assumed memory | the runtime's own block count |
| TP for the MLA latent | refused: the README gives no rule | find it at the pinned commit (Lab D) |
| TP 8 and 16 for Qwen2.5-7B | refused: 28 query heads do not divide | none |
| Workload matching, shared gate | generator, check, gate, hash | your real traffic and quality data |

## Run

```bash
cd 24-model-system-codesign/labs/lab-a-manifest-compiler
python -m pytest tests -q
python experiments/run_compile.py      # writes results/<stamp>-compile/
python experiments/run_matching.py     # writes results/<stamp>-matching/
```

## Submit

`report.md`, your `starter/`, and the `results/` directories you cite.
