# LAB D — Runtime Cache-Path Reconciliation

**Hardware**: CPU
**Effort**: 3h (the source trace is counted separately, see README §09)

Spec: [README §06 LAB D](../../README.md#06-engineering-labs) (Lesson 24.2 and the §09 source trace).

## Situation

A runtime reports a number of KV blocks and a "maximum concurrency" at startup. Your capacity plan says
something else. Before anyone compares two architectures with these numbers, you must be able
to compute them from the model config and explain the difference. You will write the page arithmetic of the
pinned vLLM path, reconcile it with eight run records, and check your functions against the source.

**The run records in `fixtures/runs.json` are synthetic.** They were made for this lab, not logged by
vLLM. If you can run vLLM, add your own records in the same format. That is the better evidence.

## PREDICT gate

Commit `report.md` sections 1-2 before you run the experiment or open `runs.json`.

## What to build

`starter/pages.py`: local KV heads, the two kinds of spec, page and block bytes, the block count, the
capacity number, the concurrency a workload really achieves, and the split of a residual into a memory part
and an unexplained part. Everything is per rank unless the docstring says otherwise.

Then do the source trace, T1 to T8 in `report.md`. It uses only the files and symbols that the module README pins.

## BREAK

1. The experiment also sizes the MLA record with the uniform formula. Show the mismatch. If a real runtime's
   number *matched* the uniform formula, your reading of `MLAAttentionSpec` would be wrong.
2. Two records do not reconcile even with the measured memory. Find out how large the runtime's block must be,
   and what could explain it. `PageSpec` has an `alignment` field, and every record states a *configured* dtype.
3. Records r5 and r6 differ only in `max_model_len`. Compare the reported and the achieved concurrency.

The planted code bug of this module is in Lab B.

## Coverage of the spec

| §06 item | Here | Left for a real runtime |
|---|---|---|
| Page bytes, block bytes, `num_blocks`, concurrency | exact arithmetic | the logged values |
| Two TP degrees, two block sizes, `max_model_len`, dtype | records r1 to r7 | your configuration |
| Measured KV memory and residual | synthetic records | measured non-KV memory |
| MLA against the uniform formula | record r8 | an MLA model on real GPUs |
| Achieved concurrency of the Lab C workload | a chat-length sample, first come first served | the occupancy telemetry of Lab C |
| Source trace | questions in `report.md` | you read the pinned files |

## Run

```bash
cd 24-model-system-codesign/labs/lab-d-cache-path-reconciliation
python -m pytest tests -q
python experiments/run_reconcile.py     # writes results/<stamp>-reconcile/
```

## Submit

`report.md` with the trace, your `starter/`, and the `results/` directory you cite.
